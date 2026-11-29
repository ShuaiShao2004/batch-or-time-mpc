"""Run a timing grid as many single-block processes, globally shuffled and resumable.

Each job is one run_block.py process for one (slice, precision, B block, replicate). Jobs are
shuffled once with the grid seed, so time-of-day drift spreads over all cells. One worker thread
per GPU takes the next job, waits until the GPU has no foreign compute process and the host load
is below the limit, then runs it pinned to the worker's cores. A job whose output is invalid is
retried up to `max_attempts` times; all attempts are kept. Cells that the compile-only memory
screen marks as not fitting are dropped from blocks and listed in `skipped.json`.

Example:
    .venv/bin/python scripts/run_grid.py configs/grid-pilot.toml --dry-run
"""

import argparse
import hashlib
import json
import os
import random
import subprocess
import sys
import threading
import time
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def job_list(grid: dict, skip: dict) -> tuple[list[dict], list[dict]]:
    """skip: {(pool, dtype, B): set(solvers)} from the memory screen. A solver predicted not to
    fit is excluded at that B only; a B is dropped from a block when every solver is excluded."""
    jobs, skipped = [], []
    for index, item in enumerate(grid["slices"]):
        pool = item["pool"]
        for dtype in item["dtypes"]:
            for block_index, block in enumerate(item["blocks"]):
                kept, exclude = [], []
                for B in block:
                    over = skip.get((Path(pool).name, dtype, int(B)), set()) & set(item["solvers"])
                    for solver in sorted(over):
                        skipped.append({"pool": pool, "dtype": dtype, "B": int(B), "solver": solver,
                                        "reason": "skipped_by_model"})
                    if len(over) == len(item["solvers"]):
                        continue
                    kept.append(int(B))
                    exclude += [f"{int(B)}:{solver}" for solver in sorted(over)]
                if not kept:
                    continue
                for replicate in range(item.get("processes", grid["run"].get("processes", 6))):
                    mode = item.get("data_mode", "pool")
                    prefix = item.get("tag", Path(pool).name + ("" if mode == "pool" else f"-{mode}"))
                    name = f"{prefix}.{dtype}.b{block_index + item.get('block_offset', 0)}.r{replicate}"
                    seed = int(hashlib.sha256(f"{grid['run']['seed']}:{name}".encode()).hexdigest()[:8], 16)
                    jobs.append({"id": name, "slice": index, "pool": pool, "dtype": dtype,
                                 "batches": kept, "exclude": exclude, "solvers": item["solvers"], "seed": seed,
                                 "replicate": replicate,
                                 "split": item.get("split"), "split_name": item.get("split_name"),
                                 "data_mode": mode,
                                 "tile_seed": item.get("tile_seed", grid["run"]["seed"])})
    random.Random(grid["run"]["seed"]).shuffle(jobs)
    return jobs, skipped


def gpu_busy(index: str) -> list[int]:
    try:
        uuid = subprocess.check_output(
            ["nvidia-smi", f"--id={index}", "--query-gpu=uuid", "--format=csv,noheader"], text=True).strip()
        rows = subprocess.check_output(
            ["nvidia-smi", "--query-compute-apps=gpu_uuid,pid", "--format=csv,noheader"], text=True)
    except (OSError, subprocess.CalledProcessError):
        return [-1]
    return [int(r.split(",")[1]) for r in rows.splitlines() if r.split(",")[0].strip() == uuid]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("grid", type=Path)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--gpus", nargs="+", help="override [run].gpus (e.g. another host)")
    parser.add_argument("--cores", nargs="+", help="override [run].cores, one core set per GPU")
    parser.add_argument("--name-suffix", default="", help="appended to [run].name")
    args = parser.parse_args()
    grid = tomllib.loads(args.grid.read_text())
    run = grid["run"]
    overrides = {"gpus": args.gpus, "cores": args.cores}
    for key, value in overrides.items():
        if value:
            run[key] = value
    run["name"] += args.name_suffix
    out = ROOT / "runs" / run["name"]
    out.mkdir(parents=True, exist_ok=True)
    skip = {}
    if run.get("skip_file"):
        for row in json.loads((ROOT / run["skip_file"]).read_text()):
            skip.setdefault((row["pool"], row["dtype"], int(row["B"])), set()).update(row["solvers"])
    jobs, skipped = job_list(grid, skip)
    note = "".join(f"# override {k} = {json.dumps(v)}\n" for k, v in overrides.items() if v)
    if args.name_suffix:
        note += f"# override name = {json.dumps(run['name'])}\n"
    (out / "grid.toml").write_text(note + args.grid.read_text())
    (out / "skipped.json").write_text(json.dumps(skipped, indent=1) + "\n")
    print(f"{len(jobs)} jobs, {len(skipped)} skipped cells -> {out}", flush=True)
    if args.dry_run:
        for job in jobs[:5]:
            print(job)
        return

    # Replicate parity fixes the GPU, so every cell is measured on both GPUs in a balanced way.
    queues = {gpu: [job for job in jobs if job["replicate"] % len(run["gpus"]) == i]
              for i, gpu in enumerate(run["gpus"])}
    lock = threading.Lock()
    events = (out / "events.jsonl").open("a")

    def log(**entry):
        entry["time"] = time.time()
        with lock:
            events.write(json.dumps(entry) + "\n")
            events.flush()

    def done(job) -> bool:
        attempts = sorted(out.glob(f"{job['id']}.a*.json"))
        for path in attempts:
            try:
                if json.loads(path.read_text()).get("valid"):
                    return True
            except (OSError, json.JSONDecodeError):
                continue
        return len(attempts) >= run.get("max_attempts", 3)

    def worker(gpu: str, cores: str):
        while True:
            with lock:
                if not queues[gpu]:
                    return
                job = queues[gpu].pop(0)
            while not done(job):
                waited = 0
                while True:
                    busy = gpu_busy(gpu)
                    load = os.getloadavg()[0]
                    if not busy and load < run.get("max_load", 1e9):
                        break
                    if waited % 600 == 0:
                        log(kind="wait", gpu=gpu, job=job["id"], busy=busy, load=load)
                    time.sleep(30)
                    waited += 30
                attempt = len(list(out.glob(f"{job['id']}.a*.json")))
                target = out / f"{job['id']}.a{attempt}.json"
                command = [
                    "taskset", "-c", cores, sys.executable, str(ROOT / "scripts/run_block.py"),
                    "--pool", job["pool"], "--dtype", job["dtype"],
                    "--batches", ",".join(map(str, job["batches"])),
                    "--solvers", *job["solvers"], "--seed", str(job["seed"]),
                    "--tile-seed", str(job["tile_seed"]),
                    "--warmups", str(run.get("warmups", 5)), "--rounds", str(run.get("rounds", 3)),
                    "--repeats", str(run.get("repeats", 20)), "--out", str(target),
                    "--data-mode", job["data_mode"],
                ]
                if job["exclude"]:
                    command += ["--exclude", *job["exclude"]]
                if job.get("split"):
                    command += ["--split", job["split"], "--split-name", job["split_name"]]
                if run.get("max_load"):
                    command += ["--max-load", str(run["max_load"])]
                env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu, CUDA_DEVICE_ORDER="PCI_BUS_ID", XLA_FLAGS="",
                           XLA_PYTHON_CLIENT_PREALLOCATE="false", OPENBLAS_NUM_THREADS="1",
                           OMP_NUM_THREADS="1",
                           PYTHONPATH=os.pathsep.join([str(ROOT / "src")] + [str(ROOT / "data/upstream" / name)
                                                     for name in ("jax_ocp_solvers", "regularized_lqr_jax")]))
                started = time.time()
                with (out / f"{job['id']}.a{attempt}.log").open("w") as stream:
                    # own process group, so a timeout also stops the telemetry sampler it started
                    child = subprocess.Popen(command, cwd=ROOT, env=env, stdout=stream,
                                             stderr=subprocess.STDOUT, start_new_session=True)
                    try:
                        code = child.wait(timeout=run.get("timeout", 1800))
                    except subprocess.TimeoutExpired:
                        os.killpg(child.pid, 9)
                        child.wait()
                        code = "timeout"
                valid = None
                if target.exists():
                    valid = json.loads(target.read_text()).get("valid")
                log(kind="job", gpu=gpu, job=job["id"], attempt=attempt, code=code, valid=valid,
                    seconds=round(time.time() - started, 1))
                if code != 0 and not target.exists():
                    target.write_text(json.dumps({"valid": False, "crashed": True, "code": code,
                                                  "batches": job["batches"]}) + "\n")

    threads = [threading.Thread(target=worker, args=(gpu, cores))
               for gpu, cores in zip(run["gpus"], run["cores"], strict=True)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    log(kind="finished")
    print("grid finished", flush=True)


if __name__ == "__main__":
    main()

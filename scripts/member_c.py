"""Member C workflow: plan, calibrate, export development data, freeze, and score."""

import argparse
import csv
from hashlib import sha256
import json
import os
from pathlib import Path

from batch_or_time_mpc.selector import METHODS, Selector, freeze, score
from batch_or_time_mpc.selector_data import cell_key, compare_inputs, encode, extract, make_plan


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as stream:
        stream.write(encode(data))


def write_csv(path, rows, fields):
    with path.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fields)
        writer.writeheader()
        writer.writerows(rows)


def plan_command(args):
    write(args.out, make_plan(args.grid, args.root, args.platform, args.device,
                              args.heldout, args.min_processes))


def calibrate_command(args):
    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    import jax
    import numpy as np

    from batch_or_time_mpc import selector_microbench, telemetry

    plan = read(args.plan)
    shapes = sorted({(row["n"], row["m"], row["dtype"]) for row in plan["cells"]
                     if not args.pool or row["pool"] in args.pool})
    widths = sorted(set(map(int, args.widths.split(","))))
    if not shapes or widths[0] != 1 or args.warmups < 0 or min(args.repeats, args.rounds) < 1:
        raise ValueError("need a plan shape, widths starting at 1, and a valid repeat protocol")
    for n, m, _ in shapes:
        if min(n, m) < 1:
            raise ValueError("state and control sizes must be positive")

    platform = plan["platform"]
    index = telemetry.physical_gpu() or "0"
    gpu = telemetry.gpu_static(index) if platform == "gpu" else {}
    if platform == "gpu" and not gpu.get("uuid"):
        raise RuntimeError(f"cannot identify GPU {index} with nvidia-smi")
    start_processes = telemetry.gpu_processes(gpu["uuid"]) if gpu else []
    if start_processes and not args.allow_shared_gpu:
        raise RuntimeError(f"GPU {index} is occupied; use an idle GPU for calibration")
    jax.config.update("jax_default_matmul_precision", "highest")
    jax.config.update("jax_compilation_cache_dir", None)
    device = jax.devices(platform)[0]
    if device.device_kind != plan["device"]:
        raise ValueError(f"plan target {plan['device']} differs from {device.device_kind}")
    environment = telemetry.environment({"platform": platform, "device_kind": device.device_kind})
    environment.update(gpu=gpu or None, gpu_index=index if gpu else None)
    start = telemetry.host_load()
    args.out.mkdir(parents=True, exist_ok=False)
    for n, m, dtype in shapes:
        jax.config.update("jax_enable_x64", dtype == "float64")
        # Keep representative shapes modest. The widest probe materializes several n×n arrays.
        if gpu and widths[-1] * max(n, m)**2 * np.dtype(dtype).itemsize * 40 > int(gpu["memory_total_mib"]) * 2**18:
            raise ValueError("largest probe risks using too much GPU memory; reduce --widths")
        profiles = selector_microbench.benchmark(
            n, m, widths, np.dtype(dtype), device, args.warmups, args.repeats, args.rounds, args.seed,
        )
        foreign = [p for p in telemetry.gpu_processes(gpu["uuid"]) if p["pid"] != os.getpid()] if gpu else []
        if foreign and not args.allow_shared_gpu:
            raise RuntimeError(f"foreign processes appeared during calibration: {foreign}")
        output = args.out / f"n{n}-m{m}-{dtype}.json"
        write(output, {
            "kind": "selector-microbench-v1", "platform": platform, "device": device.device_kind,
            "n": n, "m": m, "dtype": dtype, "environment": environment,
            "start": start, "end": telemetry.host_load(),
            "shared_gpu_allowed": args.allow_shared_gpu and bool(gpu),
            "foreign_gpu_processes": {"start": start_processes, "end": foreign},
            "protocol": {key: getattr(args, key) for key in ("warmups", "repeats", "rounds", "seed")},
            **profiles,
        })
        jax.clear_caches()


def extract_command(args):
    labels = extract(read(args.plan), args.reports, args.split, args.root)
    write(args.out, labels)
    print(f"{args.split}: {labels['process_reports']} valid reports, {len(labels['cells'])} planned cells")


def audit_command(args):
    result = compare_inputs(read(args.left), read(args.right))
    write(args.out, result)
    print(f"{len(result['identical'])} identical, {len(result['different'])} different, "
          f"{len(result['missing_fingerprint'])} missing fingerprints in {result['common_cells']} common cells")


def freeze_command(args):
    plan = read(args.plan)
    dev = read(args.development) if args.development else None
    frozen = freeze(plan, [read(p) for p in args.microbench], dev, args.fixed_segment, args.extrapolate)
    args.out.mkdir(parents=True, exist_ok=False)
    path = args.out / "predictions.json"
    write(path, frozen)
    checksum = sha256(path.read_bytes()).hexdigest()
    (args.out / "predictions.sha256").write_text(f"{checksum}  predictions.json\n", encoding="ascii")

    rows = []
    for cell in plan["cells"]:
        key = cell_key(cell)
        if key not in frozen["cells"]:
            continue
        base = {name: cell[name] for name in ("pool", "B", "N", "n", "m", "dtype")}
        row = frozen["cells"][key]
        for solver in cell["candidates"]:
            times = row["predictions"].get(solver, {})
            rows.append({**base, "solver": solver, "raw_ms": times.get("raw_ms"),
                         "calibrated_ms": times.get("calibrated_ms"),
                         "extrapolated": solver in row["extrapolated"],
                         "chosen_by": "|".join(k for k, v in row["choices"].items() if v == solver)})
    write_csv(args.out / "predictions.csv", rows, (
        "pool", "B", "N", "n", "m", "dtype", "solver", "raw_ms", "calibrated_ms", "extrapolated", "chosen_by",
    ))
    print(f"frozen SHA256 {checksum}")


def choose_command(args):
    plan = read(args.plan)
    cell = next((row for row in plan["cells"] if row["pool"] == args.pool
                 and row["dtype"] == args.dtype and row["B"] == args.batch), None)
    if cell is None:
        raise ValueError("the pool, precision and batch size are outside the plan")
    dev = read(args.development) if args.development else None
    selector = Selector(plan, [read(path) for path in args.microbench], dev, extrapolate=args.extrapolate)
    unknown = set(args.eligible) - set(cell["candidates"])
    if unknown:
        raise ValueError(f"eligible list includes candidates outside the plan: {sorted(unknown)}")
    solution = selector.choose(cell, args.eligible, calibrated=not args.raw)
    write(args.out, solution)
    print(solution["solver"] or "selector abstained")


def _plot(path, metrics, platform, device):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    groups = list(metrics["all"].items())
    labels = [name.replace("_", " ") for name, _ in groups]
    y = list(range(len(groups)))
    fig, (coverage, regret) = plt.subplots(1, 2, figsize=(10.5, 4.5), constrained_layout=True)
    for ax in (coverage, regret):
        ax.set_yticks(y, labels if ax is coverage else [""] * len(y))
        ax.invert_yaxis()
        ax.grid(axis="x", alpha=0.2)
    for i, (_, row) in enumerate(groups):
        if row["coverage"] is not None:
            coverage.barh(i, 100 * row["coverage"], color="#34688c")
        if row["mean_regret"] is not None:
            regret.barh(i, 100 * row["mean_regret"], color="#ad633a")
        else:
            regret.text(0, i, "no valid selection", va="center", fontsize=8)
    coverage.set(xlim=(0, 105), xlabel="Legal selections (% of cells with oracle)")
    regret.set(xlabel="Mean slowdown on legal selections (%)")
    fig.suptitle(f"Member C held-out selection | {device} ({platform})")
    fig.savefig(path, dpi=180)
    plt.close(fig)


def read_frozen(path):
    data = path.read_bytes()
    sidecar = path.with_suffix(".sha256")
    expected = sidecar.read_text(encoding="ascii").split()[0]
    if sha256(data).hexdigest() != expected:
        raise ValueError(f"{path} has changed since predictions were frozen")
    return json.loads(data)


def score_command(args):
    plan = read(args.plan)
    summary, rows, errors = score(plan, read_frozen(args.predictions), read(args.heldout))
    args.out.mkdir(parents=True, exist_ok=False)
    write(args.out / "summary.json", summary)
    sizes = ("pool", "B", "N", "n", "m", "dtype", "method", "solver")
    write_csv(args.out / "choices.csv", rows,
              (*sizes, "oracle", "selected_ms", "oracle_ms", "outcome", "regret", "extrapolated"))
    write_csv(args.out / "latency_errors.csv", errors,
              (*sizes, "predicted_ms", "measured_ms", "absolute_relative_error", "state", "extrapolated"))
    if args.plot:
        _plot(args.out / "selection.png", summary["metrics"], plan["platform"], plan["device"])
    for method in METHODS:
        row = summary["metrics"]["all"][method]
        print(f"{method}: {row['valid_selections']}/{row['cells_with_oracle']} valid; "
              f"{row['oracle_matches']} oracle matches; mean regret {row['mean_regret']}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    def command(name, fn, *, plan=True):
        args = sub.add_parser(name)
        args.set_defaults(fn=fn)
        args.add_argument("--out", type=Path, required=True)
        if plan:
            args.add_argument("--plan", type=Path, required=True)
        return args

    plan = command("plan", plan_command, plan=False)
    plan.add_argument("--grid", type=Path, required=True)
    plan.add_argument("--root", type=Path, default=Path.cwd())
    plan.add_argument("--platform", required=True, choices=("cpu", "gpu"))
    plan.add_argument("--device", required=True, help="exact JAX device kind, such as NVIDIA GeForce RTX 5090")
    plan.add_argument("--min-processes", type=int, default=4)
    split = plan.add_mutually_exclusive_group(required=True)
    split.add_argument("--heldout", type=Path, help="B's frozen grid split, unlisted cells are held out")
    split.add_argument("--all-heldout", action="store_true", help="use for the fully held-out A100 grid")

    calibration = command("calibrate", calibrate_command)
    calibration.add_argument("--pool", action="append")
    calibration.add_argument("--allow-shared-gpu", action="store_true")
    calibration.add_argument("--widths", default="1,2,4,8,16,32,64,128,256,512")
    calibration.add_argument("--warmups", type=int, default=5)
    calibration.add_argument("--repeats", type=int, default=12)
    calibration.add_argument("--rounds", type=int, default=3)
    calibration.add_argument("--seed", type=int, default=20261201)

    labels = command("extract", extract_command)
    labels.add_argument("--split", required=True, choices=("dev", "heldout"))
    labels.add_argument("--reports", nargs="+", type=Path, required=True)
    labels.add_argument("--root", type=Path, default=Path.cwd(), help="owner's project directory for older reports")

    audit = command("audit-inputs", audit_command, plan=False)
    audit.add_argument("--left", type=Path, required=True)
    audit.add_argument("--right", type=Path, required=True)

    freeze_args = command("freeze", freeze_command)
    freeze_args.add_argument("--microbench", type=Path, nargs="+", required=True)
    freeze_args.add_argument("--development", type=Path)
    freeze_args.add_argument("--fixed-segment", type=int, default=8)
    freeze_args.add_argument("--extrapolate", action="store_true",
                             help="explicitly flag linear extrapolation beyond the widest stage probe")

    choose = command("choose", choose_command)
    choose.add_argument("--microbench", type=Path, nargs="+", required=True)
    choose.add_argument("--development", type=Path)
    choose.add_argument("--pool", required=True)
    choose.add_argument("--dtype", choices=("float32", "float64"), required=True)
    choose.add_argument("--batch", type=int, required=True)
    choose.add_argument("--eligible", nargs="+", required=True, help="externally checked candidate list")
    choose.add_argument("--raw", action="store_true")
    choose.add_argument("--extrapolate", action="store_true")

    scoring = command("score", score_command)
    scoring.add_argument("--predictions", type=Path, required=True)
    scoring.add_argument("--heldout", type=Path, required=True)
    scoring.add_argument("--plot", action="store_true", help="requires the plots extra")
    args = parser.parse_args()
    try:
        args.fn(args)
    except (KeyError, OSError, RuntimeError, ValueError) as error:
        parser.exit(1, f"{args.command}: {error}\n")


if __name__ == "__main__":
    main()

"""Time solver variants on one (pool, precision, B block) in a single process.

Example:
    CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 XLA_PYTHON_CLIENT_PREALLOCATE=false \\
    PYTHONPATH=data/upstream/jax_ocp_solvers .venv/bin/python scripts/run_block.py \\
        --pool data/go2-n25 --dtype float64 --batches 1,4,16 \\
        --solvers mpx_serial mpx_scan --out runs/check/block.json
"""

import argparse
import json
import os
from pathlib import Path

import numpy as np


def summarize_telemetry(path: Path) -> dict:
    """Count thermal and power-cap samples and summarize clocks from the nvidia-smi CSV."""
    import csv

    rows = [[cell.strip() for cell in row] for row in csv.reader(path.read_text().splitlines())]
    if len(rows) < 2:
        return {"samples": 0, "thermal_samples": 0, "power_cap_samples": 0}
    header, body = rows[0], [row for row in rows[1:] if len(row) == len(rows[0])]
    column = {name.split(" [")[0]: i for i, name in enumerate(header)}
    active = lambda row, key: row[column[key]] == "Active"
    sm = [float(row[column["clocks.current.sm"]]) for row in body if row[column["clocks.current.sm"]].replace(".", "").isdigit()]
    return {
        "samples": len(body),
        "thermal_samples": sum(active(r, "clocks_event_reasons.sw_thermal_slowdown")
                               or active(r, "clocks_event_reasons.hw_thermal_slowdown") for r in body),
        "power_cap_samples": sum(active(r, "clocks_event_reasons.sw_power_cap") for r in body),
        "sm_clock_mhz": {"min": min(sm), "median": float(np.median(sm)), "max": max(sm)} if sm else None,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--pool", type=Path, required=True)
    parser.add_argument("--split", type=Path, help="TOML/JSON with scenario lists per split")
    parser.add_argument("--split-name", default=None, help="split to use, e.g. dev or heldout")
    parser.add_argument("--dtype", choices=("float32", "float64"), required=True)
    parser.add_argument("--batches", required=True, help="comma-separated batch sizes")
    parser.add_argument("--solvers", nargs="+", required=True, help="registry names, optional @nocmdbuf")
    parser.add_argument("--seed", type=int, default=0, help="order and B-sequence seed")
    parser.add_argument("--tile-seed", type=int, default=None, help="batch composition seed (default: --seed)")
    parser.add_argument("--warmups", type=int, default=5)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--repeats", type=int, default=20)
    parser.add_argument("--data-mode", choices=("pool", "replicate", "nan"), default="pool",
                        help="data-dependence checks: replicate one problem B times, or put NaN into "
                             "the linear cost of half the batch")
    parser.add_argument("--exclude", nargs="*", default=[],
                        help="B:solver pairs not run (memory screen); recorded as skipped_by_model")
    parser.add_argument("--max-load", type=float, default=None, help="invalidate if 1-min load exceeds this")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--no-telemetry", action="store_true")
    parser.add_argument("--platform", choices=("gpu", "cpu"), default="gpu",
                        help="CPU is for pipeline and numerical smoke checks")
    parser.add_argument("--allow-shared-gpu", action="store_true",
                        help="retain paired timing with foreign GPU processes and record the interference")
    parser.add_argument("--kkt-diagnostics", action="store_true",
                        help="record inferred-dual KKT residuals outside timing, without changing legality")
    args = parser.parse_args()
    if args.out.exists():
        parser.error(f"{args.out} exists; runs are append-only")

    import jax
    jax.config.update("jax_enable_x64", args.dtype == "float64")
    jax.config.update("jax_default_matmul_precision", "highest")
    jax.config.update("jax_compilation_cache_dir", None)

    from batch_or_time_mpc import harness, solvers, telemetry, workloads

    args.out.parent.mkdir(parents=True, exist_ok=True)
    log_lines = []

    def log(message):
        print(message, flush=True)
        log_lines.append(message)

    device = jax.devices(args.platform)[0]
    index = telemetry.physical_gpu() or str(device.id)
    on_gpu = args.platform == "gpu"
    manifest = telemetry.environment({"platform": args.platform, "device_kind": device.device_kind,
                                      "argv": vars(args) | {"pool": str(args.pool), "out": str(args.out),
                                                             "split": str(args.split) if args.split else None}})
    if on_gpu and manifest.get("gpu") is None:
        manifest.update(gpu=telemetry.gpu_static(index), gpu_index=index)
    if not on_gpu:
        manifest.update(gpu=None, gpu_index=None)
    uuid = (manifest.get("gpu") or {}).get("uuid")

    def host_state():
        return {"host": telemetry.host_load(), "gpu_processes": telemetry.gpu_processes(uuid) if on_gpu else []}

    def calibrate():
        return harness.calibration(device) if on_gpu else harness.calibration(device, repeats=12, warm_seconds=0)

    start_state = host_state()

    scenarios = None
    if args.split:
        scenarios = set(map(str, workloads.load_splits(args.split)[args.split_name]))
    problems, metas = workloads.load_pool(args.pool, scenarios)
    references, hashes = workloads.references(args.pool, problems, metas, args.dtype)
    dtype = np.dtype(args.dtype)
    cast = [workloads.cast(p, dtype) for p in problems]
    horizon, n, m = problems[0].B.shape
    registry = solvers.build({harness.parse_variant(spec)[0] for spec in args.solvers})
    variants = {spec: registry[harness.parse_variant(spec)[0]] for spec in args.solvers}
    batch_sizes = [int(b) for b in args.batches.split(",")]
    rng = np.random.default_rng(args.seed)

    telemetry_path = args.out.with_suffix(".gpu.csv")
    context = telemetry.Telemetry(index, telemetry_path) if on_gpu and not args.no_telemetry else None
    if context:
        context.__enter__()
    try:
        calibration_start = calibrate()
        points = []
        for B in rng.permutation(batch_sizes).tolist():
            tile_seed = args.seed if args.tile_seed is None else args.tile_seed
            indices = workloads.batch_indices(len(cast), B, tile_seed)
            if args.data_mode == "replicate":
                indices = np.full_like(indices, indices[0])
            log(f"{args.pool.name} {args.dtype} N={horizon} B={B}")
            protocol = harness.Protocol(args.warmups, args.rounds, args.repeats,
                                        args.seed * 100_003 + B, 1.0 if on_gpu else 0.0)
            batch_problems = [cast[i] for i in indices]
            if args.data_mode == "nan":
                batch_problems = [p._replace(q=np.full_like(p.q, np.nan)) if j % 2 else p
                                  for j, p in enumerate(batch_problems)]
            excluded = {spec for item in args.exclude for b, spec in [item.split(":", 1)] if int(b) == B}
            record = harness.measure_batch(
                batch_problems, [references[i] for i in indices],
                {spec: fn for spec, fn in variants.items() if spec not in excluded},
                device, dtype, protocol, log, kkt_diagnostics=args.kkt_diagnostics,
            )
            for spec in sorted(excluded & set(variants)):
                record["variants"][spec] = {"status": "skipped_by_model"}
            record["problem_indices"] = indices.tolist()
            points.append(record)
        calibration_end = calibrate()
    finally:
        if context:
            context.__exit__(None, None, None)

    end_state = host_state()
    reasons = []
    own = os.getpid()
    for when, state in (("start", start_state), ("end", end_state)):
        foreign = [p for p in state["gpu_processes"] if p["pid"] != own]
        if foreign and not args.allow_shared_gpu:
            reasons.append(f"foreign_gpu_process_{when}:{[p['pid'] for p in foreign]}")
        if args.max_load is not None and state["host"]["loadavg"][0] > args.max_load:
            reasons.append(f"host_load_{when}:{state['host']['loadavg'][0]:.1f}")
    null = np.array(calibration_start["null_ms"])
    null_mad = float(np.median(np.abs(null - np.median(null))))
    null_drift = abs(calibration_end["null_median_ms"] - calibration_start["null_median_ms"])
    # Recorded only: in the scale pilot the start/end null-op floor drifted by a median 50% while
    # timings stayed stable, so it is not an invalidation signal (see preregistration §4).
    null_drift_fraction = null_drift / calibration_start["null_median_ms"]
    canary = np.array(calibration_start["canary_ms"])
    mad = float(np.median(np.abs(canary - np.median(canary))))
    drift = abs(calibration_end["canary_median_ms"] - calibration_start["canary_median_ms"])
    if on_gpu and drift > max(0.10 * calibration_start["canary_median_ms"], 3 * mad):
        reasons.append(f"canary_drift:{drift:.4f}ms")
    gpu_events = summarize_telemetry(telemetry_path) if context else None
    if gpu_events and gpu_events["thermal_samples"]:
        reasons.append(f"thermal_slowdown_samples:{gpu_events['thermal_samples']}")

    report = {
        "kind": "block",
        "manifest": manifest,
        "data_mode": args.data_mode,
        "workload": {"pool": str(args.pool), "N": horizon, "n": n, "m": m, "pool_size": len(cast),
                     "scenarios": sorted({str(meta.get("scenario")) for meta in metas}),
                     "scenario_by_index": [str(meta.get("scenario") or meta["file"]) for meta in metas],
                     "input_hashes": hashes, "input_transform": "symmetrized Q and R"},
        "dtype": args.dtype,
        "solvers": args.solvers,
        "start": start_state, "end": end_state,
        "calibration": {"start": calibration_start, "end": calibration_end},
        "telemetry_csv": telemetry_path.name if context else None,
        "gpu_events": gpu_events,
        "shared_gpu_allowed": args.allow_shared_gpu and on_gpu,
        "null_floor_drift_fraction": null_drift_fraction,
        "invalid_reasons": reasons,
        "valid": not reasons,
        "points": points,
        "log": log_lines,
    }
    tmp = args.out.with_suffix(".tmp")
    tmp.write_text(json.dumps(report, allow_nan=False, default=float) + "\n")
    tmp.replace(args.out)
    log(f"wrote {args.out}; valid={not reasons} {reasons}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

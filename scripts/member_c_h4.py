"""H4 support: freeze an overhead sensitivity prediction, time both modes, score their shift."""

import argparse
from contextlib import nullcontext
import csv
from hashlib import sha256
import os
from pathlib import Path
from time import perf_counter_ns

import numpy as np

from batch_or_time_mpc.selector_h4 import MODES, PAIR, predict_h4, score_h4
from member_c import read, read_frozen, write


def predict(args):
    with args.overheads.open(newline="", encoding="utf-8") as stream:
        budget = list(csv.DictReader(stream))
    report = predict_h4(read(args.plan), read_frozen(args.base_predictions), budget, args.provenance,
                        use_calibrated=args.calibrated)
    write(args.out, report)
    checksum = sha256(args.out.read_bytes()).hexdigest()
    args.out.with_suffix(".sha256").write_text(f"{checksum}  {args.out.name}\n", encoding="ascii")
    print(f"frozen H4 SHA256 {checksum}")


def evaluate(args):
    write(args.out, score_h4(read(args.plan), read_frozen(args.predictions), [read(p) for p in args.measurements]))


def measure(args):
    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    import jax

    from batch_or_time_mpc import harness, solvers, telemetry, workloads
    from batch_or_time_mpc.lq import verify

    batches = sorted(set(map(int, args.batches.split(","))))
    if min(batches) < 1 or args.repeats < 1 or args.warmups < 0 or args.out.exists():
        raise ValueError("positive batches/repeats and a new output path are required")
    index = telemetry.physical_gpu() or "0"
    gpu = telemetry.gpu_static(index) if args.platform == "gpu" else {}
    if args.platform == "gpu" and not gpu.get("uuid"):
        raise RuntimeError("H4 measure requires an identifiable GPU")
    start_processes = telemetry.gpu_processes(gpu["uuid"]) if gpu else []
    if start_processes and not args.allow_shared_gpu:
        raise RuntimeError("H4 measure requires an idle GPU")
    jax.config.update("jax_enable_x64", args.dtype == "float64")
    jax.config.update("jax_default_matmul_precision", "highest")
    jax.config.update("jax_compilation_cache_dir", None)
    device = jax.devices(args.platform)[0]
    cases, metas = workloads.load_pool(args.pool)
    horizon = cases[0].B.shape[0]
    if horizon > 32:
        raise ValueError("H4 is scoped to N <= 32")
    references, hashes = workloads.references(args.pool, cases, metas, args.dtype)
    cases = [workloads.cast(case, args.dtype) for case in cases]
    variants = {key: jax.vmap(fn) for key, fn in solvers.build(PAIR).items()}
    rng = np.random.default_rng(args.seed)
    cells = []
    start_state = telemetry.host_load()
    trace = jax.profiler.trace(str(args.trace_dir)) if args.trace_dir else nullcontext()
    for B in batches:
        indices = workloads.batch_indices(len(cases), B, args.tile_seed)
        batch = jax.block_until_ready(jax.device_put(harness.stack([cases[i] for i in indices]), device))
        calls = {"eager": variants, "jit": {key: jax.jit(fn).lower(batch).compile() for key, fn in variants.items()}}
        row = {"pool": args.pool.name, "dtype": args.dtype, "B": B, "N": horizon,
               "problem_indices": indices.tolist(), "modes": {}}
        for mode in rng.permutation(MODES).tolist():
            mode_rows = {}
            with jax.disable_jit(mode == "eager"):
                for key, fn in calls[mode].items():
                    x, u = jax.device_get(jax.block_until_ready(fn(batch)))
                    checks = [verify(cases[i], a, b, references[i]) for i, a, b in zip(indices, x, u, strict=True)]
                    mode_rows[key] = {"status": "ok" if all(r["passed"] for r in checks) else "accuracy_fail",
                                      "checks": harness.check_summary(checks), "samples_ms": []}
                    for _ in range(args.warmups):
                        jax.block_until_ready(fn(batch))
                for _ in range(args.repeats):
                    for key in rng.permutation(PAIR).tolist():
                        start = perf_counter_ns()
                        jax.block_until_ready(calls[mode][key](batch))
                        mode_rows[key]["samples_ms"].append((perf_counter_ns() - start) / 1e6)
                for row_mode in mode_rows.values():
                    row_mode["median_ms"] = float(np.median(row_mode["samples_ms"]))
            row["modes"][mode] = mode_rows
        cells.append(row)
        print(f"H4 {args.pool.name} {args.dtype} B={B}: "
              + "; ".join(f"{mode} {key} {row['modes'][mode][key]['median_ms']:.4f} ms"
                          for mode in MODES for key in PAIR), flush=True)
    # Trace calls after timing; traces must not affect the measured samples.
    with trace:
        if args.trace_dir:
            for mode in MODES:
                with jax.disable_jit(mode == "eager"):
                    for key in PAIR:
                        with jax.profiler.TraceAnnotation(f"member-c-h4:{mode}:{key}:B={B}"):
                            jax.block_until_ready(calls[mode][key](batch))
    foreign = [p for p in telemetry.gpu_processes(gpu["uuid"]) if p["pid"] != os.getpid()] if gpu else []
    if foreign and not args.allow_shared_gpu:
        raise RuntimeError(f"another GPU process appeared: {foreign}")
    environment = telemetry.environment()
    environment.update(gpu=gpu or None, gpu_index=index if gpu else None)
    write(args.out, {"kind": "selector-h4-measurement-v1", "platform": args.platform,
                     "device": device.device_kind, "environment": environment,
                     "input_hashes": hashes, "tile_seed": args.tile_seed,
                     "start": start_state, "end": telemetry.host_load(),
                     "shared_gpu_allowed": args.allow_shared_gpu and bool(gpu),
                     "foreign_gpu_processes": {"start": start_processes, "end": foreign},
                     "trace_batch": B if args.trace_dir else None, "cells": cells})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("predict")
    p.set_defaults(fn=predict)
    p.add_argument("--plan", type=Path, required=True)
    p.add_argument("--base-predictions", type=Path, required=True)
    p.add_argument("--overheads", type=Path, required=True, help="CSV pool,dtype,B,mode,solver,fixed_ms")
    p.add_argument("--provenance", required=True, help="independent measurement method or sensitivity assumption")
    p.add_argument("--calibrated", action="store_true")
    p.add_argument("--out", type=Path, required=True)
    m = sub.add_parser("measure")
    m.set_defaults(fn=measure)
    m.add_argument("--pool", type=Path, required=True)
    m.add_argument("--dtype", choices=("float32", "float64"), required=True)
    m.add_argument("--platform", choices=("cpu", "gpu"), default="gpu")
    m.add_argument("--allow-shared-gpu", action="store_true")
    m.add_argument("--batches", default="1,2,4")
    m.add_argument("--repeats", type=int, default=5)
    m.add_argument("--warmups", type=int, default=2)
    m.add_argument("--seed", type=int, default=19)
    m.add_argument("--tile-seed", type=int, default=11)
    m.add_argument("--trace-dir", type=Path, help="optional JAX trace, last batch only, recorded outside timing")
    m.add_argument("--out", type=Path, required=True)
    s = sub.add_parser("score")
    s.set_defaults(fn=evaluate)
    s.add_argument("--plan", type=Path, required=True)
    s.add_argument("--predictions", type=Path, required=True)
    s.add_argument("--measurements", type=Path, nargs="+", required=True)
    s.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    try:
        args.fn(args)
    except (KeyError, OSError, RuntimeError, ValueError) as error:
        parser.exit(1, f"{args.command}: {error}\n")


if __name__ == "__main__":
    main()

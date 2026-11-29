"""Time the mpx serial and scan solvers over batch sizes for one workload and one precision.

Solutions are checked once per solver against the FP64 references of `workload_stats.py`
(the error of a given input does not depend on the batch it is solved in). Every batch size is
then timed with interleaved solver order. Batches larger than the number of distinct inputs
repeat inputs. Configurations whose inputs exceed the GPU memory, or that fail with an
out-of-memory error during compilation or execution, are recorded and larger batches of that
solver are skipped.
"""

import argparse
import json
import os
import platform
import subprocess
from pathlib import Path
from time import perf_counter_ns

import jax
import jaxlib
import numpy as np

from batch_or_time_mpc.lq import LQProblem, load, verify


def is_oom(error: Exception) -> bool:
    # XLA reports a failed autotuning search (when its scratch allocations or the reference run
    # do not fit) as "No valid config found" or "No reference output found" rather than
    # RESOURCE_EXHAUSTED.
    text = str(error)
    return any(key in text for key in ("RESOURCE_EXHAUSTED", "Out of memory", "out of memory",
                                       "No valid config found", "No reference output found"))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workload", type=Path)
    parser.add_argument("--dtype", choices=("float32", "float64"), required=True)
    parser.add_argument("--batches", type=int, nargs="+", default=[1, 4, 16, 64, 256, 1024, 4096])
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--warmups", type=int, default=3)
    parser.add_argument("--max-repeats", type=int, default=30)
    parser.add_argument("--min-repeats", type=int, default=5)
    parser.add_argument("--budget-s", type=float, default=20.0, help="timing budget per batch size")
    parser.add_argument("--memory-fraction", type=float, default=0.8)
    parser.add_argument("--segment-lengths", type=int, nargs="*", default=[],
                        help="also time the segmented solver with these segment lengths (capped at N)")
    parser.add_argument("--no-mpx", action="store_true", help="time only the segmented solvers")
    args = parser.parse_args()
    jax.config.update("jax_enable_x64", args.dtype == "float64")
    jax.config.update("jax_default_matmul_precision", "highest")
    from batch_or_time_mpc.measurement import make_solvers

    device = jax.devices("gpu")[0]
    stats = json.loads((args.workload / "stats.json").read_text())
    paths = sorted(args.workload.glob("*-N*-[0-9][0-9][0-9][0-9].npz"))
    problems = [LQProblem(*(a.astype(args.dtype) for a in load(path)[0])) for path in paths]
    references = np.load(args.workload / "reference.npz")
    solvers = {} if args.no_mpx else make_solvers()
    if args.segment_lengths:
        from batch_or_time_mpc.segmented import MODES, make_segmented
        horizon = problems[0].B.shape[0]
        for L in sorted({min(L, horizon) for L in args.segment_lengths}):
            for mode in MODES if L < horizon else MODES[:1]:
                solvers[f"seg_{mode}_L{L}"] = make_segmented(L, mode)
    gpu_memory = device.memory_stats().get("bytes_limit") if hasattr(device, "memory_stats") else None
    per_input = sum(a.nbytes for a in problems[0])

    report = {
        "workload": str(args.workload), **{k: stats[k] for k in ("robot", "N", "n", "m", "inputs")},
        "dtype": args.dtype, "device": device.device_kind, "gpu_bytes_limit": gpu_memory,
        "jax_version": jax.__version__, "jaxlib_version": jaxlib.__version__,
        "python_version": platform.python_version(),
        "git_revision": subprocess.check_output(
            ["git", "-C", Path(__file__).resolve().parents[1], "rev-parse", "HEAD"], text=True).strip(),
        "visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "settings": {k: getattr(args, k) for k in ("warmups", "max_repeats", "min_repeats", "budget_s",
                                                   "segment_lengths")},
        "checks": {}, "points": [],
    }

    # Accuracy check on the reference subset.
    subset = [problems[i] for i in references["indices"]]
    batch = jax.device_put(LQProblem(*(np.stack(a) for a in zip(*subset))), device)
    for name, solver in solvers.items():
        states, controls = jax.device_get(solver(batch))
        checks = [
            verify(case, x, u, (rx, ru), args.dtype)
            for case, x, u, rx, ru in zip(subset, states, controls,
                                          references["states"], references["controls"], strict=True)
        ]
        report["checks"][name] = {
            "passed": sum(c["passed"] for c in checks), "total": len(checks),
            "max_relative_state_error": max(c.get("relative_state_error", np.inf) for c in checks),
            "max_relative_control_error": max(c.get("relative_control_error", np.inf) for c in checks),
        }
        print(f"check {name}: {report['checks'][name]}", flush=True)
    del batch

    active = set(solvers)
    rng = np.random.default_rng(0)
    host = LQProblem(*(np.stack(a) for a in zip(*problems)))
    for size in args.batches:
        point = {"B": size, "solvers": {}}
        input_bytes = per_input * size
        if gpu_memory and input_bytes > args.memory_fraction * gpu_memory:
            for name in solvers:
                point["solvers"][name] = {"status": "input_exceeds_memory", "input_bytes": input_bytes}
            report["points"].append(point)
            print(f"B={size}: inputs need {input_bytes / 2**30:.1f} GiB, skipped", flush=True)
            continue
        distinct = min(size, len(problems))
        try:
            data = jax.device_put(LQProblem(*(a[:distinct] for a in host)), device)
            if size > distinct:  # repeat inputs on the device rather than on the host
                indices = jax.device_put(np.arange(size) % distinct, device)
                data = jax.tree.map(lambda a: a[indices], data)
            jax.block_until_ready(data)
        except Exception as error:  # noqa: BLE001
            if not is_oom(error):
                raise
            for name in solvers:
                point["solvers"][name] = {"status": "input_oom", "input_bytes": input_bytes}
            report["points"].append(point)
            continue
        executables = {}
        for name in sorted(solvers):
            if name not in active:
                point["solvers"][name] = {"status": "skipped_after_oom"}
                continue
            try:
                start = perf_counter_ns()
                executable = solvers[name].lower(data).compile()
                compile_ms = (perf_counter_ns() - start) / 1e6
                for _ in range(args.warmups):
                    jax.block_until_ready(executable(data))
                memory = executable.memory_analysis()
                executables[name] = executable
                point["solvers"][name] = {
                    "status": "ok", "compile_ms": compile_ms, "solve_ms": [],
                    "temp_bytes": memory.temp_size_in_bytes if memory else None, "input_bytes": input_bytes,
                }
            except Exception as error:  # noqa: BLE001
                if not is_oom(error):
                    raise
                point["solvers"][name] = {"status": "oom", "input_bytes": input_bytes, "error": str(error)[:300]}
                active.discard(name)
        deadline = perf_counter_ns() + args.budget_s * 1e9
        for repeat in range(args.max_repeats):
            if repeat >= args.min_repeats and perf_counter_ns() > deadline:
                break
            for name in rng.permutation(sorted(executables)).tolist():
                try:
                    start = perf_counter_ns()
                    jax.block_until_ready(executables[name](data))
                    point["solvers"][name]["solve_ms"].append((perf_counter_ns() - start) / 1e6)
                except Exception as error:  # noqa: BLE001
                    if not is_oom(error):
                        raise
                    point["solvers"][name] = {"status": "oom", "input_bytes": input_bytes, "error": str(error)[:300]}
                    active.discard(name)
                    executables.pop(name)
                    break
        for name, result in point["solvers"].items():
            samples = result.get("solve_ms")
            if samples:
                result["median_ms"] = float(np.median(samples))
                result["iqr_ms"] = float(np.percentile(samples, 75) - np.percentile(samples, 25))
                result["p95_ms"] = float(np.percentile(samples, 95))
            print(f"B={size} {name}: {result['status']}"
                  + (f", {result['median_ms']:.3f} ms median of {len(samples)}" if samples else ""), flush=True)
        report["points"].append(point)
        del data, executables
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, indent=1, allow_nan=True) + "\n")
    args.report.write_text(json.dumps(report, indent=1, allow_nan=True) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

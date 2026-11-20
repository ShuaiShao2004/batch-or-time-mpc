"""Check and time the two mpx LQ solvers on saved, equally shaped inputs."""

import argparse
import json
import os
from pathlib import Path
import platform
import subprocess
from time import perf_counter_ns

import jax
import jaxlib
import numpy as np

from batch_or_time_mpc.lq import LQProblem, dense_reference, load, verify


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path, nargs="+")
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--platform", choices=("cpu", "gpu"), default="gpu")
    parser.add_argument("--dtype", choices=("float32", "float64"), default="float64")
    parser.add_argument("--repeats", type=int, default=20)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    jax.config.update("jax_enable_x64", args.dtype == "float64")
    jax.config.update("jax_default_matmul_precision", "highest")
    from jax_ocp_solvers import primal_tvlqr

    device = jax.devices(args.platform)[0]
    problems, metadata = zip(*(load(path) for path in args.inputs), strict=True)
    dtype = np.dtype(args.dtype)
    problems = [LQProblem(*(array.astype(dtype) for array in case)) for case in problems]
    reference = [dense_reference(case) for case in problems]
    data = LQProblem(*(np.stack(items) for items in zip(*problems, strict=True)))

    transfer_start = perf_counter_ns()
    device_data = jax.block_until_ready(jax.device_put(data, device))
    transfer_ms = (perf_counter_ns() - transfer_start) / 1e6
    horizon, n, m = problems[0].B.shape
    repository = Path(__file__).resolve().parents[1]
    version = subprocess.check_output(
        ["git", "-C", repository, "rev-parse", "HEAD"], text=True
    ).strip()
    changes = subprocess.check_output(
        ["git", "-C", repository, "status", "--porcelain"], text=True
    )
    report = {
        "kind": "smoke",
        "git_revision": version,
        "git_dirty": bool(changes.strip()),
        "python_version": platform.python_version(),
        "jaxlib_version": jaxlib.__version__,
        "platform": args.platform,
        "device": device.device_kind,
        "visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "jax_version": jax.__version__,
        "matmul_precision": jax.config.jax_default_matmul_precision,
        "dtype": args.dtype,
        "B": len(problems),
        "N": horizon,
        "n": n,
        "m": m,
        "inputs": [{"path": str(path), **meta} for path, meta in zip(args.inputs, metadata, strict=True)],
        "input_transfer_ms": transfer_ms,
        "repeats": args.repeats,
        "solvers": {},
    }
    if args.platform == "gpu":
        first_gpu = (os.environ.get("CUDA_VISIBLE_DEVICES") or str(device.id)).split(",")[0]
        gpu_info = subprocess.check_output([
            "nvidia-smi", f"--id={first_gpu}", "--query-gpu=driver_version,memory.total",
            "--format=csv,noheader,nounits",
        ], text=True).strip()
        driver, memory = (field.strip() for field in gpu_info.split(","))
        report.update(gpu_driver=driver, gpu_memory_mib=int(memory))

    for name, backward, forward in (
        ("mpx_serial", primal_tvlqr.tvlqr, primal_tvlqr.rollout),
        ("mpx_scan", primal_tvlqr.tvlqr_gpu, primal_tvlqr.rollout_gpu),
    ):
        def solve_lq(case):
            K, k, _, _ = backward(*case[:-1], case.c[1:])
            return forward(K, k, case.c[0], case.A, case.B, case.c[1:])

        solve_batch = jax.jit(jax.vmap(solve_lq))
        compile_start = perf_counter_ns()
        executable = solve_batch.lower(device_data).compile()
        compile_ms = (perf_counter_ns() - compile_start) / 1e6
        states, controls = jax.device_get(jax.block_until_ready(executable(device_data)))
        if states.dtype != dtype or controls.dtype != dtype:
            raise TypeError(f"{name} returned {states.dtype} and {controls.dtype}, expected {dtype}")
        checks = [
            verify(case, x, u, ref, args.dtype)
            for case, x, u, ref in zip(problems, states, controls, reference, strict=True)
        ]
        verified = all(check["passed"] for check in checks)
        samples = []
        if verified:
            for _ in range(args.repeats):
                start = perf_counter_ns()
                jax.block_until_ready(executable(device_data))
                samples.append((perf_counter_ns() - start) / 1e6)
        report["solvers"][name] = {
            "verified": verified,
            "compile_ms": compile_ms,
            "solve_ms": samples,
            "median_ms": float(np.median(samples)) if samples else None,
            "p95_ms": float(np.percentile(samples, 95)) if samples else None,
            "checks": checks,
        }
        if samples:
            print(f"{name}: {np.median(samples):.3f} ms median; reference checks passed", flush=True)
        else:
            failed = sorted({key for check in checks for key in check["failed_checks"]})
            print(f"{name}: reference checks failed: {', '.join(failed)}", flush=True)

    args.report.parent.mkdir(parents=True, exist_ok=True)
    with args.report.open("x") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    return int(not all(result["verified"] for result in report["solvers"].values()))


if __name__ == "__main__":
    raise SystemExit(main())

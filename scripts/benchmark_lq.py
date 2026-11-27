"""Check and time the two mpx LQ solvers on saved, equally shaped inputs."""

import argparse
import json
import os
from pathlib import Path
import platform
import subprocess
import tomllib

import jax
import jaxlib
import numpy as np

from batch_or_time_mpc.lq import LQProblem, canonicalize, load
from batch_or_time_mpc.reference import structured_reference
from batch_or_time_mpc.measurement import Timing, make_solvers, measure


def environment(device, platform_name, dtype) -> dict:
    repository = Path(__file__).resolve().parents[1]
    version = subprocess.check_output(
        ["git", "-C", repository, "rev-parse", "HEAD"], text=True
    ).strip()
    changes = subprocess.check_output(
        ["git", "-C", repository, "status", "--porcelain"], text=True
    )
    metadata = {
        "git_revision": version,
        "git_dirty": bool(changes.strip()),
        "python_version": platform.python_version(),
        "jaxlib_version": jaxlib.__version__,
        "platform": platform_name,
        "device": device.device_kind,
        "visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "jax_version": jax.__version__,
        "matmul_precision": jax.config.jax_default_matmul_precision,
        "dtype": dtype,
    }
    if platform_name == "gpu":
        first_gpu = (os.environ.get("CUDA_VISIBLE_DEVICES") or str(device.id)).split(",")[0]
        gpu_info = subprocess.check_output([
            "nvidia-smi", f"--id={first_gpu}", "--query-gpu=driver_version,memory.total",
            "--format=csv,noheader,nounits",
        ], text=True).strip()
        driver, memory = (field.strip() for field in gpu_info.split(","))
        metadata.update(gpu_driver=driver, gpu_memory_mib=int(memory))
    return metadata


def pilot_batches(inputs, plan):
    protocol = plan["benchmark"]
    expected = {scenario["name"] for scenario in plan["scenarios"]}
    for panel in plan["simulation"]["seeds"]:
        by_scenario = {}
        for index, meta in enumerate(inputs):
            if meta["seed"] == panel:
                by_scenario.setdefault(meta["scenario"], []).append(index)
        if by_scenario.keys() != expected:
            raise ValueError(f"Panel {panel} has incomplete trajectories")
        if len({len(indices) for indices in by_scenario.values()}) != 1:
            raise ValueError(f"Panel {panel} has unequal trajectory lengths")
        for indices in by_scenario.values():
            steps = [inputs[index]["simulation_step"] for index in indices]
            if len(steps) != len(set(steps)):
                raise ValueError(f"Panel {panel} has duplicate trajectory steps")

        rng = np.random.default_rng(protocol["seed"] + panel)
        order = rng.permutation(sorted(by_scenario)).tolist()
        queues = [rng.permutation(by_scenario[scenario]).tolist() for scenario in order]
        balanced = [index for group in zip(*queues, strict=True) for index in group]
        for size in protocol["batch_sizes"]:
            if size < 1 or size > len(balanced):
                raise ValueError(f"Panel {panel} has {len(balanced)} cases, requested B={size}")
            yield panel, balanced[:size]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path, nargs="+")
    parser.add_argument("--plan", type=Path, help="TOML plan for a Go2 pilot sweep")
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--platform", choices=("cpu", "gpu"), default="gpu")
    parser.add_argument("--dtype", choices=("float32", "float64"), default="float64")
    parser.add_argument("--repeats", type=int, default=20)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    jax.config.update("jax_enable_x64", args.dtype == "float64")
    jax.config.update("jax_default_matmul_precision", "highest")
    device = jax.devices(args.platform)[0]
    plan = tomllib.loads(args.plan.read_text()) if args.plan else None
    if plan:
        control = plan["benchmark"]
        if any(control[key] < 1 for key in ("warmups", "rounds", "repeats_per_round")):
            parser.error("pilot warmups, rounds and repeats must be positive")
    paths = args.inputs
    if len(paths) == 1 and paths[0].is_dir():
        paths = sorted(paths[0].glob("*.npz"))
    if not paths:
        parser.error("no NPZ input files found")

    cases, metadata = zip(*(load(path) for path in paths), strict=True)
    if len({case.B.shape for case in cases}) != 1:
        parser.error("inputs must share N, n and m")
    inputs = [{"path": str(path), **meta} for path, meta in zip(paths, metadata, strict=True)]
    jobs = list(pilot_batches(inputs, plan)) if plan else [(None, list(range(len(cases))))]
    dtype = np.dtype(args.dtype)
    # Q and R are symmetrized before casting: the optimum is unchanged and every solver sees the
    # same canonical input.
    problems = [LQProblem(*(array.astype(dtype) for array in canonicalize(case))) for case in cases]
    solvers = make_solvers()
    used = sorted({index for _, batch in jobs for index in batch})
    print(f"Computing CPU reference for {len(used)} inputs", flush=True)
    reference = {index: structured_reference(problems[index])[:2] for index in used}

    horizon, n, m = cases[0].B.shape
    report = {
        **environment(device, args.platform, args.dtype),
        "kind": "pilot" if plan else "smoke",
        "input_transform": "symmetrized Q and R",
        "reference": "sparse LU with extended-precision refinement",
        "N": horizon,
        "n": n,
        "m": m,
        "inputs": inputs,
    }
    points = []
    for panel, indices in jobs:
        if plan:
            print(f"Panel {panel}, B={len(indices)}", flush=True)
            timing = Timing(
                control["warmups"], control["rounds"], control["repeats_per_round"],
                control["seed"] + panel * 1000 + len(indices),
            )
        else:
            timing = Timing(1, 1, args.repeats, 0)
        result = measure(
            [problems[i] for i in indices], [reference[i] for i in indices],
            solvers, device, args.dtype, timing,
        )
        points.append({"panel": panel, "B": len(indices), "sample_indices": indices,
                       "timing": timing._asdict(), **result})

    if plan:
        report.update(plan=plan, points=points)
    else:
        report.update(repeats=args.repeats, **points[0])
    args.report.parent.mkdir(parents=True, exist_ok=True)
    with args.report.open("x") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    return int(any(not row["verified"] for point in points for row in point["solvers"].values()))


if __name__ == "__main__":
    raise SystemExit(main())

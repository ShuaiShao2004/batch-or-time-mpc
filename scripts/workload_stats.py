"""Reference solutions and condition-number estimates for one exported workload directory.

Writes `reference.npz` (FP64 sparse-LU solutions for an evenly spaced subset of the inputs) and
`stats.json` (dimensions, input count, condition-number distribution) next to the inputs.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from batch_or_time_mpc.lq import load, sparse_reference


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workload", type=Path)
    parser.add_argument("--references", type=int, default=32)
    args = parser.parse_args()
    paths = sorted(args.workload.glob("*-N*-[0-9][0-9][0-9][0-9].npz"))
    if not paths:
        raise SystemExit(f"{args.workload}: no inputs")
    chosen = np.unique(np.linspace(0, len(paths) - 1, min(args.references, len(paths))).round().astype(int))
    states, controls, conditions = [], [], []
    for index in chosen:
        problem, _ = load(paths[index])
        x, u, cond = sparse_reference(problem, condition=True)
        states.append(x); controls.append(u); conditions.append(cond)
    np.savez(args.workload / "reference.npz", indices=chosen, states=np.array(states),
             controls=np.array(controls), condition=np.array(conditions),
             files=np.array([paths[i].name for i in chosen]))
    problem, metadata = load(paths[0])
    horizon, n, m = problem.B.shape
    stats = {
        "robot": metadata.get("robot"), "N": horizon, "n": n, "m": m, "inputs": len(paths),
        "source_dtype": metadata.get("source_dtype"),
        "bytes_per_input_fp64": int(sum(np.asarray(a).size for a in problem) * 8),
        "condition_1norm": {
            "count": len(conditions),
            "min": float(np.min(conditions)), "median": float(np.median(conditions)),
            "max": float(np.max(conditions)),
        },
    }
    (args.workload / "stats.json").write_text(json.dumps(stats, indent=2) + "\n")
    print(json.dumps(stats))


if __name__ == "__main__":
    main()

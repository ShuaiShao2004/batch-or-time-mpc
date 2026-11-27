"""Check the segmented solver against the FP64 references of workload directories.

For every workload, precision, segment length and inter-segment mode, the reference subset of
`workload_stats.py` is solved and checked with the criterion of `lq.verify`. One line per
configuration is printed and all results are written to a JSON report.
"""

import argparse
import json
from pathlib import Path

import jax
import numpy as np

from batch_or_time_mpc.lq import LQProblem, load, verify


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workloads", type=Path, nargs="+")
    parser.add_argument("--dtype", choices=("float64", "float32"), required=True)
    parser.add_argument("--lengths", type=int, nargs="+", default=[1, 2, 3, 4, 8, 16, 64, 512])
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    jax.config.update("jax_enable_x64", args.dtype == "float64")
    jax.config.update("jax_default_matmul_precision", "highest")
    from batch_or_time_mpc.segmented import MODES, make_segmented

    results = []
    for workload in args.workloads:
        references = np.load(workload / "reference.npz")
        paths = sorted(workload.glob("*-N*-[0-9][0-9][0-9][0-9].npz"))
        subset = [load(paths[i])[0] for i in references["indices"]]
        horizon = subset[0].B.shape[0]
        for dtype in [args.dtype]:
            cases = [LQProblem(*(a.astype(dtype) for a in case)) for case in subset]
            batch = LQProblem(*(np.stack(a) for a in zip(*cases)))
            for L in sorted({min(L, horizon) for L in args.lengths}):
                for mode in MODES if L < horizon else MODES[:1]:
                    states, controls = jax.device_get(make_segmented(L, mode)(batch))
                    if states.dtype != np.dtype(dtype):
                        raise TypeError(f"returned {states.dtype}, expected {dtype}")
                    checks = [verify(case, x, u, (rx, ru), dtype) for case, x, u, rx, ru in zip(
                        cases, states, controls, references["states"], references["controls"])]
                    row = {
                        "workload": str(workload), "N": horizon, "dtype": dtype, "L": L, "mode": mode,
                        "passed": sum(c["passed"] for c in checks), "total": len(checks),
                        "max_relative_state_error": max(c.get("relative_state_error", np.inf) for c in checks),
                        "max_relative_control_error": max(
                            c.get("relative_control_error", np.inf) for c in checks),
                    }
                    results.append(row)
                    print(f"{workload.parent.name}-N{horizon} {dtype} L={L} {mode}: {row['passed']}/"
                          f"{row['total']} passed, state {row['max_relative_state_error']:.1e}, "
                          f"control {row['max_relative_control_error']:.1e}", flush=True)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(results, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

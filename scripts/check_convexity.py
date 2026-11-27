"""Count the inputs of exported workloads whose LQ problem is not strictly convex.

An LQ problem is strictly convex exactly when every Riccati matrix G_t = R_t + B_t' P_{t+1} B_t
in the backward recursion is positive definite; this is tested with a Cholesky factorization
in float64.
"""

import argparse
import json
from pathlib import Path

from batch_or_time_mpc.lq import is_strictly_convex, load


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workloads", type=Path, nargs="+")
    args = parser.parse_args()
    for workload in args.workloads:
        paths = sorted(workload.glob("*-N*-[0-9][0-9][0-9][0-9].npz"))
        bad = [path.name for path in paths if not is_strictly_convex(load(path)[0])]
        print(json.dumps({"workload": str(workload), "inputs": len(paths), "not_convex": len(bad)}), flush=True)


if __name__ == "__main__":
    main()

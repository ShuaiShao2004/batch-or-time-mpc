"""Compute and cache CPU references for every pool and precision before timing runs.

Example:
    .venv/bin/python scripts/prepare_references.py data/go2-n25 data/quad-N64 --workers 16
"""

import argparse
import json
from pathlib import Path
from time import perf_counter

from batch_or_time_mpc import workloads


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("pools", type=Path, nargs="+")
    parser.add_argument("--dtypes", nargs="+", default=["float64", "float32"])
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()
    for pool in args.pools:
        problems, metas = workloads.load_pool(pool)
        horizon, n, m = problems[0].B.shape
        for dtype in args.dtypes:
            start = perf_counter()
            workloads.references(pool, problems, metas, dtype, workers=args.workers)
            print(json.dumps({"pool": str(pool), "dtype": dtype, "problems": len(problems),
                              "scenarios": len({meta.get("scenario") for meta in metas}),
                              "N": horizon, "n": n, "m": m,
                              "seconds": round(perf_counter() - start, 1)}), flush=True)


if __name__ == "__main__":
    main()

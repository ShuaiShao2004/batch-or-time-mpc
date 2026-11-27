"""Turn compile-only memory estimates into a linear-in-B model and a skip list for one GPU.

For every (workload, N, precision, solver) the estimate at B=1 and B=4096 gives a line
bytes(B) = a + b*B; the B=256 point checks linearity. A grid cell is skipped when any timed
solver's predicted bytes exceed `fraction` of the GPU memory. The skip list is keyed by pool name.

Example:
    .venv/bin/python scripts/memory_screen.py runs/memory/compile-*.jsonl --gpu-mib 49140 \\
        --out configs/skip-4090.json
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path

POOLS = {"go2": "go2-n{N}", "h1": "h1-n{N}", "srbd": "srbd-n{N}", "quad": "quad-N{N}"}
BATCHES = [2 ** k for k in range(13)]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("files", type=Path, nargs="+")
    parser.add_argument("--gpu-mib", type=float, required=True)
    parser.add_argument("--fraction", type=float, default=0.9)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    points = defaultdict(dict)
    for path in args.files:
        for line in path.read_text().splitlines():
            row = json.loads(line)
            if row.get("status") == "ok":
                points[(row["label"], row["N"], row["dtype"], row["solver"])][row["B"]] = row["estimate_bytes"]
    limit = args.fraction * args.gpu_mib * 2 ** 20
    skip, model, worst = [], {}, 0.0
    for (label, N, dtype, solver), by_B in sorted(points.items()):
        if not {1, 4096} <= by_B.keys():
            continue
        slope = (by_B[4096] - by_B[1]) / 4095
        intercept = by_B[1] - slope
        if 256 in by_B:
            error = abs(intercept + slope * 256 - by_B[256]) / by_B[256]
            worst = max(worst, error)
        model[f"{label}|{N}|{dtype}|{solver}"] = {"intercept": intercept, "slope": slope}
        pool = POOLS.get(label, label + "-N{N}").format(N=N)
        for B in BATCHES:
            if intercept + slope * B > limit:
                skip.append({"pool": pool, "dtype": dtype, "B": B, "solver": solver,
                             "predicted_mib": round((intercept + slope * B) / 2 ** 20)})
    cells = {}
    for row in skip:
        cells.setdefault((row["pool"], row["dtype"], row["B"]), []).append(row)
    out = [{"pool": p, "dtype": d, "B": B, "solvers": [r["solver"] for r in rows],
            "predicted_mib": max(r["predicted_mib"] for r in rows)} for (p, d, B), rows in sorted(cells.items())]
    args.out.write_text(json.dumps(out, indent=1) + "\n")
    (args.out.with_suffix(".model.json")).write_text(json.dumps(model, indent=1) + "\n")
    print(f"linearity check at B=256: worst relative error {worst:.3%}; {len(out)} cells skipped")


if __name__ == "__main__":
    main()

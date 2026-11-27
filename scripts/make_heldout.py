"""List the held-out cells of a grid (preregistration §8) as an explicit, committed file.

Within every (pool, precision) slice the batch sizes are ranked; a cell is held out when
(rank of B + rank of the slice's N within its family) is odd, so held-out cells alternate along
B and the pattern shifts between neighbouring horizons. Entire slices with N = 128 and the
synthetic n = 64 family are held out as well. Holding out restricts only what is handed to the
cost-model owner; B's own analyses (B*, H1-H4) use every cell.

Example:
    .venv/bin/python scripts/make_heldout.py configs/grid-4090.toml --out configs/heldout-4090.json
"""

import argparse
import json
import re
import tomllib
from collections import defaultdict
from pathlib import Path


def family_and_N(pool: str):
    if pool.startswith("syn-"):
        n, N = re.fullmatch(r"syn-n(\d+)-N(\d+)", pool).groups()
        return f"syn-n{n}", int(N)
    family, N = re.fullmatch(r"(.*?)-[nN](\d+)", pool).groups()
    return family, int(N)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("grid", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    grid = tomllib.loads(args.grid.read_text())
    horizons = defaultdict(set)
    for item in grid["slices"]:
        family, N = family_and_N(Path(item["pool"]).name)
        horizons[family].add(N)
    cells = []
    for item in grid["slices"]:
        pool = Path(item["pool"]).name
        family, N = family_and_N(pool)
        n_rank = sorted(horizons[family]).index(N)
        batches = sorted({B for block in item["blocks"] for B in block})
        for dtype in item["dtypes"]:
            for b_rank, B in enumerate(batches):
                whole = N == 128 or family == "syn-n64"
                held = whole or (b_rank + n_rank) % 2 == 1
                cells.append({"pool": pool, "dtype": dtype, "B": B, "heldout": held,
                              "reason": "whole_slice" if whole else ("parity" if held else "dev")})
    args.out.write_text(json.dumps(cells, indent=1) + "\n")
    held = sum(c["heldout"] for c in cells)
    print(f"{len(cells)} cells, {held} held out")


if __name__ == "__main__":
    main()

"""Compare primary speed B* brackets from two grid analyses (second / first).

Example:
    .venv/bin/python scripts/compare_bstar.py analysis-out/a1 analysis-out/a2 --out analysis-out/bstar-comparison.csv
"""

import argparse
import csv
import json
import math
from pathlib import Path

COLUMNS = ("pool", "precision", "server010_low", "server010_high", "merged_low", "merged_high",
           "overlap", "midpoint_ratio_merged_over_server010")


def bracket(entries, key):
    bounds = entries.get(key, {}).get("speed_primary", {}).get("B_star")
    if bounds and all(v is not None and not math.isnan(v) for v in bounds):
        return tuple(bounds)
    return (None, None)


def midpoint(bounds):
    low, high = bounds
    if low is not None and low > 0 and math.isfinite(high):
        return math.sqrt(low * high)


def format_bracket(bounds):
    return "n/a" if bounds[0] is None else f"[{bounds[0]:.8g}, {bounds[1]:.8g}]"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("server010", type=Path)
    parser.add_argument("merged", type=Path)
    parser.add_argument("--out", type=Path, default=Path("analysis-out/bstar-comparison.csv"),
                        help="output CSV (default: %(default)s)")
    args = parser.parse_args()
    base, merged = (json.loads((d / "bstar.json").read_text()) for d in (args.server010, args.merged))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(COLUMNS)
        print(f"{'pool':<16} {'precision':<9} {'server010':<24} {'merged':<24} {'overlap':<7} merged/server010")
        for key in sorted(base.keys() | merged.keys()):
            pool, precision = key.split("|")
            a, b = bracket(base, key), bracket(merged, key)
            overlap = None if a[0] is None or b[0] is None else max(a[0], b[0]) <= min(a[1], b[1])
            ma, mb = midpoint(a), midpoint(b)
            ratio = None if ma is None or mb is None else mb / ma
            writer.writerow((pool, precision, *a, *b, overlap, ratio))
            overlap_text = "n/a" if overlap is None else "yes" if overlap else "no"
            ratio_text = "n/a" if ratio is None else f"{ratio:.8g}"
            print(f"{pool:<16} {precision:<9} {format_bracket(a):<24} {format_bracket(b):<24} "
                  f"{overlap_text:<7} {ratio_text}")


if __name__ == "__main__":
    main()

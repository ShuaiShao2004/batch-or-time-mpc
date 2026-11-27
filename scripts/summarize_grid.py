"""Summarize benchmark_grid.py reports into a CSV, a winner table and one phase-diagram figure."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

SOLVERS = ("mpx_serial", "mpx_scan")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reports", type=Path, help="directory of grid JSON reports")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    reports = [json.loads(path.read_text()) for path in sorted(args.reports.glob("*.json"))]
    args.output.mkdir(parents=True, exist_ok=True)

    rows = []
    for report in reports:
        for point in report["points"]:
            for name in SOLVERS:
                result = point["solvers"].get(name, {"status": "missing"})
                check = report["checks"].get(name, {})
                rows.append({
                    "robot": report["robot"], "n": report["n"], "m": report["m"], "N": report["N"],
                    "dtype": report["dtype"], "B": point["B"], "solver": name, "status": result["status"],
                    "median_ms": result.get("median_ms"), "iqr_ms": result.get("iqr_ms"),
                    "p95_ms": result.get("p95_ms"), "timings": len(result.get("solve_ms", [])),
                    "compile_ms": result.get("compile_ms"), "temp_bytes": result.get("temp_bytes"),
                    "input_bytes": result.get("input_bytes"),
                    "checks_passed": check.get("passed"), "checks_total": check.get("total"),
                    "max_relative_state_error": check.get("max_relative_state_error"),
                    "max_relative_control_error": check.get("max_relative_control_error"),
                })
    with (args.output / "grid.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    table = {}
    for row in rows:
        key = (row["robot"], row["n"], row["dtype"], row["N"], row["B"])
        table.setdefault(key, {})[row["solver"]] = row
    robots = sorted({(r["n"], r["robot"]) for r in rows})
    dtypes = ("float64", "float32")
    horizons = sorted({r["N"] for r in rows})
    batches = sorted({r["B"] for r in rows})

    def ratio(cell):
        serial, scan = cell.get("mpx_serial", {}), cell.get("mpx_scan", {})
        if serial.get("median_ms") and scan.get("median_ms"):
            return serial["median_ms"] / scan["median_ms"]
        return None

    figure, axes = plt.subplots(len(robots), 2, figsize=(9.5, 2.6 * len(robots)), squeeze=False,
                                layout="constrained")
    image = None
    lines = ["# serial time / scan time per (N, B): above 1 means scan is faster.",
             "# o = only serial has a timing (scan out of memory), - = no timing", ""]
    for i, (n, robot) in enumerate(robots):
        for j, dtype in enumerate(dtypes):
            grid = np.full((len(horizons), len(batches)), np.nan)
            text = [[""] * len(batches) for _ in horizons]
            for a, N in enumerate(horizons):
                for b, B in enumerate(batches):
                    cell = table.get((robot, n, dtype, N, B), {})
                    value = ratio(cell)
                    if value is not None:
                        grid[a, b] = np.log2(value)
                        text[a][b] = f"{value:.2g}"
                    elif cell.get("mpx_serial", {}).get("median_ms"):
                        text[a][b] = "o"
                    else:
                        text[a][b] = "-"
            axis = axes[i, j]
            image = axis.imshow(grid, origin="lower", cmap="RdBu", vmin=-4, vmax=4, aspect="auto")
            for a in range(len(horizons)):
                for b in range(len(batches)):
                    axis.text(b, a, text[a][b], ha="center", va="center", fontsize=6)
            axis.set_xticks(range(len(batches)), [str(B) for B in batches], fontsize=7)
            axis.set_yticks(range(len(horizons)), [str(N) for N in horizons], fontsize=7)
            axis.set_title(f"{robot} (n={n}) · {dtype}", fontsize=8)
            if i == len(robots) - 1:
                axis.set_xlabel("batch size B", fontsize=8)
            if j == 0:
                axis.set_ylabel("horizon N", fontsize=8)
            lines.append(f"## {robot} n={n} {dtype}")
            lines.append("N\\B " + " ".join(f"{B:>6}" for B in batches))
            for a, N in enumerate(horizons):
                lines.append(f"{N:>4} " + " ".join(f"{text[a][b]:>6}" for b in range(len(batches))))
            lines.append("")
    figure.colorbar(image, ax=axes, shrink=0.5, label="log2(serial time / scan time); blue: scan faster")
    figure.suptitle("mpx serial Riccati vs parallel scan on RTX 4090: time ratio per (N, B)", fontsize=10)
    figure.savefig(args.output / "phase-diagram.png", dpi=160)
    (args.output / "winners.txt").write_text("\n".join(lines) + "\n")
    print(f"{len(rows)} rows from {len(reports)} reports -> {args.output}")


if __name__ == "__main__":
    main()

"""Summarize a Go2 pilot's raw JSON and render its FP64 comparison.

Every configuration is timed. The CSV keeps all timings with a `verified` column; the figure
draws only configurations whose solutions passed the reference check for every input.
"""

import argparse
import csv
import json
from itertools import cycle
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reports", type=Path, nargs="+")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    reports = [json.loads(path.read_text()) for path in args.reports]
    if {report["kind"] for report in reports} != {"pilot"}:
        parser.error("expected pilot benchmark reports")
    signatures = {(r["device"], r["N"], r["n"], r["m"]) for r in reports}
    if len(signatures) != 1:
        parser.error("reports must share GPU type and LQ dimensions")
    args.output.mkdir(parents=True, exist_ok=True)

    columns = (
        "dtype", "panel", "batch", "solver", "verified", "passed", "total",
        "max_scaled_state_error", "max_scaled_control_error", "max_first_control_error",
        "max_relative_state_error", "max_relative_control_error", "timings",
        "median_ms", "iqr_ms", "p95_ms",
    )
    with (args.output / "summary.csv").open("x", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(columns)
        for report in reports:
            for point in report["points"]:
                for name, result in sorted(point["solvers"].items()):
                    checks = result["checks"]
                    finite = [check for check in checks if "scaled_state_error" in check]
                    worst = lambda key: max(check[key] for check in finite) if finite else None
                    writer.writerow((
                        report["dtype"], point["panel"], point["B"], name, result["verified"],
                        sum(check["passed"] for check in checks), len(checks),
                        worst("scaled_state_error"), worst("scaled_control_error"),
                        worst("first_control_error"),
                        worst("relative_state_error"), worst("relative_control_error"),
                        len(result["solve_ms"]), result["median_ms"],
                        result["iqr_ms"], result["p95_ms"],
                    ))

    fp64 = next((report for report in reports if report["dtype"] == "float64"), None)
    if fp64 is None:
        return
    panels = sorted({point["panel"] for point in fp64["points"]})
    colors = {"mpx_serial": "#176673", "mpx_scan": "#986221"}
    labels = {"mpx_serial": "Serial Riccati", "mpx_scan": "Parallel scan"}
    figure, axis = plt.subplots(figsize=(8, 4.8), layout="constrained")
    for panel, style in zip(panels, cycle(("-", "--", "-.", ":"))):
        points = sorted((p for p in fp64["points"] if p["panel"] == panel), key=lambda p: p["B"])
        for name, color in colors.items():
            sizes, medians, quartiles = [], [], []
            for point in points:
                result = point["solvers"][name]
                if not result["verified"]:
                    continue
                sizes.append(point["B"])
                medians.append(result["median_ms"])
                quartiles.append(np.percentile(result["solve_ms"], [25, 75]))
            if sizes:
                lower, upper = np.asarray(quartiles).T
                axis.plot(sizes, medians, style, marker="o", color=color,
                          label=f"{labels[name]} · seed {panel}")
                axis.fill_between(sizes, lower, upper, color=color, alpha=0.10)
    axis.set_xscale("log", base=2)
    axis.set_yscale("log")
    sizes = sorted({point["B"] for point in fp64["points"]})
    axis.set_xticks(sizes, labels=[str(size) for size in sizes])
    axis.set_xlabel("Batch size")
    axis.set_ylabel("Solve latency (ms)")
    title = f"Go2 LQ pilot on {fp64['device'].replace('NVIDIA GeForce ', '')}"
    axis.set_title(f"{title}\nFP64 · {fp64['N']} planning steps · bands show the middle 50%")
    axis.grid(axis="y", alpha=0.25)
    axis.legend(frameon=False)
    figure.savefig(args.output / "fp64-batch-latency.png", dpi=170)
    plt.close(figure)


if __name__ == "__main__":
    main()

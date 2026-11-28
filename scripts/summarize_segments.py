"""Summarize the segment-length sweep of run_segment_grid.sh.

Outputs, in the output directory:
  segments.csv   every timing and accuracy check (one row per workload, precision, B and solver)
  best.txt       per (robot, precision, N, B): the fastest verified segment length of every
                 inter-segment method, the mpx times, and the speedup of the best segmented
                 configuration over the faster mpx solver
  accuracy.txt   accuracy checks that did not pass, per solver and workload
  segments.png   speedup over the faster mpx solver per (N, B), annotated with the best L, and
                 time against segment length for a few representative configurations
  drift.txt      with --replace: mpx serial times of the two runs, as a check that timings of
                 separate runs are comparable

With --replace DIR, the L = N entries (timings and checks) are taken from the reports in DIR,
for example a re-timing of L = N alone; all other entries come from the main reports.
"""

import argparse
import csv
import json
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

METHODS = ("serial", "scan", "schur", "schur_cr")
LABELS = {"serial": "serial value functions", "scan": "scan of value functions",
          "schur": "Schur, block LU", "schur_cr": "Schur, cyclic reduction"}
PATTERN = re.compile(r"seg_(.+)_L(\d+)$")


def parse(name):
    match = PATTERN.match(name)
    return (match.group(1), int(match.group(2))) if match else (name, None)


def replace_full_horizon(reports, directory: Path, drift_path: Path) -> None:
    """Substitute the L = N solver of every report by the one in the matching report of `directory`."""
    others = {}
    for path in directory.glob("*.json"):
        other = json.loads(path.read_text())
        others[(other["robot"], other["N"], other["dtype"])] = other
    ratios, lines = [], []
    for report in reports:
        other = others.get((report["robot"], report["N"], report["dtype"]))
        name = f"seg_serial_L{report['N']}"
        if other is None:
            raise SystemExit(f"no replacement report for {report['robot']} N={report['N']} {report['dtype']}")
        report["checks"][name] = other["checks"][name]
        points = {point["B"]: point for point in other["points"]}
        for point in report["points"]:
            replacement = points[point["B"]]["solvers"]
            point["solvers"][name] = replacement[name]
            old, new = point["solvers"].get("mpx_serial", {}), replacement.get("mpx_serial", {})
            if old.get("status") != new.get("status"):
                # Near the memory limit a configuration can fit in one run and not in the other; the
                # mpx serial entry of the replacement run is used so that both come from one run.
                point["solvers"]["mpx_serial"] = new
                lines.append(f"{report['robot']:>9} N={report['N']:<4} {report['dtype']} B={point['B']:<5} "
                             f"mpx_serial status {old.get('status')} -> {new.get('status')}; replaced")
            elif old.get("median_ms") and new.get("median_ms"):
                ratios.append(new["median_ms"] / old["median_ms"])
                lines.append(f"{report['robot']:>9} N={report['N']:<4} {report['dtype']} B={point['B']:<5} "
                             f"mpx_serial {old['median_ms']:9.3f} -> {new['median_ms']:9.3f} ms "
                             f"({ratios[-1]:.3f})")
    ratios = np.array(ratios)
    head = (f"# mpx serial time in the replacement run / in the main run, {len(ratios)} cells: "
            f"median {np.median(ratios):.3f}, 5th percentile {np.percentile(ratios, 5):.3f}, "
            f"95th percentile {np.percentile(ratios, 95):.3f}")
    drift_path.write_text(head + "\n" + "\n".join(lines) + "\n")
    print(head)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reports", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--replace", type=Path, help="reports whose L = N entries replace the main ones")
    args = parser.parse_args()
    reports = [json.loads(path.read_text()) for path in sorted(args.reports.glob("*.json"))]
    args.output.mkdir(parents=True, exist_ok=True)
    if args.replace:
        replace_full_horizon(reports, args.replace, args.output / "drift.txt")

    rows = []
    for report in reports:
        for point in report["points"]:
            for name, result in point["solvers"].items():
                method, L = parse(name)
                check = report["checks"].get(name, {})
                rows.append({
                    "robot": report["robot"], "n": report["n"], "m": report["m"], "N": report["N"],
                    "dtype": report["dtype"], "B": point["B"], "solver": name, "method": method, "L": L,
                    "status": result["status"], "median_ms": result.get("median_ms"),
                    "iqr_ms": result.get("iqr_ms"), "timings": len(result.get("solve_ms", [])),
                    "compile_ms": result.get("compile_ms"), "temp_bytes": result.get("temp_bytes"),
                    "checks_passed": check.get("passed"), "checks_total": check.get("total"),
                    "verified": check.get("passed") == check.get("total"),
                    "max_relative_state_error": check.get("max_relative_state_error"),
                    "max_relative_control_error": check.get("max_relative_control_error"),
                })
    with (args.output / "segments.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    # Accuracy failures (once per workload, precision and solver).
    failures, seen = [], set()
    for row in rows:
        key = (row["robot"], row["N"], row["dtype"], row["solver"])
        if key in seen or row["verified"]:
            continue
        seen.add(key)
        failures.append(f"{row['robot']:>9} N={row['N']:<4} {row['dtype']} {row['solver']:<20} "
                        f"{row['checks_passed']}/{row['checks_total']} passed, max relative error "
                        f"state {row['max_relative_state_error']:.2g}, control {row['max_relative_control_error']:.2g}")
    (args.output / "accuracy.txt").write_text(
        "# solvers that exceed the 1% relative error on some reference problems\n" + "\n".join(failures) + "\n")

    # Best verified configuration per cell.
    cells = {}
    for row in rows:
        if row["median_ms"] is None:
            continue
        key = (row["robot"], row["n"], row["dtype"], row["N"], row["B"])
        cells.setdefault(key, []).append(row)

    def best(entries, method=None):
        pool = [r for r in entries if r["verified"] and (
            (method is None and r["L"] is not None)
            or (method is not None and r["L"] is not None and (r["method"] == method or r["L"] == r["N"])))]
        return min(pool, key=lambda r: r["median_ms"]) if pool else None

    lines = ["# times in ms; segmented entries are the fastest verified L of each inter-segment method",
             "# (L = N is the plain Riccati recursion and counts for every method);",
             "# speedup = faster mpx solver / best segmented configuration", ""]
    header = (f"{'robot':>9} {'dtype':>7} {'N':>4} {'B':>5} {'mpx_ser':>8} {'mpx_scan':>8} "
              + " ".join(f"{m:>14}" for m in METHODS) + f" {'speedup':>8}")
    lines.append(header)
    summary = {}
    for key in sorted(cells, key=lambda k: (k[1], k[2], k[3], k[4])):
        entries = cells[key]
        mpx = {r["solver"]: r for r in entries if r["solver"].startswith("mpx")}
        mpx_times = [r["median_ms"] for r in mpx.values() if r["verified"]]
        per_method = {m: best(entries, m) for m in METHODS}
        overall = best(entries)
        speedup = min(mpx_times) / overall["median_ms"] if overall and mpx_times else None
        summary[key] = (speedup, overall)
        fmt = lambda r: f"{r['median_ms']:8.3g}" if r and r["median_ms"] is not None else f"{'-':>8}"
        method_text = " ".join(
            f"{per_method[m]['median_ms']:8.3g} L{per_method[m]['L']:<4}" if per_method[m] else f"{'-':>14}"
            for m in METHODS)
        lines.append(f"{key[0]:>9} {key[2]:>7} {key[3]:>4} {key[4]:>5} {fmt(mpx.get('mpx_serial'))} "
                     f"{fmt(mpx.get('mpx_scan'))} {method_text} "
                     + (f"{speedup:8.2f}" if speedup else f"{'-':>8}"))
    (args.output / "best.txt").write_text("\n".join(lines) + "\n")

    # Figure: speedup maps plus time-versus-L curves.
    robots = sorted({(k[1], k[0]) for k in cells})
    dtypes = ("float64", "float32")
    horizons = sorted({k[3] for k in cells})
    batches = sorted({k[4] for k in cells})
    curves = [(robot, dtype, N, B) for robot, dtype, N, B in (
        ("go2", "float32", 512, 1), ("go2", "float32", 512, 16), ("go2", "float32", 128, 256),
        ("h1", "float64", 256, 1), ("srbd", "float32", 512, 4), ("go2_inv", "float64", 512, 64))
        if any(k[0] == robot and k[2] == dtype and k[3] == N and k[4] == B for k in cells)]
    figure = plt.figure(figsize=(11, 2.6 * len(robots) + 3.2), layout="constrained")
    grid = figure.add_gridspec(len(robots) + 1, 6)
    image = None
    for i, (n, robot) in enumerate(robots):
        for j, dtype in enumerate(dtypes):
            axis = figure.add_subplot(grid[i, 3 * j:3 * j + 3])
            values = np.full((len(horizons), len(batches)), np.nan)
            for a, N in enumerate(horizons):
                for b, B in enumerate(batches):
                    speedup, overall = summary.get((robot, n, dtype, N, B), (None, None))
                    if speedup:
                        values[a, b] = np.log2(speedup)
                        axis.text(b, a, f"{speedup:.2g}\nL{overall['L']}", ha="center", va="center",
                                  fontsize=5)
            image = axis.imshow(values, origin="lower", cmap="RdBu", vmin=-3, vmax=3, aspect="auto")
            axis.set_xticks(range(len(batches)), [str(B) for B in batches], fontsize=6)
            axis.set_yticks(range(len(horizons)), [str(N) for N in horizons], fontsize=6)
            axis.set_title(f"{robot} (n={n}) · {dtype}", fontsize=8)
            if j == 0:
                axis.set_ylabel("horizon N", fontsize=7)
            if i == len(robots) - 1:
                axis.set_xlabel("batch size B", fontsize=7)
    figure.colorbar(image, ax=figure.axes, shrink=0.4, location="right",
                    label="log2(faster mpx time / best segmented time); blue: segmented faster")
    for c, (robot, dtype, N, B) in enumerate(curves):
        axis = figure.add_subplot(grid[len(robots), c])
        entries = [r for k, v in cells.items() if k[0] == robot and k[2] == dtype and k[3] == N and k[4] == B
                   for r in v]
        for method in METHODS:
            points = sorted((r["L"], r["median_ms"]) for r in entries
                            if r["L"] is not None and (r["method"] == method or r["L"] == N))
            if points:
                axis.plot(*zip(*points), marker="o", markersize=2.5, linewidth=1, label=LABELS[method])
        for r in entries:
            if r["solver"] in ("mpx_serial", "mpx_scan"):
                axis.axhline(r["median_ms"], linestyle="--" if r["solver"] == "mpx_scan" else ":",
                             color="gray", linewidth=0.8, label=r["solver"])
        axis.set_xscale("log", base=2)
        axis.set_yscale("log")
        axis.set_title(f"{robot} {dtype}\nN={N}, B={B}", fontsize=7)
        axis.set_xlabel("segment length L", fontsize=7)
        axis.tick_params(labelsize=6)
        if c == 0:
            axis.set_ylabel("time (ms)", fontsize=7)
            axis.legend(fontsize=5)
    figure.suptitle("Segmented Riccati on RTX 4090: speedup of the best segment length over mpx, "
                    "and time against segment length", fontsize=9)
    figure.savefig(args.output / "segments.png", dpi=160)
    print(f"{len(rows)} rows from {len(reports)} reports -> {args.output}")


if __name__ == "__main__":
    main()

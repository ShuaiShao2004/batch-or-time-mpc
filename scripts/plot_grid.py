"""Figures from analyze_grid.py outputs (cells.csv, bstar.json): latency curves per slice, the
Go2 phase diagram (N x B, colored by the primary log-ratio), and B* across state sizes.

Example:
    .venv/bin/python scripts/plot_grid.py runs/grid-4090/analysis --title "RTX 4090 (48 GB)"
"""

import argparse
import csv
import json
import math
import re
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

COLORS = {"serial_unroll4": "#176673", "mpx_serial": "#5aa3a8", "mpx_serial@nocmdbuf": "#9cc9cb",
          "mpx_scan": "#986221", "scan_solve": "#d19a4a", "rlqr_serial": "#4b5d9c", "rlqr_scan": "#9c4b8a",
          "socu_dual": "#7a7a7a"}
STATE = {"quad": 12, "srbd": 13, "go2": 61, "h1": 75}
IMPORTED = {"a_go2": "go2", "a_go2inv": "go2", "a_h1": "h1", "a_srbd": "srbd"}
STATE.update({family: STATE[robot] for family, robot in IMPORTED.items()})


def family_and_N(pool):
    if pool.startswith("syn-"):
        n, N = re.fullmatch(r"syn-n(\d+)-N(\d+)", pool).groups()
        return f"syn-n{n}", int(N)
    family, N = re.fullmatch(r"(.*?)-[nN](\d+)", pool).groups()
    return family, int(N)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("analysis", type=Path)
    parser.add_argument("--title", default="")
    args = parser.parse_args()
    rows = list(csv.DictReader((args.analysis / "cells.csv").open()))
    bstar = json.loads((args.analysis / "bstar.json").read_text())
    figures = args.analysis / "figures"
    figures.mkdir(exist_ok=True)

    # 1. latency vs B per slice
    by_slice = defaultdict(lambda: defaultdict(list))
    for r in rows:
        by_slice[(r["pool"], r["dtype"])][r["solver"]].append(
            (int(r["B"]), float(r["median_ms"]), float(r["ci_low"]), float(r["ci_high"]), r["valid"]))
    for (pool, dtype), solvers in sorted(by_slice.items()):
        figure, axis = plt.subplots(figsize=(6.4, 4.2), layout="constrained")
        for solver, points in sorted(solvers.items()):
            points.sort()
            B, med, lo, hi, valid = zip(*points)
            style = "-" if all(v in ("True", "") for v in valid) else "--"
            axis.plot(B, med, style, marker="o", ms=3, color=COLORS.get(solver, "k"), label=solver)
            axis.fill_between(B, lo, hi, color=COLORS.get(solver, "k"), alpha=0.15)
        star = bstar.get(f"{pool}|{dtype}", {}).get("speed_primary", {}).get("B_star")
        if star and all(map(math.isfinite, star)) and star[0] > 0:
            axis.axvspan(star[0] * 0.98, star[1] * 1.02, color="#b0b0b0", alpha=0.4, label="B* (primary)")
        axis.set_xscale("log", base=2)
        axis.set_yscale("log")
        axis.set_xlabel("Batch size B")
        axis.set_ylabel("Latency per batched solve (ms)")
        axis.set_title(f"{pool} · {dtype} {args.title}".strip(), fontsize=10)
        axis.grid(alpha=0.25)
        axis.legend(fontsize=7, frameon=False)
        figure.savefig(figures / f"latency-{pool}-{dtype}.png", dpi=160)
        plt.close(figure)

    # 2. Go2 phase diagram per precision
    for dtype in ("float32", "float64"):
        grid = {}
        for key, entry in bstar.items():
            pool, d = key.split("|")
            family, N = family_and_N(pool)
            if family == "go2" and d == dtype:
                for B, cell in entry.get("cells", {}).items():
                    grid[(N, int(B))] = (cell["mean_log_ratio"], cell["call"])
        if not grid:
            continue
        Ns = sorted({N for N, _ in grid})
        Bs = sorted({B for _, B in grid})
        values = np.full((len(Ns), len(Bs)), np.nan)
        for (N, B), (v, _) in grid.items():
            values[Ns.index(N), Bs.index(B)] = v
        figure, axis = plt.subplots(figsize=(7.5, 3.4), layout="constrained")
        limit = np.nanmax(np.abs(values))
        image = axis.imshow(values, cmap="BrBG_r", vmin=-limit, vmax=limit, aspect="auto", origin="lower")
        for (N, B), (v, call) in grid.items():
            mark = {"equivalent": "=", "inconclusive": "?"}.get(call, "")
            axis.text(Bs.index(B), Ns.index(N), f"{math.exp(v):.2g}{mark}", ha="center", va="center", fontsize=6)
        axis.set_xticks(range(len(Bs)), [str(B) for B in Bs], fontsize=7)
        axis.set_yticks(range(len(Ns)), [str(N) for N in Ns])
        axis.set_xlabel("Batch size B")
        axis.set_ylabel("Horizon N")
        axis.set_title(f"Go2 · {dtype} · t(mpx_scan) / t(serial_unroll4) {args.title}".strip(), fontsize=10)
        figure.colorbar(image, label="log ratio (>0: serial faster)")
        figure.savefig(figures / f"phase-go2-{dtype}.png", dpi=170)
        plt.close(figure)

    # 3. B* across state size, per N and precision
    panels = defaultdict(lambda: defaultdict(list))
    for key, entry in bstar.items():
        pool, dtype = key.split("|")
        star = entry.get("speed_primary", {}).get("B_star")
        if not star or any(v is None or math.isnan(v) for v in star):
            continue
        family, N = family_and_N(pool)
        synthetic = family.startswith("syn-n")
        n = int(family.removeprefix("syn-n")) if synthetic else STATE[family]
        imported = family if family in IMPORTED else ""
        panels[synthetic, dtype][N, imported].append((n, *star))

    figure, axes = plt.subplots(2, 2, figsize=(9, 7), layout="constrained", sharey=True)
    for row, (synthetic, group) in enumerate(((False, "Robot"), (True, "Synthetic"))):
        for axis, dtype in zip(axes[row], ("float32", "float64")):
            for (N, imported), points in sorted(panels[synthetic, dtype].items()):
                n, low, high = zip(*sorted(points))
                mid = [math.sqrt(max(l, 0.5) * h) if math.isfinite(h) else max(l, 0.5) * 2
                       for l, h in zip(low, high)]
                axis.errorbar(n, mid, yerr=[np.array(mid) - np.maximum(low, 0.5),
                                           np.where(np.isfinite(high), np.array(high) - mid, 0)],
                              marker="o", ms=4, capsize=2, linestyle="none" if imported else "-",
                              markerfacecolor="none" if imported else None,
                              label=f"{imported} N={N}" if imported else f"N={N}")
            axis.set_xscale("log", base=2)
            axis.set_yscale("log", base=2)
            axis.set_xlabel("State size n")
            axis.set_title(f"{group} · {dtype}", fontsize=10)
            axis.grid(alpha=0.25)
            if panels[synthetic, dtype]:
                axis.legend(fontsize=7, frameon=False)
        axes[row, 0].set_ylabel("B* (primary, speed)")
    figure.savefig(figures / "bstar-vs-n.png", dpi=170)
    plt.close(figure)
    print(f"figures in {figures}")


if __name__ == "__main__":
    main()

"""Scale-pilot analysis: variance decomposition, process agreement, paired-ratio precision,
data dependence and per-process cost.

Variance is decomposed on log latency with nested method-of-moments estimates:
repeat (within a round), round (within a process), process (between processes). The noise
floor reported for the SESOI check is the 95% CI half-width of the paired log-ratio between two
variants with the planned number of processes, from a cluster bootstrap over processes.

Example:
    .venv/bin/python scripts/analyze_pilot.py runs/scale-pilot --out runs/scale-pilot/analysis.json
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from batch_or_time_mpc.stats import load_blocks, paired_log_ratio


def decompose(processes):
    """processes: list of [rounds][repeats] arrays of ms. Returns variance components on log."""
    logs = [[np.log(np.asarray(r)) for r in rounds] for rounds in processes]
    within = np.mean([np.var(r, ddof=1) for rounds in logs for r in rounds])
    repeats = np.mean([len(r) for rounds in logs for r in rounds])
    round_means = [[r.mean() for r in rounds] for rounds in logs]
    between_round = np.mean([np.var(m, ddof=1) for m in round_means if len(m) > 1]) - within / repeats
    n_rounds = np.mean([len(m) for m in round_means])
    process_means = [np.mean(m) for m in round_means]
    between_process = np.var(process_means, ddof=1) - (between_round + within / repeats) / n_rounds
    parts = {"repeat": float(within), "round": float(max(between_round, 0.0)),
             "process": float(max(between_process, 0.0))}
    total = sum(parts.values())
    return {k: {"variance": v, "share": v / total if total else None} for k, v in parts.items()}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    reports = load_blocks(args.directory, valid_only=False)
    valid = [r for r in reports if r.get("valid")]
    cells = defaultdict(lambda: defaultdict(list))
    paired = defaultdict(list)
    costs = defaultdict(list)
    for report in valid:
        tag = Path(report["_path"]).name.split(".")[0]
        costs[(tag, report["dtype"], tuple(p["B"] for p in report["points"]))].append(
            report["calibration"]["end"]["time"] - report["calibration"]["start"]["time"])
        for point in report["points"]:
            key = (tag, report["dtype"], point["B"])
            repeats = {}
            for spec, entry in point["variants"].items():
                if entry.get("rounds_ms"):
                    cells[key][spec].append(entry["rounds_ms"])
                    repeats[spec] = np.concatenate([np.asarray(r) for r in entry["rounds_ms"]])
            paired[key].append(repeats)

    out = {"processes": len(reports), "valid": len(valid),
           "invalid_reasons": [r["invalid_reasons"] for r in reports if not r.get("valid")], "cells": {}}
    for key, variants in sorted(cells.items()):
        tag, dtype, B = key
        cell = {}
        for spec, processes in variants.items():
            medians = np.array([np.median(np.concatenate([np.asarray(r) for r in p])) for p in processes])
            cell[spec] = {
                "processes": len(processes),
                "median_ms": float(np.median(medians)),
                "process_range_pct": float(100 * (medians.max() - medians.min()) / np.median(medians)),
                "variance": decompose(processes),
            }
        base = "mpx_serial"
        ratios = {}
        for spec in variants:
            if spec != base:
                result = paired_log_ratio(paired[key], spec, base)
                if result:
                    point, low, high, count = result
                    ratios[f"{spec}/{base}"] = {"ratio": float(np.exp(point)), "ci": [float(np.exp(low)), float(np.exp(high))],
                                                "half_width_log": float((high - low) / 2), "processes": count}
        out["cells"][f"{tag}|{dtype}|B={B}"] = {"variants": cell, "paired": ratios}
    out["seconds_per_process"] = {f"{t}|{d}|{list(b)}": {"median": float(np.median(v)), "count": len(v)}
                                  for (t, d, b), v in costs.items()}
    args.out.write_text(json.dumps(out, indent=1) + "\n")
    for name, cell in out["cells"].items():
        line = [name]
        for spec, info in cell["variants"].items():
            shares = info["variance"]
            line.append(f"{spec}={info['median_ms']:.3f}ms range={info['process_range_pct']:.1f}% "
                        f"[rep {shares['repeat']['share']:.2f} rnd {shares['round']['share']:.2f} proc {shares['process']['share']:.2f}]")
        print("\n  ".join(line))
        for pair, info in cell["paired"].items():
            print(f"    {pair}: {info['ratio']:.3f} [{info['ci'][0]:.3f}, {info['ci'][1]:.3f}] half-width(log) {info['half_width_log']:.4f}")
    print(json.dumps(out["seconds_per_process"], indent=1))
    print("invalid:", out["invalid_reasons"])


if __name__ == "__main__":
    main()

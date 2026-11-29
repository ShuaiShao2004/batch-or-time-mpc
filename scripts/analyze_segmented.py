"""Analysis of the exploratory segmented-solver grids (configs/grid-segmented-*.toml).

Same inference unit and cell statistics as analyze_grid.py (process = replicate; per process the
median over repeats of the paired log-ratio; mean over processes with a t-interval; the
registered four-way call with SESOI 10%). Not pre-registered; selection of the best segment
length is done on the same data and is reported as such.

Per (pool, precision, B):
- latency of every solver (mean over processes of the per-process median);
- validity per (pool, precision, solver): invalid when the lower 95% bound of the failure rate
  (scaled error > 1%, scenario-cluster bootstrap) exceeds 1%. Scenarios come from file metadata,
  so imported member A pools cluster by trajectory;
- best_seg: the valid seg_scan_L<length> with the lowest latency; best_base: the valid solver of
  {mpx_serial, mpx_scan, serial_unroll4} with the lowest latency;
- log t(best_seg) / t(best_base) per process, its interval and call (< 0: segmented faster);
- the L = N endpoint (seg_scan_L512) against mpx_serial and serial_unroll4 (same algorithm).

Example:
    .venv/bin/python scripts/analyze_segmented.py runs/segmented-4090 --out runs/segmented-4090/analysis
"""

import argparse
import csv
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze_grid import DRAWS, UNAVAILABLE, family_and_N, load  # noqa: E402

from batch_or_time_mpc.lq import load as load_problem  # noqa: E402
from batch_or_time_mpc.stats import classify_cell, t_interval  # noqa: E402

BASES = ("mpx_serial", "mpx_scan", "serial_unroll4")
SEG = re.compile(r"seg_scan_L(\d+)$")
ENDPOINT = "seg_scan_L512"


def scenario_map(pool: Path) -> dict:
    cache = pool / "scenarios.json"
    if cache.exists():
        return json.loads(cache.read_text())
    mapping = {p.name: str(load_problem(p)[1].get("scenario", p.stem))
               for p in sorted(pool.glob("*.npz")) if not p.name.startswith("reference-")}
    try:
        cache.write_text(json.dumps(mapping) + "\n")
    except OSError:
        pass
    return mapping


def validity(errors, pools: dict, rng) -> dict:
    out = {}
    for (pool, dtype, spec), by_file in errors.items():
        files = sorted(by_file)
        scenarios = scenario_map(pools[pool])
        fail = np.array([max(by_file[f]) > 0.01 for f in files])
        labels = np.array([scenarios.get(f, f) for f in files])
        groups = [fail[labels == s] for s in sorted(set(labels))]
        draws = [np.concatenate([groups[i] for i in rng.integers(len(groups), size=len(groups))]).mean()
                 for _ in range(DRAWS)]
        low, high = np.quantile(draws, [0.025, 0.975])
        out[(pool, dtype, spec)] = {"valid": bool(low <= 0.01), "rate": float(fail.mean()),
                                    "ci95": [float(low), float(high)], "problems": len(files),
                                    "scenarios": len(groups)}
    return out


def per_process(blocks, B):
    """{rep: {spec: samples}} for one B."""
    for reps in blocks.values():
        found = {rep: per_B[B] for rep, per_B in reps.items() if B in per_B}
        if found:
            return found
    return {}


def ratio_stats(processes, a, b):
    values = [float(np.median(np.log(p[a] / p[b]))) for p in processes.values()
              if a in p and b in p and len(p[a]) == len(p[b])]
    if len(values) < 2:
        return None
    mean, low, high = t_interval(values, 0.95)
    return {"mean_log_ratio": mean, "ratio": float(np.exp(mean)), "ci95_ratio": [float(np.exp(low)), float(np.exp(high))],
            "call": classify_cell(values), "processes": len(values)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("directory", type=Path, nargs="+")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    slices, status, errors = load(args.directory)
    pools = {}
    for directory in args.directory:
        for path in directory.glob("*.a*.json"):
            report = json.loads(path.read_text())
            if report.get("workload"):
                pools.setdefault(Path(report["workload"]["pool"]).name, Path(report["workload"]["pool"]))
    valid = validity(errors, pools, np.random.default_rng(1))
    (args.out / "validity.json").write_text(json.dumps({"|".join(k): v for k, v in sorted(valid.items())}, indent=1) + "\n")

    def usable(pool, dtype, B, spec):
        states = status.get((pool, dtype, B, spec), [])
        return bool(states) and not all(s in UNAVAILABLE for s in states) and \
            valid.get((pool, dtype, spec), {}).get("valid", True)

    latency_rows, summary = [], []
    for (pool, dtype), blocks in sorted(slices.items()):
        family, N = family_and_N(pool)
        Bs = sorted({B for reps in blocks.values() for per_B in reps.values() for B in per_B})
        for B in Bs:
            processes = per_process(blocks, B)
            specs = sorted({s for p in processes.values() for s in p})
            mean_ms = {}
            for spec in specs:
                medians = [float(np.median(p[spec])) for p in processes.values() if spec in p]
                mean, low, high = t_interval(medians, 0.95) if len(medians) > 1 else (medians[0], np.nan, np.nan)
                mean_ms[spec] = mean
                latency_rows.append({"pool": pool, "family": family, "N": N, "dtype": dtype, "B": B, "solver": spec,
                                     "mean_ms": mean, "ci_low": low, "ci_high": high, "processes": len(medians),
                                     "valid": valid.get((pool, dtype, spec), {}).get("valid", ""),
                                     "fail_rate": valid.get((pool, dtype, spec), {}).get("rate", "")})
            segs = [s for s in specs if SEG.match(s) and usable(pool, dtype, B, s)]
            bases = [s for s in BASES if s in specs and usable(pool, dtype, B, s)]
            row = {"pool": pool, "family": family, "N": N, "dtype": dtype, "B": B}
            if segs:
                best_seg = min(segs, key=mean_ms.get)
                row.update(best_seg=best_seg, best_L=min(int(SEG.match(best_seg)[1]), N), best_seg_ms=mean_ms[best_seg])
            if bases:
                best_base = min(bases, key=mean_ms.get)
                row.update(best_base=best_base, best_base_ms=mean_ms[best_base])
            if segs and bases:
                row["seg_vs_base"] = ratio_stats(processes, best_seg, best_base)
            elif segs:
                row["seg_vs_base"] = {"call": "only_segmented_valid"}
            elif bases:
                row["seg_vs_base"] = {"call": "only_baseline_valid"}
            for other in ("mpx_serial", "serial_unroll4"):
                if ENDPOINT in specs and other in specs:
                    row[f"endpoint_vs_{other}"] = ratio_stats(processes, ENDPOINT, other)
            summary.append(row)

    with (args.out / "latency.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(latency_rows[0]))
        writer.writeheader()
        writer.writerows(latency_rows)
    (args.out / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    calls = defaultdict(lambda: defaultdict(int))
    for row in summary:
        calls[(row["family"], row["dtype"])][(row.get("seg_vs_base") or {}).get("call", "none")] += 1
    for key, counts in sorted(calls.items()):
        print(key, dict(counts))
    print(f"{len(summary)} cells -> {args.out}")


if __name__ == "__main__":
    main()

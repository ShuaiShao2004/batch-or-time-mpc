"""FP32 accuracy and failure-region analysis (plan P4) from grid reports plus diagnostics.

Per (pool, precision, solver) every problem's scaled errors are collected from all grid points
(they should not depend on B; the spread across B is reported). A problem fails when its scaled
state or control error exceeds the limit. Failure rates get a cluster bootstrap over scenarios.
A cell is a "failure region" only if the 95% CI lower bound exceeds 1% and it has >= 20 scenarios.
Errors are related to the FP64 conditioning diagnostics (Spearman), and a one-feature threshold
rule fitted on development scenarios is scored on held-out scenarios.

Example:
    .venv/bin/python scripts/analyze_accuracy.py runs/grid-4090 --diagnostics runs/accuracy/diagnostics.jsonl \\
        --splits configs/splits.json --out runs/grid-4090/accuracy
"""

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

from batch_or_time_mpc.stats import load_blocks
from batch_or_time_mpc.workloads import pool_files

FEATURES = ("kkt_condition", "max_cond_G", "max_cond_combine", "max_cond_level1")


def scenario_of(name: str) -> str:
    return re.sub(r"-t\d+$", "", Path(name).stem)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--diagnostics", type=Path, required=True)
    parser.add_argument("--splits", type=Path, required=True)
    parser.add_argument("--limits", default="0.001,0.01,0.1")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    limits = [float(x) for x in args.limits.split(",")]
    split = json.loads(args.splits.read_text())
    heldout = set(split["heldout"])
    diagnostics = {}
    for line in args.diagnostics.read_text().splitlines():
        row = json.loads(line)
        diagnostics[row["problem"]] = row

    errors = defaultdict(lambda: defaultdict(list))   # (pool, dtype, solver) -> file -> [max(x,u)]
    files_cache = {}
    for report in load_blocks(args.directory):
        pool_path = Path(report["workload"]["pool"])
        pool = pool_path.name
        if pool not in files_cache:
            files_cache[pool] = [p.name for p in pool_files(pool_path)]
        names = files_cache[pool]
        for point in report["points"]:
            for spec, entry in point["variants"].items():
                checks = entry.get("checks")
                if not checks:
                    continue
                for index, row in zip(point["problem_indices"], checks["per_problem"]):
                    x, u = row[0], row[1]
                    value = np.inf if x is None or u is None else max(x, u)
                    errors[(pool, report["dtype"], spec)][names[index]].append(value)

    rng = np.random.default_rng(0)
    summary = {}
    for (pool, dtype, spec), by_file in sorted(errors.items()):
        files = sorted(by_file)
        worst = np.array([max(by_file[f]) for f in files])
        spread = max((max(v) / max(min(v), 1e-300) for v in by_file.values() if np.isfinite(max(v))), default=1.0)
        scenarios = np.array([scenario_of(f) for f in files])
        unique = sorted(set(scenarios))
        entry = {"problems": len(files), "scenarios": len(unique), "max_error": float(np.max(worst)),
                 "median_error": float(np.median(worst)), "max_over_min_across_B": float(spread)}
        for limit in limits:
            fail = worst > limit
            groups = [fail[scenarios == s] for s in unique]
            draws = []
            for _ in range(2000):
                pick = rng.integers(len(groups), size=len(groups))
                chosen = np.concatenate([groups[i] for i in pick])
                draws.append(chosen.mean())
            low, high = np.quantile(draws, [0.025, 0.975])
            entry[f"fail@{limit:g}"] = {"rate": float(fail.mean()), "ci95": [float(low), float(high)],
                                        "failure_region": bool(low > 0.01 and len(unique) >= 20)}
        keys = [f"{pool}/{f}" for f in files]
        if all(k in diagnostics for k in keys) and np.isfinite(worst).any():
            finite = np.isfinite(worst)
            correlations = {}
            for feature in FEATURES:
                values = np.array([diagnostics[k][feature] for k in keys])
                rho = spearmanr(np.log10(values[finite]), np.log10(np.maximum(worst[finite], 1e-300))).statistic
                correlations[feature] = float(rho)
            entry["spearman_log_error"] = correlations
            # one-feature threshold rule for failure at the 1% limit: fit on dev, score on held-out
            fail = worst > 0.01
            if fail.any() and not fail.all():
                dev = np.array([s not in heldout for s in scenarios])
                best = None
                for feature in FEATURES:
                    values = np.log10([diagnostics[k][feature] for k in keys])
                    for threshold in np.unique(values[dev]):
                        accuracy = np.mean((values[dev] >= threshold) == fail[dev])
                        if best is None or accuracy > best[0]:
                            best = (accuracy, feature, float(threshold))
                accuracy, feature, threshold = best
                values = np.log10([diagnostics[k][feature] for k in keys])
                entry["threshold_rule"] = {"feature": feature, "log10_threshold": threshold,
                                           "dev_accuracy": float(accuracy),
                                           "heldout_accuracy": float(np.mean((values[~dev] >= threshold) == fail[~dev]))
                                           if (~dev).any() else None}
        summary[f"{pool}|{dtype}|{spec}"] = entry
    (args.out / "accuracy.json").write_text(json.dumps(summary, indent=1) + "\n")
    for key, entry in summary.items():
        f1 = entry["fail@0.01"]
        print(f"{key}: max {entry['max_error']:.1e}, fail@1% {f1['rate']:.3f} {f1['ci95']}, "
              f"region={f1['failure_region']}, B-spread {entry['max_over_min_across_B']:.2g}")


if __name__ == "__main__":
    main()

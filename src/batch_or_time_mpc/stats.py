"""Statistics for block timing reports: process-level summaries, hierarchical bootstrap, paired
log-ratios, TOST classification and the crossover batch B*.

The inference unit is the process. A cell's latency is the median over processes of each
process's median. Confidence intervals resample processes, then repeats inside each process.
Paired comparisons use, inside every process, the log-ratio of the two variants measured in the
same repeat (their order is randomized per repeat); a process contributes the median of its
log-ratios and the cluster bootstrap resamples processes.
"""

import json
from collections import defaultdict
from pathlib import Path

import numpy as np


def load_blocks(directory: Path, valid_only: bool = True) -> list[dict]:
    reports = []
    for path in sorted(directory.glob("*.a*.json")):
        try:
            report = json.loads(path.read_text())
        except json.JSONDecodeError:
            continue
        if report.get("kind") != "block" or (valid_only and not report.get("valid")):
            continue
        report["_path"] = str(path)
        reports.append(report)
    return reports


def cell_samples(reports) -> dict:
    """{(pool, dtype, B): {variant: [per-process sample arrays]}} plus paired repeats."""
    cells = defaultdict(lambda: defaultdict(list))
    paired = defaultdict(list)
    for report in reports:
        pool = Path(report["workload"]["pool"]).name
        for point in report["points"]:
            key = (pool, report["dtype"], point["B"])
            repeats = {}
            for spec, entry in point["variants"].items():
                if entry.get("rounds_ms"):
                    values = np.concatenate([np.asarray(r) for r in entry["rounds_ms"]])
                    cells[key][spec].append(values)
                    repeats[spec] = values
                    cells[key][spec + "#status"].append(entry.get("status"))
            paired[key].append(repeats)
    return cells, paired


def hierarchical_ci(groups, statistic=np.median, draws=2000, seed=0, level=0.95):
    """Median of per-process medians with a two-level bootstrap CI."""
    rng = np.random.default_rng(seed)
    groups = [np.asarray(g) for g in groups if len(g)]
    point = float(np.median([statistic(g) for g in groups]))
    estimates = np.empty(draws)
    for d in range(draws):
        chosen = rng.integers(len(groups), size=len(groups))
        medians = [statistic(groups[i][rng.integers(len(groups[i]), size=len(groups[i]))]) for i in chosen]
        estimates[d] = np.median(medians)
    alpha = (1 - level) / 2
    return point, float(np.quantile(estimates, alpha)), float(np.quantile(estimates, 1 - alpha))


def paired_log_ratio(processes, a: str, b: str, draws=2000, seed=0, level=0.95):
    """Median over processes of per-process median log(t_a / t_b), with cluster bootstrap CI.
    Returns (point, low, high, n_processes) on the log scale, or None if unpaired."""
    per_process = []
    for repeats in processes:
        if a in repeats and b in repeats and len(repeats[a]) == len(repeats[b]):
            per_process.append(float(np.median(np.log(repeats[a] / repeats[b]))))
    if not per_process:
        return None
    values = np.asarray(per_process)
    rng = np.random.default_rng(seed)
    boots = np.median(values[rng.integers(len(values), size=(draws, len(values)))], axis=1)
    alpha = (1 - level) / 2
    return float(np.median(values)), float(np.quantile(boots, alpha)), float(np.quantile(boots, 1 - alpha)), len(values)


def classify(low: float, high: float, sesoi: float = 0.10, tost_low=None, tost_high=None) -> str:
    """Four-way call on a log-ratio CI: 'a_faster', 'b_faster', 'equivalent' (TOST with the 90% CI
    inside +-log(1+sesoi)), or 'inconclusive'."""
    bound = np.log1p(sesoi)
    tl = low if tost_low is None else tost_low
    th = high if tost_high is None else tost_high
    if -bound < tl and th < bound:
        return "equivalent"
    if high < 0:
        return "a_faster"
    if low > 0:
        return "b_faster"
    return "inconclusive"


def crossover(batches, log_ratios, direction: str = "any") -> list[float]:
    """Sign changes of log(t_scan/t_serial) over log2 B, linearly interpolated. `direction`
    "up" keeps only changes from scan-faster (< 0) to serial-faster (> 0) as B grows."""
    x = np.log2(np.asarray(batches, dtype=float))
    y = np.asarray(log_ratios, dtype=float)
    order = np.argsort(x)
    x, y = x[order], y[order]
    points = []
    for i in range(len(x)):
        if y[i] == 0 and (i == 0 or y[i - 1] != 0):
            if direction == "any" or (i + 1 < len(y) and y[i + 1] > 0) or (i > 0 and y[i - 1] < 0):
                points.append(float(2 ** x[i]))
        if i + 1 < len(x) and y[i] * y[i + 1] < 0 and (direction == "any" or y[i] < 0):
            t = y[i] / (y[i] - y[i + 1])
            points.append(float(2 ** (x[i] + t * (x[i + 1] - x[i]))))
    return points


def t_interval(values, level: float = 0.95):
    """Mean with a Student-t interval (df = n - 1)."""
    from scipy.stats import t as student_t
    values = np.asarray(values, dtype=float)
    n = len(values)
    mean = float(values.mean())
    if n < 2:
        return mean, -np.inf, np.inf
    half = float(student_t.ppf(0.5 + level / 2, n - 1) * values.std(ddof=1) / np.sqrt(n))
    return mean, mean - half, mean + half


def t_pvalue(values) -> float:
    from scipy.stats import ttest_1samp
    values = np.asarray(values, dtype=float)
    if len(values) < 2 or np.allclose(values, values[0]):
        return 0.0 if len(values) and values[0] != 0 else 1.0
    return float(ttest_1samp(values, 0.0).pvalue)


def benjamini_hochberg(pvalues, q: float = 0.05) -> np.ndarray:
    p = np.asarray(pvalues, dtype=float)
    order = np.argsort(p)
    ranked = p[order] * len(p) / (np.arange(len(p)) + 1)
    adjusted = np.minimum.accumulate(ranked[::-1])[::-1]
    out = np.empty_like(adjusted)
    out[order] = np.minimum(adjusted, 1.0)
    return out


def holm(pvalues) -> np.ndarray:
    p = np.asarray(pvalues, dtype=float)
    order = np.argsort(p)
    k = len(p)
    adjusted = np.maximum.accumulate([min(1.0, (k - i) * p[j]) for i, j in enumerate(order)])
    out = np.empty(k)
    out[order] = adjusted
    return out


def classify_cell(per_process_log_ratios, sesoi: float = 0.10) -> str:
    """Registered four-way call on a scan/serial cell from per-process mean log-ratios:
    'equivalent' if the 90% t-interval lies inside +-log(1+SESOI) (takes precedence),
    'scan_faster' / 'serial_faster' if the 95% t-interval excludes 0, else 'inconclusive'."""
    _, l90, h90 = t_interval(per_process_log_ratios, 0.90)
    _, l95, h95 = t_interval(per_process_log_ratios, 0.95)
    bound = np.log1p(sesoi)
    if -bound < l90 and h90 < bound:
        return "equivalent"
    if h95 < 0:
        return "scan_faster"
    if l95 > 0:
        return "serial_faster"
    return "inconclusive"


def crossover_bootstrap(paired_by_B: dict, scan: str, serial: str, draws=2000, seed=0, level=0.95):
    """B* point estimate and bootstrap CI. Each draw resamples processes independently per B and
    takes the first sign change of the median log-ratio curve. Draws without a sign change count
    as truncated."""
    rng = np.random.default_rng(seed)
    Bs = sorted(paired_by_B)
    curves = {}
    for B in Bs:
        values = [float(np.median(np.log(r[scan] / r[serial]))) for r in paired_by_B[B]
                  if scan in r and serial in r and len(r[scan]) == len(r[serial])]
        if values:
            curves[B] = np.asarray(values)
    Bs = [B for B in Bs if B in curves]
    if len(Bs) < 2:
        return None
    point = crossover(Bs, [np.median(curves[B]) for B in Bs])
    stars, truncated = [], 0
    for _ in range(draws):
        ys = [np.median(curves[B][rng.integers(len(curves[B]), size=len(curves[B]))]) for B in Bs]
        found = crossover(Bs, ys)
        if found:
            stars.append(found[0])
        else:
            truncated += 1
    alpha = (1 - level) / 2
    ci = (float(np.quantile(stars, alpha)), float(np.quantile(stars, 1 - alpha))) if stars else (None, None)
    return {"B_star": point, "ci": ci, "truncated_fraction": truncated / draws, "batches": Bs,
            "median_log_ratio": {int(B): float(np.median(curves[B])) for B in Bs}}

"""Registered analysis of a timing grid (preregistration §5): per-cell latency, scan-vs-serial
calls, B* (speed and valid-only versions) with a joint block bootstrap, and H1.

Definitions (all fixed before data collection):
- Process = one replicate of one (pool, precision, B block). It is the inference unit.
- Primary comparison: mpx_scan vs serial_unroll4 (mpx_serial where unroll4 is absent).
  Secondary: default serial (mpx_serial); sensitivity: best-of serial variants and best-of scan
  variants, with the selection redone inside every bootstrap draw.
- Cell comparison: per process, the median over repeats of log(t_scan / t_serial) from the same
  repeat; the cell value is the mean over processes with a Student-t interval.
- Availability: a method is unavailable at a cell if it was skipped by the memory screen or
  failed to compile or run (OOM) in every process; then the other method wins the cell.
- Validity (valid-only version): a solver is invalid for (pool, precision) when the lower 95%
  bound of its failure rate (scaled error > 1%, scenario-cluster bootstrap over the whole pool)
  exceeds 1%; an invalid method loses every cell. Both invalid or both unavailable: gap.
- B*: first change, with increasing B, from scan faster (< 0) to serial faster (> 0); linear in
  log2 B between two measured cells, an interval [B_i, B_i+1] when a neighbour is forced or a
  gap separates them, [0, B_min] if serial is faster everywhere, [B_max, inf) if scan is.
- Bootstrap: 2000 draws; in each, replicates are resampled once per block and applied to every B
  of the block; blocks are resampled independently. Seeds are fixed per slice.
- H1: per family and precision, R = max/min of B* over slices with N >= 64, computed on interval
  bounds (R_low, R_high). p_support = P*(R_high >= 2), p_refute = P*(R_low <= 2). Holm over the
  four hypotheses of a (GPU, precision) (untested ones enter with p = 1). Families: supported if
  all support; refuted if any family refutes at alpha / (number of families); else inconclusive.

Example:
    .venv/bin/python scripts/analyze_grid.py runs/grid-4090 --out runs/grid-4090/analysis
"""

import argparse
import csv
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

from batch_or_time_mpc.stats import (
    benjamini_hochberg, classify_cell, hierarchical_ci, holm, t_interval, t_pvalue,
)
from batch_or_time_mpc.workloads import pool_files

DRAWS = 2000
SERIAL_VARIANTS = ("serial_unroll4", "mpx_serial", "mpx_serial@nocmdbuf")
SCAN_VARIANTS = ("mpx_scan", "scan_solve")
UNAVAILABLE = {"skipped_by_model", "oom", "compile_fail", "run_fail"}
MIN_PROCESSES = 4
JOB = re.compile(r"(?P<tag>.+)\.(?P<dtype>float32|float64)\.b(?P<block>\d+)\.r(?P<rep>\d+)\.a\d+\.json$")


def family_and_N(pool: str):
    if pool.startswith("syn-"):
        n, N = re.fullmatch(r"syn-n(\d+)-N(\d+)", pool).groups()
        return f"syn-n{n}", int(N)
    family, N = re.fullmatch(r"(.*?)-[nN](\d+)", pool).groups()
    return family, int(N)


def load(directories, max_load: float | None = None, exclude_power_cap: bool = False):
    """Nested data: slices[(pool, dtype)][block][rep][B][spec] = samples; plus statuses and errors.
    Several run directories (main grid plus refinement rounds) are merged; block ids differ."""
    slices = defaultdict(lambda: defaultdict(dict))
    status = defaultdict(list)
    errors = defaultdict(lambda: defaultdict(list))
    names = {}
    paths = sorted(p for directory in directories for p in directory.glob("*.a*.json"))
    for path in paths:
        match = JOB.match(path.name)
        if not match:
            continue
        report = json.loads(path.read_text())
        if report.get("kind") != "block" or not report.get("valid") or report.get("data_mode", "pool") != "pool":
            continue
        if max_load is not None and max(max(p.get("round_loadavg_1min", [0]) or [0]) for p in report["points"]) > max_load:
            continue
        if exclude_power_cap and (report.get("gpu_events") or {}).get("power_cap_samples", 0) > 0:
            continue
        pool_path = Path(report["workload"]["pool"])
        pool = pool_path.name
        if pool not in names:
            names[pool] = [p.name for p in pool_files(pool_path)]
        block, rep = int(match["block"]), int(match["rep"])
        per_B = {}
        for point in report["points"]:
            B = point["B"]
            per_B[B] = {}
            for spec, entry in point["variants"].items():
                status[(pool, report["dtype"], B, spec)].append(entry.get("status"))
                if entry.get("rounds_ms"):
                    per_B[B][spec] = np.concatenate([np.asarray(r) for r in entry["rounds_ms"]])
                checks = entry.get("checks")
                if checks:
                    for index, row in zip(point["problem_indices"], checks["per_problem"]):
                        value = np.inf if row[0] is None or row[1] is None else max(row[0], row[1])
                        errors[(pool, report["dtype"], spec)][names[pool][index]].append(value)
        slices[(pool, report["dtype"])][block][rep] = per_B
    return slices, status, errors


def validity(errors, rng) -> dict:
    """{(pool, dtype, spec): {'valid': bool, 'rate': float, 'ci95': [lo, hi]}}"""
    out = {}
    for key, by_file in errors.items():
        files = sorted(by_file)
        fail = np.array([max(by_file[f]) > 0.01 for f in files])
        scenarios = np.array([re.sub(r"-t\d+$", "", Path(f).stem) for f in files])
        groups = [fail[scenarios == s] for s in sorted(set(scenarios))]
        draws = [np.concatenate([groups[i] for i in rng.integers(len(groups), size=len(groups))]).mean()
                 for _ in range(DRAWS)]
        low, high = np.quantile(draws, [0.025, 0.975])
        out[key] = {"valid": bool(low <= 0.01), "rate": float(fail.mean()), "ci95": [float(low), float(high)],
                    "problems": len(files), "scenarios": len(groups)}
    return out


def first_up_crossing(Bs, y):
    """y: per-B values (finite, +inf, -inf, nan). Returns (low, high) interval for B*."""
    finite_or_forced = [(B, v) for B, v in zip(Bs, y) if not np.isnan(v)]
    if not finite_or_forced:
        return (np.nan, np.nan)
    if all(v > 0 for _, v in finite_or_forced):
        return (0.0, float(finite_or_forced[0][0]))
    for i in range(len(Bs) - 1):
        a, b = y[i], y[i + 1]
        if np.isnan(a):
            continue
        if a < 0:
            j = i + 1
            while j < len(Bs) and np.isnan(y[j]):
                j += 1
            if j == len(Bs):
                break
            b = y[j]
            if b > 0:
                if j == i + 1 and np.isfinite(a) and np.isfinite(b):
                    t = a / (a - b)
                    value = 2 ** (np.log2(Bs[i]) + t * (np.log2(Bs[j]) - np.log2(Bs[i])))
                    return (float(value), float(value))
                return (float(Bs[i]), float(Bs[j]))
            if b == 0:
                return (float(Bs[j]), float(Bs[j]))
    last = [B for B, v in finite_or_forced][-1]
    if all(v < 0 for _, v in finite_or_forced):
        return (float(last), np.inf)
    return (np.nan, np.nan)  # sign pattern without an upward crossing (serial faster at small B only)


def bracket_indices(Bs, point):
    lo = max((i for i, B in enumerate(Bs) if B <= point[0]), default=None)
    hi = min((i for i, B in enumerate(Bs) if B >= point[1]), default=None)
    return lo, hi


def bracket_step_ok(Bs, point) -> bool:
    """True if the measured cells around a finite B* are at most a factor 2 apart."""
    if not (np.isfinite(point[0]) and np.isfinite(point[1])) or point[0] <= 0:
        return False
    lo, hi = bracket_indices(Bs, point)
    return lo is not None and hi is not None and Bs[hi] / Bs[lo] <= 2.0


def equivalence_band(Bs, point, calls):
    """Maximal run of TOST-equivalent cells that touches the B* bracket, or None."""
    if not (np.isfinite(point[0]) and np.isfinite(point[1])) or point[0] <= 0:
        return None
    lo, hi = bracket_indices(Bs, point)
    if lo is None or hi is None:
        return None
    equivalent = [calls.get(B) == "equivalent" for B in Bs]
    seeds = [i for i in range(lo, hi + 1) if equivalent[i]]
    if not seeds:
        return None
    a, b = min(seeds), max(seeds)
    while a > 0 and equivalent[a - 1]:
        a -= 1
    while b + 1 < len(Bs) and equivalent[b + 1]:
        b += 1
    return [Bs[a], Bs[b]]


class SliceComparison:
    """Scan-vs-serial log-ratio curve of one slice, with joint block bootstrap."""

    def __init__(self, blocks, status, valid, pool, dtype, scan_choices, serial_choices, use_validity):
        self.blocks, self.pool, self.dtype = blocks, pool, dtype
        self.scan_choices, self.serial_choices = scan_choices, serial_choices
        self.Bs = sorted({B for reps in blocks.values() for per_B in reps.values() for B in per_B})
        self.block_of = {B: b for b, reps in blocks.items() for per_B in reps.values() for B in per_B}
        self.status, self.valid, self.use_validity = status, valid, use_validity
        self._latency, self._ratio = {}, {}

    def latency(self, B, rep, spec):
        key = (B, rep, spec)
        if key not in self._latency:
            samples = self.blocks[self.block_of[B]][rep].get(B, {}).get(spec)
            self._latency[key] = None if samples is None else float(np.median(samples))
        return self._latency[key]

    def ratio(self, B, rep, scan, serial):
        key = (B, rep, scan, serial)
        if key not in self._ratio:
            per_B = self.blocks[self.block_of[B]][rep].get(B, {})
            self._ratio[key] = (float(np.median(np.log(per_B[scan] / per_B[serial])))
                                if scan in per_B and serial in per_B else None)
        return self._ratio[key]

    def _usable(self, spec, B):
        states = self.status.get((self.pool, self.dtype, B, spec), [])
        if not states or all(s in UNAVAILABLE for s in states):
            return False
        if self.use_validity and not self.valid.get((self.pool, self.dtype, spec), {}).get("valid", True):
            return False
        return True

    def curve(self, picks=None):
        """picks: {block: list of rep ids} (bootstrap) or None. Returns (y per B, per-B process values)."""
        y, values = [], {}
        for B in self.Bs:
            block = self.blocks[self.block_of[B]]
            reps = picks[self.block_of[B]] if picks else sorted(block)
            scans = [s for s in self.scan_choices if self._usable(s, B)]
            serials = [s for s in self.serial_choices if self._usable(s, B)]
            if scans and serials:
                def mean_latency(spec):
                    vals = [v for v in (self.latency(B, r, spec) for r in reps) if v is not None]
                    return np.mean(vals) if vals else np.inf
                scan = min(scans, key=mean_latency) if len(scans) > 1 else scans[0]
                serial = min(serials, key=mean_latency) if len(serials) > 1 else serials[0]
                per = [v for v in (self.ratio(B, r, scan, serial) for r in reps) if v is not None]
                values[B] = per
                distinct = len(set(reps)) if picks else len(reps)
                enough = len(per) >= MIN_PROCESSES if not picks else len(per) >= 1 and distinct >= 1
                y.append(float(np.mean(per)) if per and enough else np.nan)
            elif scans:
                y.append(-np.inf)
            elif serials:
                y.append(np.inf)
            else:
                y.append(np.nan)
        return np.array(y), values

    def bstar(self, seed):
        y, values = self.curve()
        point = first_up_crossing(self.Bs, y)
        rng = np.random.default_rng(seed)
        lows, highs = [], []
        for _ in range(DRAWS):
            picks = {b: list(rng.choice(sorted(reps), size=len(reps), replace=True)) for b, reps in self.blocks.items()}
            low, high = first_up_crossing(self.Bs, self.curve(picks)[0])
            lows.append(low)
            highs.append(high)
        lows, highs = np.array(lows), np.array(highs)
        ok = ~np.isnan(lows)
        ci = [float(np.quantile(lows[ok], 0.025)), float(np.quantile(highs[ok], 0.975))] if ok.any() else [None, None]
        calls = {B: classify_cell(v) for B, v in values.items() if len(v) >= MIN_PROCESSES}
        band, step_ok = equivalence_band(self.Bs, point, calls), bracket_step_ok(self.Bs, point)
        return {"B_star": list(point), "ci95": ci, "draws_low": lows, "draws_high": highs,
                "equivalence_band": band,
                "grid_step_ok": step_ok,
                "unmeasurable": [int(B) for B, v in values.items() if len(v) < MIN_PROCESSES],
                "curve": {int(B): v for B, v in zip(self.Bs, y.tolist())}, "per_B_values": values}


def h1_family(stars, alpha_factor):
    """stars: list of bstar dicts for N >= 64 slices of one family/precision."""
    lows = np.stack([s["draws_low"] for s in stars])
    highs = np.stack([s["draws_high"] for s in stars])
    with np.errstate(divide="ignore", invalid="ignore"):
        r_low = np.nanmax(lows, axis=0) / np.nanmin(highs, axis=0)
        r_high = np.nanmax(highs, axis=0) / np.nanmin(lows, axis=0)
    p_support = float(np.mean(~(r_high < 2)))
    p_refute = float(np.mean(~(r_low > 2)))
    return {"p_support": p_support, "p_refute": p_refute,
            "R_low_median": float(np.nanmedian(r_low)), "R_high_median": float(np.nanmedian(r_high))}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("directory", type=Path, nargs="+", help="grid run directories (main and refinement)")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--max-load", type=float, default=None, help="sensitivity: drop processes above this load")
    parser.add_argument("--exclude-power-cap", action="store_true", help="sensitivity: drop power-capped processes")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    slices, status, errors = load(args.directory, args.max_load, args.exclude_power_cap)
    valid = validity(errors, np.random.default_rng(1))
    (args.out / "validity.json").write_text(json.dumps({"|".join(k): v for k, v in valid.items()}, indent=1) + "\n")

    # per-cell latency table
    rows = []
    for (pool, dtype), blocks in sorted(slices.items()):
        family, N = family_and_N(pool)
        by_cell = defaultdict(lambda: defaultdict(list))
        for reps in blocks.values():
            for per_B in reps.values():
                for B, specs in per_B.items():
                    for spec, samples in specs.items():
                        by_cell[B][spec].append(samples)
        for B in sorted(by_cell):
            for spec, groups in sorted(by_cell[B].items()):
                median, low, high = hierarchical_ci(groups, draws=DRAWS, seed=B)
                rows.append({"family": family, "pool": pool, "N": N, "dtype": dtype, "B": B, "solver": spec,
                             "processes": len(groups), "median_ms": median, "ci_low": low, "ci_high": high,
                             "valid": valid.get((pool, dtype, spec), {}).get("valid")})
    if rows:
        with (args.out / "cells.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)

    analyses = {
        "primary": (("mpx_scan",), ("serial_unroll4",)),
        "default_serial": (("mpx_scan",), ("mpx_serial",)),
        "best_serial": (("mpx_scan",), SERIAL_VARIANTS),
        "best_scan": (SCAN_VARIANTS, ("serial_unroll4",)),
    }
    results, comparisons, pvalues = {}, [], []
    for index, ((pool, dtype), blocks) in enumerate(sorted(slices.items())):
        present = {spec for reps in blocks.values() for per_B in reps.values() for specs in per_B.values() for spec in specs}
        entry = {}
        for name, (scans, serials) in analyses.items():
            if name == "primary" and "serial_unroll4" not in present:
                serials = ("mpx_serial",)
            scans = tuple(s for s in scans if s in present)
            serials = tuple(s for s in serials if s in present)
            if not scans or not serials:
                continue
            for version, use_validity in (("speed", False), ("valid", True)):
                comparison = SliceComparison(blocks, status, valid, pool, dtype, scans, serials, use_validity)
                star = comparison.bstar(seed=1000 * index + len(entry))
                if name == "primary" and version == "speed":
                    cells = {}
                    for B, per in star["per_B_values"].items():
                        if len(per) >= 2:
                            mean, low, high = t_interval(per)
                            cells[B] = {"mean_log_ratio": mean, "ci95": [low, high], "processes": len(per),
                                        "call": classify_cell(per), "p": t_pvalue(per)}
                            comparisons.append((pool, dtype, B))
                            pvalues.append(cells[B]["p"])
                    entry["cells"] = cells
                entry[f"{version}_{name}"] = {k: v for k, v in star.items()
                                               if k not in ("draws_low", "draws_high", "per_B_values")}
                entry.setdefault("_draws", {})[f"{version}_{name}"] = star
        results[(pool, dtype)] = entry

    # BH over all primary cell comparisons, per precision (exploratory map)
    for dtype in ("float32", "float64"):
        idx = [i for i, c in enumerate(comparisons) if c[1] == dtype]
        if idx:
            q = benjamini_hochberg([pvalues[i] for i in idx])
            for i, qi in zip(idx, q):
                pool, d, B = comparisons[i]
                results[(pool, d)]["cells"][B]["q_bh"] = float(qi)

    # H1 on the primary speed B*
    h1 = {}
    for dtype in ("float32", "float64"):
        families = defaultdict(list)
        for (pool, d), entry in results.items():
            family, N = family_and_N(pool)
            if d == dtype and N >= 64 and "speed_primary" in entry.get("_draws", {}):
                star = entry["_draws"]["speed_primary"]
                if star["grid_step_ok"] or not all(np.isfinite(star["B_star"])):
                    families[family].append(star)  # censored B* needs no bracket
                else:
                    entry.setdefault("h1_note", "grid too coarse around B*; refine before H1")
        family_results = {f: h1_family(stars, 1) for f, stars in families.items() if len(stars) >= 2}
        if not family_results:
            continue
        # Holm over the four hypotheses of this (GPU, precision); H2-H4 untested -> p = 1
        verdicts = {}
        for family, res in family_results.items():
            p_support_adj = holm([res["p_support"], 1.0, 1.0, 1.0])[0]
            p_refute_adj = holm([res["p_refute"], 1.0, 1.0, 1.0])[0]
            res.update(p_support_holm=float(p_support_adj), p_refute_holm=float(p_refute_adj))
            verdicts[family] = res
        count = len(verdicts)
        if all(v["p_support_holm"] < 0.05 for v in verdicts.values()):
            overall = "supported"
        elif any(v["p_refute_holm"] < 0.05 / count for v in verdicts.values()):
            overall = "refuted"
        else:
            overall = "inconclusive"
        h1[dtype] = {"families": verdicts, "overall": overall}

    serializable = {f"{pool}|{dtype}": {k: v for k, v in entry.items() if k != "_draws"}
                    for (pool, dtype), entry in results.items()}
    (args.out / "bstar.json").write_text(json.dumps(serializable, indent=1, default=float) + "\n")
    (args.out / "h1.json").write_text(json.dumps(h1, indent=1, default=float) + "\n")
    for key, entry in serializable.items():
        primary = entry.get("speed_primary", {})
        print(f"{key}: B* {primary.get('B_star')} CI {primary.get('ci95')}  valid {entry.get('valid_primary', {}).get('B_star')}")
    print("H1:", json.dumps({d: v["overall"] for d, v in h1.items()}))


if __name__ == "__main__":
    main()

"""H2 and H3 on a segmented grid, as fixed in preregistration deviation 9, plus Holm over H1-H4.

H2: per slice, Spearman rho between log2 L* and log2 B, with the joint block bootstrap of
analyze_grid.py (L* re-selected in every draw; rho = 0 when L* is constant over B).
H3: L* chosen on processes 0-2 only and evaluated on processes 3-5; mixed method needs 1 < L* < N;
pure serial = fastest valid of {seg_scan_L512, mpx_serial, serial_unroll4} on processes 0-2, pure
scan = fastest valid of {seg_scan_L1, mpx_scan}; one-sided t bounds at 1 - 0.05/2 each.
Holm over H1 (from analyze_grid's h1.json), H2, H3 and H4 (untested, p = 1), per precision.

Example:
    .venv/bin/python scripts/analyze_h2h3.py runs/segmented-4090 --h1 runs/grid-4090/analysis/h1.json \\
        --out runs/segmented-4090/hypotheses.json
"""

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
from scipy import stats as sps

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze_grid import DRAWS, UNAVAILABLE, family_and_N, load  # noqa: E402
from analyze_segmented import validity  # noqa: E402

from batch_or_time_mpc.stats import holm  # noqa: E402

SEG = re.compile(r"seg_scan_L(\d+)$")
SESOI = 0.10
THRESHOLD = 1.5
SELECT, EVALUATE = (0, 1, 2), (3, 4, 5)


def spearman(x, y) -> float:
    if len(set(x)) < 2 or len(set(y)) < 2:
        return 0.0
    return float(sps.spearmanr(x, y)[0])


class Slice:
    def __init__(self, pool, dtype, blocks, status, valid):
        self.pool, self.dtype, self.blocks = pool, dtype, blocks
        self.N = family_and_N(pool)[1]
        self.Bs = sorted({B for reps in blocks.values() for per_B in reps.values() for B in per_B})
        self.block_of = {B: b for b, reps in blocks.items() for per_B in reps.values() for B in per_B}
        self.status, self.valid = status, valid
        self._median = {}

    def usable(self, spec, B):
        states = self.status.get((self.pool, self.dtype, B, spec), [])
        return bool(states) and not all(s in UNAVAILABLE for s in states) and \
            self.valid.get((self.pool, self.dtype, spec), {}).get("valid", True)

    def specs(self, B):
        return sorted({s for per_B in self.blocks[self.block_of[B]].values() for s in per_B.get(B, {})})

    def median(self, B, rep, spec):
        key = (B, rep, spec)
        if key not in self._median:
            samples = self.blocks[self.block_of[B]].get(rep, {}).get(B, {}).get(spec)
            self._median[key] = None if samples is None else float(np.median(samples))
        return self._median[key]

    def mean_latency(self, B, reps, spec):
        values = [v for v in (self.median(B, r, spec) for r in reps) if v is not None]
        return np.mean(values) if values else np.inf

    def segs(self, B):
        return [s for s in self.specs(B) if SEG.match(s) and self.usable(s, B)]

    def length(self, spec):
        return min(int(SEG.match(spec)[1]), self.N)

    def best(self, B, reps, candidates):
        candidates = [s for s in candidates if s in self.specs(B) and self.usable(s, B)]
        if not candidates:
            return None
        best = min(candidates, key=lambda s: self.mean_latency(B, reps, s))
        return best if np.isfinite(self.mean_latency(B, reps, best)) else None

    def lstar_curve(self, picks=None):
        Bs, Ls = [], []
        for B in self.Bs:
            reps = picks[self.block_of[B]] if picks else sorted(self.blocks[self.block_of[B]])
            best = self.best(B, reps, self.segs(B))
            if best is not None:
                Bs.append(B)
                Ls.append(self.length(best))
        return Bs, Ls

    def ratio(self, B, rep, a, b):
        per_B = self.blocks[self.block_of[B]].get(rep, {}).get(B, {})
        if a not in per_B or b not in per_B or len(per_B[a]) != len(per_B[b]):
            return None
        return float(np.median(np.log(per_B[a] / per_B[b])))


def h2(slice_: Slice, seed: int) -> dict:
    Bs, Ls = slice_.lstar_curve()
    rho = spearman(np.log2(Bs), np.log2(Ls)) if len(Bs) >= 3 else None
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(DRAWS):
        picks = {b: list(rng.choice(sorted(reps), size=len(reps), replace=True)) for b, reps in slice_.blocks.items()}
        b, l = slice_.lstar_curve(picks)
        draws.append(spearman(np.log2(b), np.log2(l)) if len(b) >= 3 else np.nan)
    draws = np.array(draws)
    ok = draws[~np.isnan(draws)]
    near = {}
    for B in slice_.Bs:
        reps = sorted(slice_.blocks[slice_.block_of[B]])
        lat = {s: slice_.mean_latency(B, reps, s) for s in slice_.segs(B)}
        if lat:
            top = min(lat.values())
            near[int(B)] = sorted({slice_.length(s) for s, v in lat.items() if v <= top * (1 + SESOI)})
    return {"B": [int(b) for b in Bs], "L_star": Ls, "rho": rho,
            "ci95": [float(np.quantile(ok, 0.025)), float(np.quantile(ok, 0.975))] if len(ok) else [None, None],
            "p_support": float(np.mean(ok <= 0)) if len(ok) else 1.0,
            "p_refute": float(np.mean(ok >= 0)) if len(ok) else 1.0,
            "near_optimal_L": near}


def one_sided(values, threshold):
    """t statistics for H0: mean log speedup <= log threshold; returns (lower, upper, p_low, p_high)."""
    values = np.asarray(values, float)
    n = len(values)
    if n < 2:
        return None
    mean, se = values.mean(), values.std(ddof=1) / np.sqrt(n)
    q = sps.t.ppf(1 - 0.05 / 2, n - 1)
    target = np.log(threshold)
    t = (mean - target) / se if se > 0 else np.inf * np.sign(mean - target)
    return {"speedup": float(np.exp(mean)), "lower": float(np.exp(mean - q * se)), "upper": float(np.exp(mean + q * se)),
            "p_above": float(sps.t.sf(t, n - 1)), "p_below": float(sps.t.cdf(t, n - 1)), "processes": n}


def h3_cell(slice_: Slice, B) -> dict:
    select = [r for r in SELECT if r in slice_.blocks[slice_.block_of[B]]]
    evaluate = [r for r in EVALUATE if r in slice_.blocks[slice_.block_of[B]]]
    mixed = slice_.best(B, select, slice_.segs(B))
    serial = slice_.best(B, select, ["seg_scan_L512", "mpx_serial", "serial_unroll4"])
    scan = slice_.best(B, select, ["seg_scan_L1", "mpx_scan"])
    cell = {"B": int(B), "mixed": mixed, "pure_serial": serial, "pure_scan": scan}
    if mixed is None or serial is None or scan is None:
        cell["status"] = "missing"
        return cell
    L = slice_.length(mixed)
    cell["L_star"] = L
    cell["intermediate"] = 1 < L < slice_.N
    for name, other in (("vs_serial", serial), ("vs_scan", scan)):
        if other == mixed:
            values = [0.0] * len(evaluate)
        else:
            values = [-v for v in (slice_.ratio(B, r, mixed, other) for r in evaluate) if v is not None]
        cell[name] = one_sided(values, THRESHOLD)
    if cell["vs_serial"] is None or cell["vs_scan"] is None:
        cell["status"] = "unmeasurable"
        return cell
    both = cell["intermediate"] and cell["vs_serial"]["lower"] >= THRESHOLD and cell["vs_scan"]["lower"] >= THRESHOLD
    cell["meets"] = bool(both)
    cell["below"] = bool(cell["vs_serial"]["upper"] < THRESHOLD or cell["vs_scan"]["upper"] < THRESHOLD)
    cell["p_support"] = 1.0 if not cell["intermediate"] else min(1.0, 2 * max(cell["vs_serial"]["p_above"], cell["vs_scan"]["p_above"]))
    cell["p_refute"] = min(cell["vs_serial"]["p_below"], cell["vs_scan"]["p_below"])
    return cell


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("directory", type=Path, nargs="+")
    parser.add_argument("--h1", type=Path, help="analyze_grid h1.json for the same GPU")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    slices, status, errors = load(args.directory)
    pools = {}
    for directory in args.directory:
        for path in directory.glob("*.a*.json"):
            report = json.loads(path.read_text())
            if report.get("workload"):
                pools.setdefault(Path(report["workload"]["pool"]).name, Path(report["workload"]["pool"]))
    valid = validity(errors, pools, np.random.default_rng(1))
    h1 = json.loads(args.h1.read_text()) if args.h1 else {}
    out = {}
    for dtype in ("float32", "float64"):
        keys = sorted(k for k in slices if k[1] == dtype and not k[0].startswith("a_"))
        if not keys:
            continue
        h2_slices, h3_slices = {}, {}
        for index, key in enumerate(keys):
            s = Slice(key[0], dtype, slices[key], status, valid)
            h2_slices[key[0]] = h2(s, seed=5000 + index)
            h3_slices[key[0]] = [h3_cell(s, B) for B in s.Bs]
        rhos = [v for v in h2_slices.values() if v["rho"] is not None]
        h2_verdict = ("supported" if rhos and all(v["ci95"][0] is not None and v["ci95"][0] > 0 for v in rhos)
                      else "refuted" if any(v["ci95"][1] is not None and v["ci95"][1] < 0 for v in rhos)
                      else "inconclusive")
        h2_p = (max(v["p_support"] for v in rhos) if rhos else 1.0, min(v["p_refute"] for v in rhos) if rhos else 1.0)
        pairs, all_cells = [], []
        for cells in h3_slices.values():
            measured = [c for c in cells if "meets" in c]
            all_cells += measured
            for a, b in zip(cells, cells[1:]):
                if "meets" in a and "meets" in b:
                    pairs.append((a, b))
        h3_verdict = ("supported" if any(a["meets"] and b["meets"] for a, b in pairs)
                      else "refuted" if all_cells and all(c["below"] for c in all_cells)
                      else "inconclusive")
        h3_p = (min((max(a["p_support"], b["p_support"]) for a, b in pairs), default=1.0),
                max((c["p_refute"] for c in all_cells), default=1.0))
        families = (h1.get(dtype) or {}).get("families", {})
        # all families must support; any family refuting at alpha / (number of families) refutes
        h1_p = (max((f["p_support"] for f in families.values()), default=1.0),
                min(1.0, len(families) * min((f["p_refute"] for f in families.values()), default=1.0)))
        support = holm([h1_p[0], h2_p[0], h3_p[0], 1.0])
        refute = holm([h1_p[1], h2_p[1], h3_p[1], 1.0])
        out[dtype] = {
            "H2": {"verdict_ci": h2_verdict, "p_support": h2_p[0], "p_refute": h2_p[1],
                   "p_support_holm": float(support[1]), "p_refute_holm": float(refute[1]), "slices": h2_slices},
            "H3": {"verdict_ci": h3_verdict, "p_support": h3_p[0], "p_refute": h3_p[1],
                   "p_support_holm": float(support[2]), "p_refute_holm": float(refute[2]), "slices": h3_slices},
            "H1_recombined": {"p_support": h1_p[0], "p_refute": h1_p[1],
                              "p_support_holm": float(support[0]), "p_refute_holm": float(refute[0])},
        }
        for name in ("H2", "H3", "H1_recombined"):
            entry = out[dtype][name]
            entry["verdict_holm"] = ("supported" if entry["p_support_holm"] < 0.05 else
                                     "refuted" if entry["p_refute_holm"] < 0.05 else "inconclusive")
        print(dtype, {n: (out[dtype][n].get("verdict_ci"), out[dtype][n]["verdict_holm"]) for n in ("H1_recombined", "H2", "H3")})
        for pool, v in h2_slices.items():
            print(f"  {pool}: L* {dict(zip(v['B'], v['L_star']))} rho {v['rho']} CI {v['ci95']}")
    args.out.write_text(json.dumps(out, indent=1, default=float) + "\n")


if __name__ == "__main__":
    main()

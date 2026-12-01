"""Compare the H4 crossover under independent per-mode fixed-overhead estimates."""

from collections import defaultdict
from math import isfinite, log2
from statistics import median

from .selector_data import cell_key, digest


MODES = ("jit", "eager")
PAIR = ("serial_unroll4", "mpx_scan")


def _crossing(batch_times):
    """The first adjacent transition from scan faster to serial faster, with log-B interpolation."""
    previous = None
    for B, serial, scan in sorted(batch_times):
        if serial is None or scan is None:
            previous = None
            continue
        ratio = log2(scan / serial)
        if previous is not None and previous[1] < 0 <= ratio:
            b0, r0 = previous
            return 2 ** (log2(b0) - r0 / (ratio - r0) * log2(B / b0))
        previous = B, ratio
    return None


def _positive(value, name, *, allow_zero=False):
    value = float(value)
    if not isfinite(value) or value < 0 or (value == 0 and not allow_zero):
        raise ValueError(f"{name} must be finite and {'nonnegative' if allow_zero else 'positive'}")
    return value


def predict_h4(plan, frozen, budget, provenance, *, use_calibrated=False):
    if frozen.get("kind") != "selector-prediction-v1" or frozen.get("plan_sha256") != digest(plan):
        raise ValueError("base selector predictions do not match the H4 plan")
    if not provenance.strip():
        raise ValueError("document how the fixed overhead was estimated")
    fixed = {}
    candidates = {cell_key(c): c for c in plan["cells"] if c["split"] == "heldout" and c["N"] <= 32}
    for row in budget:
        key = cell_key({**row, "B": int(row["B"])})
        label = key, row["mode"], row["solver"]
        if key not in candidates or row["mode"] not in MODES or row["solver"] not in PAIR:
            raise ValueError(f"budget is outside the H4 short-horizon held-out plan: {label}")
        if label in fixed:
            raise ValueError(f"duplicate H4 budget: {label}")
        fixed[label] = _positive(row["fixed_ms"], "fixed_ms", allow_zero=True)
    if not fixed:
        raise ValueError("no H4 fixed overhead estimates")
    predictions = {}
    field = "components_ms" if use_calibrated else "raw_components_ms"
    requested = {key for key, _, _ in fixed}
    for key in sorted(requested):
        cell = candidates[key]
        prior = frozen["cells"][key]
        modes = {}
        for mode in MODES:
            variants = {}
            for spec in PAIR:
                label = key, mode, spec
                if label not in fixed:
                    raise ValueError(f"missing H4 fixed overhead estimate for {label}")
                info = prior["predictions"].get(spec)
                if info is None:
                    raise ValueError(f"no model coverage for {key} {spec}")
                # Hold the estimated compute term fixed. The budget comes from a separate
                # instrumentation or a sensitivity assumption, never the evaluation timing.
                total = _positive(sum(info[field][1:]) + fixed[label], "predicted latency")
                variants[spec] = {"fixed_ms": fixed[label], "latency_ms": total,
                                  "predicted_fixed_share": fixed[label] / total}
            modes[mode] = variants
        predictions[key] = {**{name: cell[name] for name in ("pool", "dtype", "N", "B")}, "modes": modes}
    return {"kind": "selector-h4-prediction-v1", "plan_sha256": digest(plan),
            "base_prediction_sha256": digest(frozen), "budget_provenance": provenance,
            "use_calibrated": use_calibrated, "cells": predictions}


def score_h4(plan, frozen, measurements):
    if frozen.get("kind") != "selector-h4-prediction-v1" or frozen.get("plan_sha256") != digest(plan):
        raise ValueError("H4 predictions do not match the plan")
    observed = defaultdict(list)
    signatures, batches, seen = {}, {}, set()
    for report in measurements:
        fingerprint = digest(report)
        if fingerprint in seen:
            continue
        seen.add(fingerprint)
        if report.get("kind") != "selector-h4-measurement-v1":
            raise ValueError("expected a member C H4 measurement")
        if (report["platform"], report["device"]) != (plan["platform"], plan["device"]):
            raise ValueError("H4 measurement target differs from the plan")
        for row in report["cells"]:
            key = cell_key(row)
            target = frozen["cells"].get(key)
            if target is None:
                continue
            if row["N"] != target["N"]:
                raise ValueError(f"incorrect H4 horizon for {key}")
            environment = report["environment"]
            gpu = environment.get("gpu") or {}
            signature = (digest(report["input_hashes"]), environment.get("hostname"),
                         environment.get("jax"), gpu.get("driver"), gpu.get("power_limit_w"))
            if signatures.setdefault((row["pool"], row["dtype"]), signature) != signature:
                raise ValueError(f"H4 reports mix input pools or execution environments for {key}")
            if batches.setdefault(key, row["problem_indices"]) != row["problem_indices"]:
                raise ValueError(f"H4 reports use different problem indices for {key}")
            all_valid = all(row["modes"][mode][spec].get("status") == "ok"
                            for spec in PAIR for mode in MODES)
            if all_valid:
                observed[key].append(row)
    groups = defaultdict(list)
    for key, row in frozen["cells"].items():
        groups[(row["pool"], row["dtype"], row["N"])].append((key, row))

    summaries = []
    for (pool, dtype, horizon), items in sorted(groups.items()):
        estimates, actual = {}, {}
        for mode in MODES:
            predicted_curve, observed_curve = [], []
            for key, row in items:
                expected = [row["modes"][mode][spec]["latency_ms"] for spec in PAIR]
                paired = []
                for measured in observed[key]:
                    entries = [measured["modes"][mode][spec] for spec in PAIR]
                    paired.append([_positive(x["median_ms"], "measured latency") for x in entries])
                actual_pair = [median(values) for values in zip(*paired)] if paired else [None, None]
                observed_curve.append((row["B"], *actual_pair))
                # Compare against the same observed points; a missing measured point breaks the curve.
                predicted_curve.append((row["B"], *(expected if paired else [None, None])))
            estimates[mode], actual[mode] = _crossing(predicted_curve), _crossing(observed_curve)
        predicted_shift = log2(estimates["eager"] / estimates["jit"]) if all(estimates.values()) else None
        measured_shift = log2(actual["eager"] / actual["jit"]) if all(actual.values()) else None
        result = "inconclusive"
        if predicted_shift is not None and measured_shift is not None:
            if predicted_shift * measured_shift < 0:
                result = "opposite_direction"
            elif predicted_shift * measured_shift > 0 and 0.5 <= abs(measured_shift / predicted_shift) <= 2.0:
                result = "same_direction_within_factor_two"
        summaries.append({"pool": pool, "dtype": dtype, "N": horizon, "predicted_B_star": estimates,
                          "measured_B_star": actual, "predicted_log2_shift": predicted_shift,
                          "measured_log2_shift": measured_shift, "descriptive_comparison": result})
    return {"kind": "selector-h4-score-v1", "prediction_sha256": digest(frozen), "slices": summaries}

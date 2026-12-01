"""Freeze solver choices before scoring against the held-out execution results."""

from collections import Counter, defaultdict
from math import log2

import numpy as np

from .cost_model import CostModel, family, fit_weights, required_width, segment_length
from .selector_data import cell_key, digest, validate_labels


METHODS = ("microbench", "calibrated", "always_serial", "always_scan",
           "fixed_segment", "threshold", "lookup")


def fastest(times):
    return min(times, key=lambda key: (times[key], key)) if times else None


def _shape(cell):
    return cell["n"], cell["m"], cell["dtype"]


def _legal(label):
    return {solver: v["median_ms"] for solver, v in label["solvers"].items()
            if v["state"] == "ok" and v["median_ms"] is not None}


def _allowed(cell):
    return set(cell["candidates"]) - set(cell["memory_exclusions"])


def _learning_rows(plan, labels):
    if labels is None:
        return []
    validate_labels(plan, labels, "dev")
    return [(row, labels["cells"][cell_key(row)]) for row in plan["cells"] if row["split"] == "dev"]


def _threshold(training):
    """Fit a single batch split between the original serial and scan per shape."""
    if not training:
        return None
    sizes = sorted({cell["B"] for cell, _ in training})
    options = []
    for limit in [*sizes, sizes[-1] + 1]:
        for above in ("mpx_serial", "mpx_scan"):
            loss, missing = 0.0, 0
            for cell, times in training:
                chosen = _by_threshold(cell["B"], (limit, above))
                if chosen not in times:
                    missing += 1
                else:
                    loss += times[chosen] / min(times.values()) - 1
            options.append((missing, loss, limit, above != "mpx_serial", above))
    _, _, limit, _, above = min(options)
    return limit, above


def _by_threshold(batch, threshold):
    if threshold is None:
        return None
    limit, above = threshold
    if batch >= limit:
        return above
    return "mpx_scan" if above == "mpx_serial" else "mpx_serial"


def _lookup(cell, training, allowed):
    neighbors = []
    for other, times in training:
        winner = fastest(times)
        if winner in allowed:
            dist = abs(log2(cell["B"] / other["B"])) + abs(log2(cell["N"] / other["N"]))
            neighbors.append((dist, other["pool"] != cell["pool"], winner))
    return min(neighbors)[-1] if neighbors else None


class Selector:
    """Use one independently measured profile per target device, dimension and dtype."""

    def __init__(self, plan, profiles, development=None, extrapolate=False):
        self.models = {}
        self.profile_ids = {}
        self.profile_hosts = set()
        self.extrapolate = extrapolate
        for profile in profiles:
            if (profile.get("kind"), profile.get("platform"), profile.get("device")) != (
                "selector-microbench-v1", plan["platform"], plan["device"]
            ):
                raise ValueError("microbenchmark profile does not match plan platform and device")
            shape = _shape(profile)
            if shape in self.models:
                raise ValueError(f"duplicate microbenchmark shape {shape}")
            self.models[shape] = CostModel(profile, extrapolate=extrapolate)
            self.profile_ids["|".join(map(str, shape))] = digest(profile)
            if profile.get("environment", {}).get("hostname"):
                self.profile_hosts.add(profile["environment"]["hostname"])
        if not self.models:
            raise ValueError("at least one microbenchmark profile is required")
        self.design = defaultdict(list)
        self.training = defaultdict(list)
        self.known_invalid = set()
        for cell, label in _learning_rows(plan, development):
            shape = _shape(cell)
            legal = {key: value for key, value in _legal(label).items() if key in _allowed(cell)}
            if legal:
                self.training[shape].append((cell, legal))
            for solver, entry in label["solvers"].items():
                quality = entry.get("validity")
                if quality and not quality["valid"]:
                    self.known_invalid.add((cell["pool"], cell["dtype"], solver))
                if solver not in _allowed(cell) or entry["state"] not in ("ok", "numerically_invalid"):
                    continue
                vector = self.components(cell, solver)
                if vector is not None:
                    self.design[(shape, family(solver))].append(vector / entry["median_ms"])
        self.weights = {key: fit_weights(values) for key, values in self.design.items()}
        self.thresholds = {key: _threshold(rows) for key, rows in self.training.items()}

    def components(self, cell, solver):
        model = self.models.get(_shape(cell))
        width = required_width(cell["B"], cell["N"], solver)
        if model is None or cell["B"] < model.min_width or (not self.extrapolate and width > model.max_width):
            return None
        return model.components(cell["B"], cell["N"], solver)

    def predict_cell(self, cell, fixed_segment=8, eligible=None):
        """Rank candidates without access to held-out latency or correctness labels."""
        shape = _shape(cell)
        allowed = _allowed(cell)
        if eligible is not None:
            allowed &= set(eligible)
        invalid = {solver for solver in allowed if (cell["pool"], cell["dtype"], solver) in self.known_invalid}
        training = self.training.get(shape, [])
        no_profile, extrapolated, candidates = [], [], {}
        for solver in sorted(allowed):
            vector = self.components(cell, solver)
            if vector is None:
                no_profile.append(solver)
                continue
            factor = self.weights.get((shape, family(solver)), np.ones(3))
            corrected = vector * factor
            candidates[solver] = {"raw_ms": float(vector.sum()), "calibrated_ms": float(corrected.sum()),
                                  "raw_components_ms": vector.tolist(), "components_ms": corrected.tolist()}
            if required_width(cell["B"], cell["N"], solver) > self.models[shape].max_width:
                extrapolated.append(solver)

        def by_latency(field):
            return fastest({solver: info[field] for solver, info in candidates.items() if solver not in invalid})

        fixed = f"seg_scan_L{fixed_segment}"
        if fixed not in allowed:
            equivalent = sorted(solver for solver in allowed if family(solver) == "seg_scan"
                                and segment_length(solver, cell["N"]) == min(fixed_segment, cell["N"]))
            fixed = equivalent[0] if equivalent else None
        choices = {
            "microbench": by_latency("raw_ms"), "calibrated": by_latency("calibrated_ms"),
            "always_serial": "mpx_serial", "always_scan": "mpx_scan",
            "fixed_segment": fixed,
            "threshold": _by_threshold(cell["B"], self.thresholds.get(shape)),
            "lookup": _lookup(cell, training, allowed),
        }
        choices = {method: solver if solver in allowed else None for method, solver in choices.items()}
        return {"choices": choices, "predictions": candidates, "no_profile": no_profile,
                "extrapolated": extrapolated, "development_invalid": sorted(invalid)}


    def choose(self, cell, eligible, *, calibrated=True):
        """Return a registry ID and effective segment length, or abstain on unsupported inputs."""
        result = self.predict_cell(cell, eligible=eligible)
        key = "calibrated" if calibrated else "microbench"
        solver = result["choices"][key]
        if solver is None:
            return {"solver": None, "reason": "no_eligible_modelled_solver", **result}
        times = result["predictions"][solver]
        return {"solver": solver, "segment_length": segment_length(solver, cell["N"]),
                "estimated_ms": times[f"{'calibrated' if calibrated else 'raw'}_ms"], **result}


def freeze(plan, profiles, development=None, fixed_segment=8, extrapolate=False):
    if plan.get("kind") != "selector-plan-v1" or fixed_segment < 1:
        raise ValueError("a selector plan and a positive fixed length are required")
    selector = Selector(plan, profiles, development, extrapolate=extrapolate)
    rows = {cell_key(cell): selector.predict_cell(cell, fixed_segment)
            for cell in plan["cells"] if cell["split"] == "heldout"}
    return {
        "kind": "selector-prediction-v1", "plan_sha256": digest(plan),
        "development_sha256": digest(development) if development is not None else None,
        "profiles": selector.profile_ids, "profile_hosts": sorted(selector.profile_hosts),
        "fixed_segment": fixed_segment, "extrapolation_allowed": extrapolate,
        "calibration": {"|".join(map(str, (*shape, mode))): {
            "weights": weights.tolist(), "development_points": len(selector.design[(shape, mode)])
        } for (shape, mode), weights in selector.weights.items()},
        "thresholds": {"|".join(map(str, key)): value for key, value in selector.thresholds.items()},
        "cells": rows,
    }


def _summary(rows, *, errors=()):
    denominator = sum(row["oracle"] is not None for row in rows)
    available = [row["regret"] for row in rows if row["regret"] is not None]
    outcomes = Counter(row["outcome"] for row in rows)
    return {
        "cells": len(rows), "cells_with_oracle": denominator,
        "valid_selections": len(available), "coverage": len(available) / denominator if denominator else None,
        "oracle_matches": sum(row["solver"] == row["oracle"] for row in rows if row["regret"] is not None),
        "within_10_percent": sum(value <= 0.1 for value in available), "outcomes": dict(outcomes),
        "mean_regret": float(np.mean(available)) if available else None,
        "median_regret": float(np.median(available)) if available else None,
        "p95_regret": float(np.quantile(available, 0.95)) if available else None,
        "max_regret": max(available) if available else None,
        "latency_error_count": len(errors),
        "median_absolute_relative_latency_error": float(np.median(errors)) if len(errors) else None,
    }


def score(plan, predictions, labels):
    validate_labels(plan, labels, "heldout")
    if (predictions.get("kind"), predictions.get("plan_sha256")) != ("selector-prediction-v1", digest(plan)):
        raise ValueError("frozen predictions do not match the evaluation plan")
    if predictions["cells"].keys() != labels["cells"].keys():
        raise ValueError("frozen predictions do not cover the exact held-out grid")
    rows, timing_rows = [], []
    for cell in plan["cells"]:
        if cell["split"] != "heldout":
            continue
        key = cell_key(cell)
        predicted = predictions["cells"][key]
        label = labels["cells"][key]
        allowed = _allowed(cell)
        legal = {solver: ms for solver, ms in _legal(label).items() if solver in allowed}
        oracle = fastest(legal)
        common = {name: cell[name] for name in ("pool", "B", "N", "n", "m", "dtype")}
        for method, field in (("microbench", "raw_ms"), ("calibrated", "calibrated_ms")):
            for solver, times in predicted["predictions"].items():
                measured = label["solvers"][solver]["median_ms"]
                if measured is None:
                    continue
                timing_rows.append({**common, "method": method, "solver": solver,
                                    "predicted_ms": times[field], "measured_ms": measured,
                                    "absolute_relative_error": abs(times[field] / measured - 1),
                                    "state": label["solvers"][solver]["state"],
                                    "extrapolated": solver in predicted["extrapolated"]})
        for method in METHODS:
            solver = predicted["choices"].get(method)
            if solver is not None and solver not in allowed:
                raise ValueError(f"frozen choice {solver} is outside the plan for {key}")
            if oracle is None:
                outcome = "no_legal_oracle"
            elif solver is None:
                outcome = "no_choice"
            else:
                outcome = label["solvers"][solver]["state"]
            measured = legal.get(solver)
            rows.append({
                **common, "method": method, "solver": solver, "oracle": oracle,
                "selected_ms": measured, "oracle_ms": legal.get(oracle), "outcome": outcome,
                "regret": max(0.0, measured / legal[oracle] - 1) if measured is not None else None,
                "extrapolated": solver in predicted["extrapolated"],
            })
    precisions = sorted({r["dtype"] for r in rows})
    groups = {}
    for precision in [None, *precisions]:
        groups[precision or "all"] = {
            method: _summary(
                [r for r in rows if r["method"] == method and (precision is None or r["dtype"] == precision)],
                errors=[r["absolute_relative_error"] for r in timing_rows
                        if r["method"] == method and (precision is None or r["dtype"] == precision)],
            ) for method in METHODS
        }
    host = labels["hardware"][2] if labels["hardware"] else None
    return ({"kind": "selector-score-v1", "plan_sha256": digest(plan),
             "prediction_sha256": digest(predictions), "labels_sha256": digest(labels),
             "hardware": labels["hardware"], "profile_hosts": predictions["profile_hosts"],
             "same_profile_host": host in predictions["profile_hosts"] if host else None,
             "process_reports": labels["process_reports"], "metrics": groups},
            rows, timing_rows)

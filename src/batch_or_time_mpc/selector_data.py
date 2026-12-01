"""Build label-free grids and extract split-specific labels from the B timing harness."""

from collections import Counter, defaultdict
from functools import cache
from hashlib import sha256
import json
from pathlib import Path
import re
import tomllib

import numpy as np

from .cost_model import supported
from .lq import ERROR_LIMIT


SPLITS = ("dev", "heldout")
JOB_RETRY = re.compile(r"(.+\.r\d+)\.a\d+\.json$")


def encode(value):
    return (json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n").encode("utf-8")


def digest(value):
    return sha256(encode(value)).hexdigest()


def cell_key(cell):
    return f"{cell['pool']}|{cell['dtype']}|{cell['B']}"


def pool_inputs(path):
    return sorted(p for p in path.glob("*.npz") if not p.name.startswith("reference-"))


def make_plan(grid_path, root, platform, device, heldout_path, min_processes):
    """Read shapes from one input per pool. No timing results enter the plan."""
    grid = tomllib.loads(grid_path.read_text(encoding="utf-8"))
    holdout = None if heldout_path is None else {
        cell_key(row): bool(row["heldout"])
        for row in json.loads(heldout_path.read_text(encoding="utf-8"))
    }
    skip_path = grid["run"].get("skip_file")
    skip = defaultdict(set)
    if skip_path is not None:
        for row in json.loads((root / skip_path).read_text(encoding="utf-8")):
            skip[cell_key(row)].update(row["solvers"])
    cells, unsupported = {}, set()
    for spec in grid["slices"]:
        path = root / spec["pool"]
        files = pool_inputs(path)
        if not files:
            raise ValueError(f"no LQ inputs under {path}")
        with np.load(files[0], allow_pickle=False) as sample:
            horizon, n, m = map(int, sample["B"].shape)
        candidates = sorted(set(filter(supported, spec["solvers"])))
        unsupported.update(name for name in spec["solvers"] if not supported(name))
        if not candidates:
            raise ValueError(f"{path.name} has no modelled solver")
        for dtype in spec["dtypes"]:
            for block in spec["blocks"]:
                for size in block:
                    if size < 1:
                        raise ValueError(f"{path.name}: B must be positive")
                    row = {"pool": path.name, "dtype": dtype, "B": size,
                           "N": horizon, "n": n, "m": m, "candidates": candidates}
                    key = cell_key(row)
                    if key in cells:
                        raise ValueError(f"duplicate plan cell {key}")
                    held = holdout is None or holdout.get(key, True)
                    row["split"] = "heldout" if held else "dev"
                    row["memory_exclusions"] = sorted(skip.get(key, set()) & set(candidates))
                    cells[key] = row
    if not cells or min_processes < 1:
        raise ValueError("a nonempty grid and a positive process threshold are required")
    return {"kind": "selector-plan-v1", "dataset": grid["run"]["name"], "platform": platform,
            "device": device, "min_processes": min_processes,
            "unsupported_solvers": sorted(unsupported), "cells": list(cells.values())}


@cache
def _scenario_index(path):
    result = []
    for sample in pool_inputs(path):
        with np.load(sample, allow_pickle=False) as arrays:
            info = json.loads(arrays["metadata"].item())
        scenario = info.get("scenario")
        result.append((str(scenario), str(scenario) if scenario is not None else sample.stem))
    return result


def _scenarios(report, root):
    workload = report["workload"]
    if "scenario_by_index" in workload:
        result = list(map(str, workload["scenario_by_index"]))
    else:
        saved_path = Path(workload["pool"])
        by_name = root / "data" / saved_path.name
        recorded_path = root / saved_path
        path = by_name if by_name.is_dir() else recorded_path
        accepted = set(map(str, workload.get("scenarios", [])))
        result = [label for raw, label in _scenario_index(path) if not accepted or raw in accepted]
    if len(result) != len(workload["input_hashes"]):
        raise ValueError(f"scenario mapping differs from the timing input order for {workload['pool']}")
    return result


def _hardware(report):
    manifest = report["manifest"]
    gpu = manifest.get("gpu") or {}
    platform = manifest.get("platform", "gpu")
    return (platform, manifest.get("device_kind") or gpu.get("name") or "unknown",
            manifest.get("hostname"), gpu.get("memory_total_mib"), gpu.get("driver"),
            gpu.get("power_limit_w"), manifest.get("jax"), manifest.get("jaxlib"))


def _cluster_validity(checked, seed, draws=2000):
    """The B rule: cluster bootstrap the failure rate, once per distinct input."""
    by_scenario = defaultdict(list)
    for scenario, failure in checked.values():
        by_scenario[scenario].append(failure)
    if not by_scenario:
        return None
    failures = np.array([sum(group) for group in by_scenario.values()])
    counts = np.array([len(group) for group in by_scenario.values()])
    rng = np.random.default_rng(seed)
    ratios = []
    for start in range(0, draws, 128):
        indices = rng.integers(len(counts), size=(min(draws - start, 128), len(counts)))
        ratios.extend(failures[indices].sum(axis=1) / counts[indices].sum(axis=1))
    low, high = map(float, np.quantile(ratios, [0.025, 0.975]))
    return {"valid": low <= ERROR_LIMIT, "rate": float(failures.sum() / counts.sum()),
            "ci95": [low, high], "inputs": int(counts.sum()), "scenarios": len(counts)}


def _measurement(entry):
    if entry.get("status") not in ("ok", "accuracy_fail"):
        return None
    rounds = entry.get("rounds_ms")
    if not rounds:
        return None
    values = np.concatenate(rounds)
    if not values.size or not np.isfinite(values).all() or np.any(values <= 0):
        raise ValueError("invalid or nonpositive timing samples")
    return float(np.median(values))


def _report_paths(inputs):
    return sorted({path.resolve() for item in inputs
                   for path in (item.rglob("*.json") if item.is_dir() else [item])})


def extract(plan, paths, split, root):
    """Export one split only, including aggregate validity computed on that split."""
    if plan.get("kind") != "selector-plan-v1" or split not in SPLITS:
        raise ValueError("expected a selector plan and a supported split")
    cells = {cell_key(row): row for row in plan["cells"] if row["split"] == split}
    timings = defaultdict(list)
    statuses = defaultdict(Counter)
    checks = defaultdict(dict)
    cell_batches, pool_identity, workloads = {}, {}, {}
    processes, files, devices, counts = set(), set(), set(), Counter()
    hardware = None
    for path in _report_paths(paths):
        content = path.read_bytes()
        fingerprint = sha256(content).hexdigest()
        if fingerprint in files:
            continue
        files.add(fingerprint)
        report = json.loads(content)
        if not isinstance(report, dict) or report.get("kind") != "block":
            continue
        if not report.get("valid") or report.get("data_mode", "pool") != "pool":
            counts["excluded_process_reports"] += 1
            continue
        workload, dtype = report["workload"], report["dtype"]
        pool = Path(workload["pool"]).name
        points = []
        for point in report["points"]:
            key = cell_key({"pool": pool, "dtype": dtype, "B": point["B"]})
            if key not in cells:
                continue
            row = cells[key]
            missing = (set(row["candidates"]) - set(row["memory_exclusions"])) - set(point["variants"])
            if missing:
                counts["points_missing_planned_candidates"] += 1
                continue
            if tuple(workload[d] for d in ("N", "n", "m")) != tuple(row[d] for d in ("N", "n", "m")):
                raise ValueError(f"timing shape differs from the plan for {key}")
            points.append((key, row, point))
        if not points:
            continue

        identity = _hardware(report)
        if identity[:2] != (plan["platform"], plan["device"]):
            raise ValueError(f"{path}: measured device {identity[:2]} differs from the grid target")
        if hardware is not None and hardware != identity:
            raise ValueError(f"{path}: reports mix hosts, device configurations, or software versions")
        hardware = identity
        device_uuid = (report["manifest"].get("gpu") or {}).get("uuid")
        if device_uuid:
            devices.add(device_uuid)
        job = JOB_RETRY.fullmatch(path.name)
        process = job[1] if job else fingerprint
        if process in processes:
            raise ValueError(f"more than one valid report for {process}")
        processes.add(process)

        pool_id = digest(workload["input_hashes"])
        if pool_identity.setdefault((pool, dtype), pool_id) != pool_id:
            raise ValueError(f"{pool} {dtype}: reports use different input pools")
        if (pool, dtype) not in workloads:
            workloads[(pool, dtype)] = _scenarios(report, root)
        scenarios = workloads[(pool, dtype)]
        if "scenario_by_index" in workload and scenarios != list(map(str, workload["scenario_by_index"])):
            raise ValueError(f"{pool} {dtype}: scenario labels differ across reports")
        for key, row, point in points:
            indices = point["problem_indices"]
            batch_id = digest([pool_id, indices])
            if len(indices) != row["B"] or not all(0 <= i < len(scenarios) for i in indices):
                raise ValueError(f"{path}: invalid problem indices for {key}")
            if cell_batches.setdefault(key, batch_id) != batch_id:
                raise ValueError(f"{path}: different inputs or tile order in the same cell {key}")
            for solver in row["candidates"]:
                entry = point["variants"].get(solver, {"status": "skipped_by_model"})
                statuses[(key, solver)][entry["status"]] += 1
                measured = _measurement(entry)
                if measured is not None:
                    timings[(key, solver)].append(measured)
                labels = entry.get("checks", {}).get("per_problem")
                if labels is None:
                    continue
                aggregated = checks[(pool, dtype, solver)]
                for index, checks_row in zip(indices, labels, strict=True):
                    previous = aggregated.get(index, (scenarios[index], False))
                    aggregated[index] = (scenarios[index], previous[1] or not bool(checks_row[-1]))

    validity = {k: _cluster_validity(checks[k], 2468) for k in sorted(checks)}
    result = {}
    for key, row in cells.items():
        solvers = {}
        for solver in row["candidates"]:
            medians = timings[(key, solver)]
            quality = validity.get((row["pool"], row["dtype"], solver))
            observed = statuses[(key, solver)]
            if not observed:
                state = "not_measured"
            elif not medians:
                state = "unavailable"
            elif len(medians) < plan["min_processes"]:
                state = "insufficient_processes"
            elif quality is None:
                state = "validity_unknown"
            else:
                state = "ok" if quality["valid"] else "numerically_invalid"
            solvers[solver] = {"state": state, "median_ms": float(np.median(medians)) if medians else None,
                               "processes": len(medians), "validity": quality, "statuses": dict(observed)}
        result[key] = {"batch_sha256": cell_batches.get(key), "solvers": solvers}
    return {"kind": "selector-labels-v1", "split": split, "plan_sha256": digest(plan),
            "hardware": hardware, "gpu_uuids": sorted(devices), "process_reports": len(processes),
            "counts": dict(counts), "cells": result}


def compare_inputs(left, right):
    """Audit whether two device reports actually used identical ordered LQ inputs."""
    for labels in (left, right):
        if labels.get("kind") != "selector-labels-v1" or labels.get("split") != "heldout":
            raise ValueError("cross-device input comparison expects two held-out label exports")
    lhs, rhs = left["cells"], right["cells"]
    shared = sorted(lhs.keys() & rhs.keys())
    identical, differing, unmatched = [], [], []
    for key in shared:
        a, b = lhs[key].get("batch_sha256"), rhs[key].get("batch_sha256")
        if not a or not b:
            unmatched.append(key)
        elif a == b:
            identical.append(key)
        else:
            differing.append(key)
    return {"kind": "selector-input-audit-v1", "common_cells": len(shared),
            "left_hardware": left["hardware"], "right_hardware": right["hardware"],
            "identical": identical, "different": differing, "missing_fingerprint": unmatched,
            "left_only": sorted(lhs.keys() - rhs.keys()), "right_only": sorted(rhs.keys() - lhs.keys())}


def validate_labels(plan, labels, split):
    if (labels.get("kind"), labels.get("split"), labels.get("plan_sha256")) != (
        "selector-labels-v1", split, digest(plan)
    ):
        raise ValueError(f"expected {split} labels linked to this exact plan")
    keys = {cell_key(row) for row in plan["cells"] if row["split"] == split}
    if labels["cells"].keys() != keys:
        raise ValueError(f"{split} labels contain unexpected or missing grid cells")

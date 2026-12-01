import copy
import json
from pathlib import Path

import numpy as np
import pytest

from batch_or_time_mpc.cost_model import CostModel, PROBES, required_width, scan_widths
from batch_or_time_mpc.lq import sparse_reference
from batch_or_time_mpc.selector import Selector, freeze, score
from batch_or_time_mpc.selector_data import cell_key, compare_inputs, digest, encode, extract, make_plan
from batch_or_time_mpc.selector_diagnostics import kkt_residual
from batch_or_time_mpc.selector_h4 import MODES, PAIR, predict_h4, score_h4
from batch_or_time_mpc.synthetic import synthetic_problem


def profile(widths=(1, 8, 32)):
    return {"kind": "selector-microbench-v1", "platform": "cpu", "device": "cpu",
            "n": 4, "m": 2, "dtype": "float64", "environment": {"hostname": "one-host"},
            "jax_call_overhead": {"jit_identity": {"median_ms": 0.01}},
            "stages": [{"width": width,
                        "ops": {name: {"median_ms": 0.02 + width / 1000} for name in PROBES}}
                       for width in widths]}


def cell(batch, split, candidates=("mpx_scan", "mpx_serial")):
    return {"pool": "syn-n4-N5", "dtype": "float64", "B": batch, "n": 4, "m": 2, "N": 5,
            "split": split, "candidates": list(candidates), "memory_exclusions": []}


def plan(*cells):
    return {"kind": "selector-plan-v1", "dataset": "test", "platform": "cpu", "device": "cpu",
            "min_processes": 1, "cells": list(cells)}


def variant(latency, passed, count):
    return {"status": "ok" if passed else "accuracy_fail",
            "rounds_ms": [[latency, latency]],
            "checks": {"per_problem": [[0.0, 0.0, 0.0, passed]] * count}}


def block(pool, path, *, modified=False, valid=True):
    points = [
        {"B": 1, "problem_indices": [0],
         "variants": {"mpx_serial": variant(2.0, True, 1), "mpx_scan": variant(1.0, False, 1)}},
        {"B": 2, "problem_indices": [1, 1],
         "variants": {"mpx_serial": variant(2.0, True, 2), "mpx_scan": variant(1.5, True, 2)}},
    ]
    if modified:
        points[1]["problem_indices"] = [2, 2]
    path.write_bytes(encode({
        "kind": "block", "data_mode": "pool", "valid": valid, "dtype": "float64",
        "manifest": {"platform": "cpu", "device_kind": "cpu", "hostname": "one-host"},
        "workload": {"pool": pool, "N": 5, "n": 4, "m": 2, "input_hashes": ["a", "b", "c"],
                     "scenario_by_index": ["dev-scenario", "heldout-scenario", "unused-scenario"]},
        "points": points,
    }))


def test_cost_components_support_segment_padding_and_endpoints():
    model = CostModel(profile())
    assert scan_widths(5) == (2, 1, 2)
    assert required_width(2, 5, "seg_scan_L2") == 12
    np.testing.assert_allclose(model.components(2, 5, "seg_scan_L5"),
                               model.components(2, 5, "seg_scan_L512"))
    for solver in PAIR + ("mpx_serial", "scan_solve", "seg_scan_L2", "seg_serial_L2"):
        components = model.components(2, 5, solver)
        assert components.shape == (3,)
        assert np.all(components > 0)


def test_extrapolation_is_explicit_and_runtime_can_abstain():
    row = cell(4, "heldout")
    strict = Selector(plan(row), [profile(widths=(1, 4))])
    choice = strict.choose(row, ["mpx_scan"])
    assert choice["solver"] is None
    loose = Selector(plan(row), [profile(widths=(1, 4))], extrapolate=True)
    choice = loose.choose(row, ["mpx_scan"])
    assert choice["solver"] == "mpx_scan"
    assert choice["extrapolated"] == ["mpx_scan"]
    assert choice["estimated_ms"] > 0


def test_plan_never_releases_unlisted_cells_as_development(tmp_path):
    (tmp_path / "data/pool").mkdir(parents=True)
    np.savez(tmp_path / "data/pool/one.npz", B=np.zeros((5, 4, 2)))
    grid = tmp_path / "grid.toml"
    grid.write_text('''
[run]
name = "small"
[[slices]]
pool = "data/pool"
dtypes = ["float64"]
blocks = [[1, 2]]
solvers = ["mpx_serial", "mpx_scan", "solver_outside_C"]
''')
    splits = tmp_path / "splits.json"
    splits.write_bytes(encode([{"pool": "pool", "dtype": "float64", "B": 1, "heldout": False}]))
    report = make_plan(grid, tmp_path, "cpu", "cpu", splits, 1)
    assert report["unsupported_solvers"] == ["solver_outside_C"]
    assert [(c["B"], c["split"], c["N"]) for c in report["cells"]] == [(1, "dev", 5), (2, "heldout", 5)]


def test_split_validity_freeze_and_score_do_not_use_evaluation_labels_for_choices(tmp_path):
    row1, row2 = cell(1, "dev"), cell(2, "heldout")
    grid = plan(row1, row2)
    report = tmp_path / "run.json"
    block(row1["pool"], report)
    dev = extract(grid, [report], "dev", tmp_path)
    held = extract(grid, [report], "heldout", tmp_path)
    left, right = dev["cells"][cell_key(row1)], held["cells"][cell_key(row2)]
    assert left["solvers"]["mpx_scan"]["state"] == "numerically_invalid"
    assert right["solvers"]["mpx_scan"]["state"] == "ok"
    assert right["solvers"]["mpx_scan"]["validity"]["inputs"] == 1
    assert len(dev["cells"]) == len(held["cells"]) == 1

    with pytest.raises(ValueError, match="expected dev"):
        freeze(grid, [profile()], held)
    frozen = freeze(grid, [profile()], dev)
    result = frozen["cells"][cell_key(row2)]
    assert result["choices"]["calibrated"] == "mpx_serial"
    assert result["development_invalid"] == ["mpx_scan"]
    summary, rows, _ = score(grid, frozen, held)
    expected = next(row for row in rows if row["method"] == "calibrated")
    assert expected["oracle"] == "mpx_scan"
    assert expected["regret"] == pytest.approx(1 / 3)
    assert summary["metrics"]["all"]["calibrated"]["coverage"] == 1
    corrupt = copy.deepcopy(frozen)
    corrupt["plan_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="do not match"):
        score(grid, corrupt, held)


def test_extraction_filters_invalid_processes_and_rejects_changed_input(tmp_path):
    row = cell(2, "heldout")
    grid = plan(row)
    ok, invalid, changed = (tmp_path / name for name in ("good.json", "invalid.json", "changed.json"))
    block(row["pool"], ok)
    block(row["pool"], invalid, valid=False, modified=True)
    block(row["pool"], changed, modified=True)
    label = extract(grid, [ok, ok, invalid], "heldout", tmp_path)
    assert label["process_reports"] == 1
    assert label["counts"]["excluded_process_reports"] == 1
    with pytest.raises(ValueError, match="different inputs or tile order"):
        extract(grid, [ok, changed], "heldout", tmp_path)


def test_archived_b_report_recovers_scenarios_from_owners_pool(tmp_path):
    row = cell(2, "heldout")
    grid = plan(row)
    grid.update(platform="gpu", device="NVIDIA GeForce RTX 4090")
    report_path = tmp_path / "go2.float64.b0.r0.a0.json"
    block(row["pool"], report_path)
    report = json.loads(report_path.read_text())
    report["manifest"] = {"hostname": "host010", "gpu": {"name": grid["device"], "driver": "driver"}}
    subset = report["workload"].pop("scenario_by_index")
    report["workload"].update(pool=f"/old/archive/data/{row['pool']}", scenarios=subset)
    report_path.write_bytes(encode(report))
    owner_pool = tmp_path / "data" / row["pool"]
    owner_pool.mkdir(parents=True)
    for i, scenario in enumerate(subset):
        np.savez(owner_pool / f"{i}.npz", metadata=json.dumps({"scenario": scenario}))
    result = extract(grid, [report_path], "heldout", tmp_path)
    assert result["hardware"][:3] == ("gpu", grid["device"], "host010")
    assert result["cells"][cell_key(row)]["solvers"]["mpx_scan"]["validity"]["scenarios"] == 1


def test_cross_device_audit_compares_ordered_input_fingerprints(tmp_path):
    row = cell(2, "heldout")
    grid = plan(row)
    ok, changed = tmp_path / "ok.json", tmp_path / "changed.json"
    block(row["pool"], ok)
    block(row["pool"], changed, modified=True)
    left = extract(grid, [ok], "heldout", tmp_path)
    right = extract(grid, [changed], "heldout", tmp_path)
    assert compare_inputs(left, left)["identical"] == [cell_key(row)]
    assert compare_inputs(left, right)["different"] == [cell_key(row)]


def test_inferred_kkt_is_small_for_a_sparse_reference():
    problem, _ = synthetic_problem(4, 5, seed=11, m=2)
    x, u = sparse_reference(problem)[:2]
    result = kkt_residual(problem, x, u)
    assert result["primal"]["scaled_inf"] < 1e-9
    assert result["control_stationarity"]["scaled_inf"] < 1e-9


def test_h4_uses_matching_cells_and_first_up_crossing():
    grid = plan(*(cell(B, "heldout", PAIR) for B in (1, 4, 16)))
    predicted = {"kind": "selector-prediction-v1", "plan_sha256": digest(grid), "cells": {}}
    budgets, rows = [], []
    for c, jit_ratio, eager_ratio in zip(grid["cells"], (0.5, 1, 2), (0.25, 0.5, 1)):
        predicted["cells"][cell_key(c)] = {
            "predictions": {solver: {"raw_components_ms": [0.1, 0.05, 0.05]} for solver in PAIR}
        }
        modes = {}
        for mode, ratio in zip(MODES, (jit_ratio, eager_ratio), strict=True):
            times = dict(zip(PAIR, (1.0, ratio), strict=True))
            modes[mode] = {solver: {"median_ms": time, "status": "ok"} for solver, time in times.items()}
            for solver, time in times.items():
                budgets.append({**c, "mode": mode, "solver": solver, "fixed_ms": time - 0.1})
        rows.append({**c, "modes": modes, "problem_indices": [0] * c["B"]})
    frozen = predict_h4(grid, predicted, budgets, "unit-test fixture")
    measured = {"kind": "selector-h4-measurement-v1", "platform": "cpu", "device": "cpu",
                "environment": {"hostname": "one-host"}, "input_hashes": ["a"], "cells": rows}
    result = score_h4(grid, frozen, [measured])["slices"][0]
    assert result["predicted_B_star"]["jit"] == pytest.approx(4)
    assert result["measured_B_star"]["eager"] == pytest.approx(16)
    assert result["descriptive_comparison"] == "same_direction_within_factor_two"
    measured["cells"][1]["modes"]["jit"]["mpx_scan"]["status"] = "accuracy_fail"
    assert score_h4(grid, frozen, [measured])["slices"][0]["descriptive_comparison"] == "inconclusive"

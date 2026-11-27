import importlib.util
from pathlib import Path

import numpy as np

spec = importlib.util.spec_from_file_location("analyze_grid", Path(__file__).parents[1] / "scripts/analyze_grid.py")
grid = importlib.util.module_from_spec(spec)
spec.loader.exec_module(grid)
inf, nan = np.inf, np.nan


def test_interpolated_upward_crossing():
    low, high = grid.first_up_crossing([1, 2, 4, 8], [-1.0, -0.5, 0.5, 1.0])
    assert low == high and abs(low - 2 ** 1.5) < 1e-9


def test_censoring_and_forced_cells():
    assert grid.first_up_crossing([1, 4, 16], [0.2, 0.3, 0.4]) == (0.0, 1.0)
    assert grid.first_up_crossing([1, 4, 16], [-0.2, -0.3, -0.4]) == (16.0, inf)
    assert grid.first_up_crossing([1, 4, 16], [-0.2, inf, inf]) == (1.0, 4.0)        # scan OOM at 4
    assert grid.first_up_crossing([1, 4, 16, 64], [-0.2, nan, 0.3, 0.4]) == (1.0, 16.0)  # gap
    assert grid.first_up_crossing([1, 4, 16], [-inf, -inf, 0.5]) == (4.0, 16.0)


def test_only_downward_change_is_not_a_crossing():
    low, high = grid.first_up_crossing([1, 4, 16], [0.3, -0.2, -0.4])
    assert np.isnan(low) and np.isnan(high)


def test_band_and_step():
    Bs = [1, 2, 4, 8, 16]
    calls = {1: "scan_faster", 2: "equivalent", 4: "equivalent", 8: "serial_faster", 16: "serial_faster"}
    point = grid.first_up_crossing(Bs, [-0.3, -0.01, 0.02, 0.4, 0.6])
    assert grid.equivalence_band(Bs, point, calls) == [2, 4]
    assert grid.bracket_step_ok(Bs, point)
    assert not grid.bracket_step_ok([1, 4, 16], (1.5, 1.5))
    assert not grid.bracket_step_ok([1, 4, 16], (0.0, 1.0))

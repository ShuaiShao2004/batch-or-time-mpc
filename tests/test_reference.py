from pathlib import Path

import numpy as np
import pytest

from batch_or_time_mpc.lq import (
    ERROR_LIMIT, LQProblem, canonicalize, dense_reference, load, objective, save, verify,
)
from batch_or_time_mpc.reference import kkt_residual, structured_reference
from batch_or_time_mpc.synthetic import synthetic_problem

DATA = Path(__file__).parent / "data"


def fixtures():
    go2, _ = load(DATA / "go2-0000.npz")
    quad, _ = load(DATA / "quadcopter-n10.npz")
    synthetic, _ = synthetic_problem(n=6, horizon=7, seed=3)
    return {"go2": go2, "quadcopter": quad, "synthetic": synthetic}


@pytest.fixture(scope="module")
def problems():
    return fixtures()


def test_save_load_roundtrip(tmp_path, problems):
    path = tmp_path / "case.npz"
    save(path, problems["synthetic"], {"kind": "test"})
    loaded, metadata = load(path)
    assert metadata == {"kind": "test"}
    for a, b in zip(loaded, problems["synthetic"], strict=True):
        np.testing.assert_array_equal(a, b)


def test_canonicalize_keeps_objective(problems):
    p = problems["go2"]
    x, u = dense_reference(p)
    assert objective(canonicalize(p), x, u) == pytest.approx(objective(p, x, u), rel=1e-12)


@pytest.mark.parametrize("name", ["go2", "quadcopter", "synthetic"])
def test_structured_matches_dense(problems, name):
    p = problems[name]
    x_dense, u_dense = dense_reference(p)
    x, u, lam, info = structured_reference(p)
    check = verify(p, x, u, (x_dense, u_dense))
    assert check["passed"]
    assert check["scaled_state_error"] < 1e-9
    assert check["scaled_control_error"] < 1e-8
    rx, ru, rc = kkt_residual(canonicalize(p), x, u, lam)
    scale = max(np.abs(a).max() for a in canonicalize(p))
    assert max(np.abs(r).max() for r in (rx, ru, rc)) < 1e-10 * scale
    assert info["residual_inf_norms"][-1] <= info["residual_inf_norms"][0]


def test_verify_detects_small_component_error(problems):
    p = problems["go2"]
    x, u, _, _ = structured_reference(p)
    magnitude = np.abs(x).max(axis=0)
    candidates = np.flatnonzero((magnitude > 2e-3 * magnitude.max()) & (magnitude < 1e-2 * magnitude.max()))
    assert candidates.size, "fixture should mix large and small state components"
    small = int(candidates[0])
    wrong = x.copy()
    wrong[:, small] += 0.5 * magnitude[small]
    check = verify(p, wrong, u, (x, u))
    assert not check["passed"]
    assert check["relative_state_error"] < ERROR_LIMIT  # the global scale would miss it


def test_verify_rejects_non_finite(problems):
    p = problems["synthetic"]
    x, u, _, _ = structured_reference(p)
    u = u.copy()
    u[2, 0] = np.nan
    assert verify(p, x, u, (x, u))["failed_checks"] == ["non_finite_solution"]


def test_synthetic_is_seeded():
    a, _ = synthetic_problem(n=8, horizon=5, seed=11)
    b, _ = synthetic_problem(n=8, horizon=5, seed=11)
    c, _ = synthetic_problem(n=8, horizon=5, seed=12)
    assert all(np.array_equal(x, y) for x, y in zip(a, b, strict=True))
    assert not np.array_equal(a.A, c.A)
    assert all(np.all(np.linalg.eigvalsh(q) > 0) for q in a.Q)

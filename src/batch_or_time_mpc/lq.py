"""Single-instance time-varying LQ data and a dense CPU reference."""

import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import NamedTuple

import numpy as np
from scipy.linalg import solve


class LQProblem(NamedTuple):
    Q: np.ndarray
    q: np.ndarray
    R: np.ndarray
    r: np.ndarray
    M: np.ndarray
    A: np.ndarray
    B: np.ndarray
    c: np.ndarray


def save(path: Path, problem: LQProblem, metadata: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            np.savez_compressed(stream, **problem._asdict(), metadata=json.dumps(metadata))
            stream.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def load(path: Path) -> tuple[LQProblem, dict]:
    with np.load(path, allow_pickle=False) as archive:
        problem = LQProblem(*(archive[key] for key in LQProblem._fields))
        metadata = json.loads(archive["metadata"].item())
    horizon, n, m = problem.B.shape
    shapes = (
        (horizon + 1, n, n), (horizon + 1, n), (horizon, m, m), (horizon, m),
        (horizon, n, m), (horizon, n, n), (horizon, n, m), (horizon + 1, n),
    )
    for key, array, shape in zip(LQProblem._fields, problem, shapes, strict=True):
        if array.shape != shape or not np.isfinite(array).all():
            raise ValueError(f"{path}: invalid {key}; expected finite data of shape {shape}")
    return problem, metadata


def dense_reference(problem: LQProblem) -> tuple[np.ndarray, np.ndarray]:
    """Solve the equality-constrained KKT system in CPU float64."""
    horizon, n, m = problem.B.shape
    state_size = (horizon + 1) * n
    size = state_size + horizon * m
    hessian = np.zeros((size, size), dtype=np.float64)
    constraints = np.zeros((state_size, size), dtype=np.float64)
    identity = np.eye(n)
    initial = slice(0, n)
    constraints[initial, initial] = identity
    terminal = slice(horizon * n, state_size)
    hessian[terminal, terminal] = problem.Q[-1]

    for step in range(horizon):
        state = slice(step * n, (step + 1) * n)
        next_state = slice((step + 1) * n, (step + 2) * n)
        control = slice(state_size + step * m, state_size + (step + 1) * m)
        hessian[state, state] = problem.Q[step]
        hessian[control, control] = problem.R[step]
        hessian[state, control] = problem.M[step]
        hessian[control, state] = problem.M[step].T
        constraints[next_state, state] = -problem.A[step]
        constraints[next_state, control] = -problem.B[step]
        constraints[next_state, next_state] = identity

    hessian = (hessian + hessian.T) * 0.5
    system = np.block([
        [hessian, constraints.T],
        [constraints, np.zeros((state_size, state_size))],
    ])
    rhs = np.concatenate((-problem.q.ravel(), -problem.r.ravel(), problem.c.ravel()))
    solution = solve(system, rhs.astype(np.float64), assume_a="sym")[:size]
    return solution[:state_size].reshape(horizon + 1, n), solution[state_size:].reshape(horizon, m)


def objective(problem, states, controls) -> float:
    states = np.asarray(states, dtype=np.float64)
    controls = np.asarray(controls, dtype=np.float64)
    return float(
        0.5 * np.einsum("ti,tij,tj->", states, problem.Q, states)
        + 0.5 * np.einsum("ti,tij,tj->", controls, problem.R, controls)
        + np.einsum("ti,tij,tj->", states[:-1], problem.M, controls)
        + np.sum(states * problem.q)
        + np.sum(controls * problem.r)
    )


def canonicalize(problem: LQProblem) -> LQProblem:
    """Replace Q and R by their symmetric parts.

    The objective depends only on the symmetric parts, so the optimum is unchanged. The exported
    Go2 matrices carry asymmetry near 1e-6 relative to their entries; Riccati solvers that assume
    symmetry lose about three digits in FP64 on the raw arrays.
    """
    return problem._replace(
        Q=0.5 * (problem.Q + np.swapaxes(problem.Q, -1, -2)),
        R=0.5 * (problem.R + np.swapaxes(problem.R, -1, -2)),
    )


# A solution passes when it is finite and its state and control trajectories are each within
# ERROR_LIMIT of the reference after scaling every component by its own magnitude:
#     max_{t,i} |x_ti - x*_ti| / max(max_t |x*_ti|, SCALE_FLOOR * max_{t,i} |x*_ti|).
# Per-component scaling matters because Go2 states mix contact forces near 100 with angles and
# velocities below 1e-3; scaling by the largest entry would let small components be wrong.
# The limit is the same for every precision and only separates wrong solutions from usable
# ones; the recorded errors report accuracy. Limits derived from machine epsilon are not used:
# the Go2 KKT systems have condition numbers near 1e12, so the FP32 forward-error bound exceeds
# one, and a KKT backward error needs multipliers that primal-only solvers do not return.
ERROR_LIMIT = 1e-2
SCALE_FLOOR = 1e-3


def scaled_error(actual, desired) -> float:
    """Largest componentwise error, each component scaled by its own magnitude over time."""
    actual = np.asarray(actual, dtype=np.float64)
    desired = np.asarray(desired, dtype=np.float64)
    magnitude = np.abs(desired).max(axis=0)
    scale = np.maximum(magnitude, SCALE_FLOOR * magnitude.max(initial=0.0))
    scale = np.maximum(scale, np.finfo(np.float64).tiny)
    return float((np.abs(actual - desired) / scale).max())


def verify(problem, states, controls, reference, dtype=None) -> dict:
    if not np.isfinite(states).all() or not np.isfinite(controls).all():
        return {"passed": False, "failed_checks": ["non_finite_solution"]}
    ref_states, ref_controls = reference[0], reference[1]
    states = np.asarray(states, dtype=np.float64)
    controls = np.asarray(controls, dtype=np.float64)
    predicted = (
        np.einsum("tij,tj->ti", problem.A, states[:-1])
        + np.einsum("tij,tj->ti", problem.B, controls)
        + problem.c[1:]
    )
    cost = objective(problem, states, controls)
    reference_cost = objective(problem, ref_states, ref_controls)
    relative = lambda error, scale: float(error / max(scale, np.finfo(np.float64).tiny))
    gates = {
        "scaled_state_error": scaled_error(states, ref_states),
        "scaled_control_error": scaled_error(controls, ref_controls),
    }
    failed_checks = [key for key, value in gates.items() if value > ERROR_LIMIT]
    return {
        "passed": not failed_checks,
        "failed_checks": failed_checks,
        **gates,
        "first_control_error": relative(
            np.abs(controls[0] - ref_controls[0]).max(), np.abs(ref_controls[0]).max()
        ),
        "relative_state_error": relative(np.abs(states - ref_states).max(), np.abs(ref_states).max()),
        "relative_control_error": relative(
            np.abs(controls - ref_controls).max(), np.abs(ref_controls).max()
        ),
        "relative_objective_error": relative(abs(cost - reference_cost), abs(reference_cost)),
        "objective_error": abs(cost - reference_cost),
        "max_state_error": float(np.max(np.abs(states - ref_states))),
        "max_control_error": float(np.max(np.abs(controls - ref_controls))),
        "max_dynamics_residual": float(np.max(np.abs(states[1:] - predicted))),
    }


def sparse_kkt(problem: LQProblem):
    """Sparse KKT matrix and right-hand side in the ordering used by `dense_reference`."""
    from scipy import sparse

    horizon, n, m = problem.B.shape
    p = LQProblem(*(np.asarray(array, dtype=np.float64) for array in problem))
    S = (horizon + 1) * n
    size = S + horizon * m
    rows, cols, vals = [], [], []

    def block(r0, c0, matrix):
        i, j = np.nonzero(matrix)
        rows.append(i + r0); cols.append(j + c0); vals.append(matrix[i, j])

    sym = lambda X: 0.5 * (X + X.T)
    identity = np.eye(n)
    for t in range(horizon + 1):
        block(t * n, t * n, sym(p.Q[t]))
    block(size, 0, identity); block(0, size, identity)
    for t in range(horizon):
        x, u, lam = t * n, S + t * m, size + (t + 1) * n
        block(u, u, sym(p.R[t])); block(x, u, p.M[t]); block(u, x, p.M[t].T)
        for r0, c0, matrix in ((lam, x, -p.A[t]), (lam, u, -p.B[t]), (lam, x + n, identity)):
            block(r0, c0, matrix); block(c0, r0, matrix.T)
    order = size + S
    K = sparse.csc_matrix(
        (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(order, order)
    )
    rhs = np.concatenate((-p.q.ravel(), -p.r.ravel(), p.c.ravel()))
    return K, rhs, S, size


def sparse_reference(problem: LQProblem, condition=False):
    """FP64 sparse LU solution of the KKT system with one step of iterative refinement.

    Returns (states, controls) and, with `condition`, also the 1-norm condition number estimate.
    """
    from scipy.sparse.linalg import LinearOperator, onenormest, splu

    horizon, n, m = problem.B.shape
    K, rhs, S, size = sparse_kkt(problem)
    lu = splu(K)
    z = lu.solve(rhs)
    z += lu.solve(rhs - K @ z)
    states, controls = z[:S].reshape(horizon + 1, n), z[S:size].reshape(horizon, m)
    if not condition:
        return states, controls
    inverse = LinearOperator(K.shape, matvec=lu.solve, rmatvec=lambda v: lu.solve(v, trans="T"),
                             dtype=np.float64)
    estimate = float(abs(K).sum(axis=0).max() * onenormest(inverse))
    return states, controls, estimate


def is_strictly_convex(problem: LQProblem) -> bool:
    """True when every Riccati matrix R_t + B_t' P_{t+1} B_t is positive definite (Cholesky in FP64).

    For an LQ problem this holds exactly when the problem is strictly convex in the controls.
    """
    p = LQProblem(*(np.asarray(a, dtype=np.float64) for a in problem))
    horizon = p.B.shape[0]
    P = 0.5 * (p.Q[horizon] + p.Q[horizon].T)
    for t in range(horizon - 1, -1, -1):
        A, B = p.A[t], p.B[t]
        G = p.R[t] + B.T @ P @ B
        try:
            L = np.linalg.cholesky(0.5 * (G + G.T))
        except np.linalg.LinAlgError:
            return False
        H = B.T @ P @ A + p.M[t].T
        K = -np.linalg.solve(L.T, np.linalg.solve(L, H))
        P = p.Q[t] + A.T @ P @ A + K.T @ H
        P = 0.5 * (P + P.T)
    return True

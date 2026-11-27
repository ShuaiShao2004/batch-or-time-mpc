"""Sparse CPU reference for equality-constrained LQ problems of any horizon.

The KKT system
    [H  C^T] [z]   [-g]
    [C   0 ] [l] = [ c]
uses the stacked primal z = (x_0..x_N, u_0..u_{N-1}), the gradient g = (q, r), and the
constraints x_0 = c_0 and x_{t+1} - A_t x_t - B_t u_t = c_{t+1}. It is factored once in FP64
with SuperLU; each refinement step evaluates the residual blockwise in extended precision
(numpy longdouble), so the refined solution is accurate beyond FP64 conditioning limits.
"""

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import splu

from .lq import LQProblem, canonicalize

EXTENDED = np.longdouble


def kkt_matrix(problem: LQProblem) -> sparse.csc_matrix:
    horizon, n, m = problem.B.shape
    states = (horizon + 1) * n
    primal = states + horizon * m
    rows, cols, vals = [], [], []

    def block(row, col, matrix):
        r, c = np.nonzero(matrix)
        rows.append(r + row)
        cols.append(c + col)
        vals.append(matrix[r, c])

    def pair(row, col, matrix):
        block(row, col, matrix)
        block(col, row, matrix.T)

    identity = np.eye(n)
    for t in range(horizon + 1):
        block(t * n, t * n, problem.Q[t])
    for t in range(horizon):
        block(states + t * m, states + t * m, problem.R[t])
        pair(t * n, states + t * m, problem.M[t])
    pair(primal, 0, identity)
    for t in range(horizon):
        row = primal + (t + 1) * n
        pair(row, t * n, -problem.A[t])
        pair(row, states + t * m, -problem.B[t])
        pair(row, (t + 1) * n, identity)
    size = primal + states
    return sparse.csc_matrix(
        (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(size, size)
    )


def kkt_rhs(problem: LQProblem) -> np.ndarray:
    return np.concatenate((-problem.q.ravel(), -problem.r.ravel(), problem.c.ravel()))


def kkt_residual(problem: LQProblem, states, controls, multipliers, dtype=EXTENDED):
    """Blockwise residual (stationarity_x, stationarity_u, constraints) of the KKT system."""
    p = LQProblem(*(np.asarray(a, dtype=dtype) for a in problem))
    x = np.asarray(states, dtype=dtype)
    u = np.asarray(controls, dtype=dtype)
    lam = np.asarray(multipliers, dtype=dtype)
    mv = lambda mat, vec: np.einsum("tij,tj->ti", mat, vec)
    mtv = lambda mat, vec: np.einsum("tji,tj->ti", mat, vec)
    hx = mv(p.Q, x)
    hx[:-1] += mv(p.M, u)
    hx += lam
    hx[:-1] -= mtv(p.A, lam[1:])
    hx += p.q
    hu = mv(p.R, u) + mtv(p.M, x[:-1]) - mtv(p.B, lam[1:]) + p.r
    cons = np.empty_like(x)
    cons[0] = x[0] - p.c[0]
    cons[1:] = x[1:] - mv(p.A, x[:-1]) - mv(p.B, u) - p.c[1:]
    return -hx, -hu, -cons


def structured_reference(problem: LQProblem, refinements: int = 3, canonical: bool = True):
    """Return (states, controls, multipliers, info) from sparse LU with extended refinement."""
    if canonical:
        problem = canonicalize(problem)
    problem = LQProblem(*(np.asarray(a, dtype=np.float64) for a in problem))
    horizon, n, m = problem.B.shape
    states_size = (horizon + 1) * n
    primal = states_size + horizon * m
    factor = splu(kkt_matrix(problem))
    solution = factor.solve(kkt_rhs(problem)).astype(EXTENDED)
    norms = []
    for _ in range(refinements + 1):
        x = solution[:states_size].reshape(horizon + 1, n)
        u = solution[states_size:primal].reshape(horizon, m)
        lam = solution[primal:].reshape(horizon + 1, n)
        rx, ru, rc = kkt_residual(problem, x, u, lam)
        residual = np.concatenate((rx.ravel(), ru.ravel(), rc.ravel()))
        norms.append(float(np.abs(residual).max()))
        if len(norms) > refinements:
            break
        solution = solution + factor.solve(residual.astype(np.float64)).astype(EXTENDED)
    x = np.asarray(solution[:states_size].reshape(horizon + 1, n), dtype=np.float64)
    u = np.asarray(solution[states_size:primal].reshape(horizon, m), dtype=np.float64)
    lam = np.asarray(solution[primal:].reshape(horizon + 1, n), dtype=np.float64)
    return x, u, lam, {"residual_inf_norms": norms}

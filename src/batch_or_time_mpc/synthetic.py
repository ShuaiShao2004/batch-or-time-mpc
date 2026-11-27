"""Seeded synthetic time-varying LQ problems with controllable conditioning.

Following the OSQP benchmark's random MPC family: a nominal A with spectral radius `rho`, small
time variation around it, random B, diagonal-plus-rotation Q and R with prescribed condition
numbers, and a terminal cost from the discrete algebraic Riccati equation. Q and R are positive
definite, so solvers that require definite stage Hessians apply.
"""

import numpy as np
from scipy.linalg import solve_discrete_are
from scipy.stats import ortho_group

from .lq import LQProblem


def _spd(rng, size, condition):
    eigenvalues = np.logspace(0, np.log10(condition), size)
    basis = ortho_group.rvs(size, random_state=rng) if size > 1 else np.ones((1, 1))
    return (basis * eigenvalues) @ basis.T


def synthetic_problem(
    n: int,
    horizon: int,
    seed: int,
    m: int | None = None,
    rho: float = 0.98,
    q_condition: float = 1e2,
    r_condition: float = 1e1,
    variation: float = 0.02,
) -> tuple[LQProblem, dict]:
    m = m if m is not None else -(-n // 3)
    rng = np.random.default_rng(seed)
    nominal = rng.normal(size=(n, n))
    nominal *= rho / np.abs(np.linalg.eigvals(nominal)).max()
    actuation = rng.normal(size=(n, m)) / np.sqrt(n)
    A = nominal + variation * rng.normal(size=(horizon, n, n)) / np.sqrt(n)
    B = actuation + variation * rng.normal(size=(horizon, n, m)) / np.sqrt(n)
    Q_stage = _spd(rng, n, q_condition)
    R_stage = _spd(rng, m, r_condition)
    terminal = solve_discrete_are(nominal, actuation, Q_stage, R_stage)
    terminal = 0.5 * (terminal + terminal.T)
    Q = np.concatenate((np.repeat(Q_stage[None], horizon, axis=0), terminal[None]))
    R = np.repeat(R_stage[None], horizon, axis=0)
    target = rng.normal(size=(horizon + 1, n))
    q = -np.einsum("tij,tj->ti", Q, target)
    r = 0.1 * rng.normal(size=(horizon, m))
    c = np.concatenate((rng.normal(size=(1, n)), 0.01 * rng.normal(size=(horizon, n))))
    problem = LQProblem(Q, q, R, r, np.zeros((horizon, n, m)), A, B, c)
    metadata = {
        "kind": "synthetic-lq", "n": n, "m": m, "N": horizon, "seed": seed, "rho": rho,
        "q_condition": q_condition, "r_condition": r_condition, "variation": variation,
    }
    return problem, metadata

"""Optional feasibility and inferred-dual stationarity probes outside the timing loop."""

import numpy as np

from .lq import LQProblem


def kkt_residual(problem: LQProblem, states, controls) -> dict:
    """Measure feasibility and stationarity in FP64 using the original input values."""
    Q, q, R, r, M, A, B, c = (np.asarray(array, dtype=np.float64) for array in problem)
    x = np.asarray(states, dtype=np.float64)
    u = np.asarray(controls, dtype=np.float64)
    Q = 0.5 * (Q + Q.swapaxes(-1, -2))
    R = 0.5 * (R + R.swapaxes(-1, -2))
    At = A.swapaxes(-1, -2)
    Bt = B.swapaxes(-1, -2)
    Mt = M.swapaxes(-1, -2)

    def matvec(matrix, vector):
        return np.einsum("tij,tj->ti", matrix, vector)

    def magnitude(matrix, vector):
        return matvec(abs(matrix), abs(vector))

    def residual_norm(residual, scale):
        if not np.isfinite(residual).all() or not np.isfinite(scale).all():
            return {"abs_inf": None, "scaled_inf": None}
        return {
            "abs_inf": float(np.max(abs(residual))),
            "scaled_inf": float(np.max(abs(residual) / np.maximum(scale, 1.0))),
        }

    # Recover the equality multipliers from the state stationarity equations.
    state_gradient = matvec(Q, x) + q
    state_gradient[:-1] += matvec(M, u)
    multipliers = np.empty_like(x)
    multipliers[-1] = -state_gradient[-1]
    for t in range(len(u) - 1, -1, -1):
        multipliers[t] = At[t] @ multipliers[t + 1] - state_gradient[t]

    feasible = x - c
    feasible[1:] -= matvec(A, x[:-1]) + matvec(B, u)
    feasible_scale = abs(x) + abs(c)
    feasible_scale[1:] += magnitude(A, x[:-1]) + magnitude(B, u)
    control_residual = matvec(R, u) + r + matvec(Mt, x[:-1]) - matvec(Bt, multipliers[1:])
    control_scale = magnitude(R, u) + abs(r) + magnitude(Mt, x[:-1]) + magnitude(Bt, multipliers[1:])
    return {
        "primal": residual_norm(feasible, feasible_scale),
        "control_stationarity": residual_norm(control_residual, control_scale),
    }

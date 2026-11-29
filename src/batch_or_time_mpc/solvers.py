"""Solver registry: single-problem `solve(problem) -> (X, U)` functions.

Every entry solves one LQProblem; the harness applies `jax.jit(jax.vmap(...))`. Precision follows
the input arrays. Upstream mpx code (jax_ocp_solvers) is imported, never edited; variants below
reuse its step functions and change only what their names say.
"""

import functools
import re
from collections.abc import Callable

import jax
import jax.numpy as jnp
from jax import lax

SOLVERS: dict[str, Callable[[], Callable]] = {}


def register(name: str):
    def wrap(factory):
        if name in SOLVERS:
            raise ValueError(f"duplicate solver {name}")
        SOLVERS[name] = factory
        return factory
    return wrap


SEGMENTED = re.compile(r"seg_(serial|scan|schur|schur_cr)_L(\d+)")


def _factory(name: str):
    """Fixed entries, plus the segmented family `seg_<mode>_L<length>` (member A, segmented.py)."""
    if name in SOLVERS:
        return SOLVERS[name]
    match = SEGMENTED.fullmatch(name)
    if match:
        return lambda: _segmented(match.group(1), int(match.group(2)))
    return None


def build(names=None) -> dict[str, Callable]:
    """Return {name: single-problem solve} for the requested registry entries."""
    names = list(SOLVERS) if names is None else list(names)
    unknown = sorted(name for name in names if _factory(name) is None)
    if unknown:
        raise KeyError(f"unknown solvers: {unknown}; known: {sorted(SOLVERS)} and seg_<mode>_L<length>")
    return {name: _factory(name)() for name in names}


def _segmented(mode: str, length: int):
    """Member A's segmented Riccati solver with segment length `length` (capped at N) and
    inter-segment mode `mode`; L = N is the plain serial Riccati recursion, L = 1 a full scan."""
    from . import segmented
    if mode not in segmented.MODES or length < 1:
        raise KeyError(f"bad segmented solver {mode} L={length}")
    return functools.partial(segmented._solve, L=length, mode=mode)


def _mpx():
    from jax_ocp_solvers import primal_tvlqr
    return primal_tvlqr


def _compose(backward, forward):
    """Single-problem solve from an mpx-style pair. `backward(Q, q, R, r, M, A, B, offsets)`
    returns (K, k, P, p); `forward(K, k, x0, A, B, offsets)` returns (X, U). The pair is kept on
    the function as `solve.pair`, so the closed loop can swap it into mpx's optimizer."""
    def solve(case):
        K, k, _, _ = backward(*case[:-1], case.c[1:])
        return forward(K, k, case.c[0], case.A, case.B, case.c[1:])
    solve.pair = (backward, forward)
    return solve


@register("mpx_serial")
def _mpx_serial():
    mpx = _mpx()
    return _compose(mpx.tvlqr, mpx.rollout)


@register("mpx_scan")
def _mpx_scan():
    mpx = _mpx()
    return _compose(mpx.tvlqr_gpu, mpx.rollout_gpu)


def _serial_unrolled(unroll: int):
    mpx = _mpx()

    def backward(Q, q, R, r, M, A, B, c):
        T, n = Q.shape[0] - 1, Q.shape[1]

        def step(carry, t):
            K, k, P, p = mpx.lqr_step(*carry, Q[t], q[t], R[t], r[t], M[t], A[t], B[t], c[t])
            return (P, p), (K, k, P, p)

        K, k, P, p = lax.scan(step, (Q[T], q[T]), jnp.arange(T), T, reverse=True, unroll=unroll)[1]
        return K, k, jnp.concatenate([P, Q[T][None]]), jnp.concatenate([p, q[T][None]])

    def forward(K, k, x0, A, B, c):
        def step(x, t):
            u = K[t] @ x + k[t]
            nxt = A[t] @ x + B[t] @ u + c[t]
            return nxt, (nxt, u)

        X, U = lax.scan(step, x0, jnp.arange(c.shape[0]), unroll=unroll)[1]
        return jnp.concatenate([x0[None], X]), U

    return _compose(backward, forward)


@register("serial_unroll4")
def _serial_unroll4():
    return _serial_unrolled(4)


@register("scan_solve")
def _scan_solve():
    """mpx's associative scan with each explicit inverse in the combine replaced by an LU
    factorization and a triangular solve:
        A_r (I + C_l P_r)^{-1} = solve((I + C_l P_r)^T, A_r^T)^T,
        A_l^T (I + P_r C_l)^{-1} = solve((I + P_r C_l)^T, A_l)^T.
    No symmetry is assumed; everything else follows mpx.tvlqr_gpu and mpx.rollout_gpu."""
    mpx = _mpx()

    def backward(Q, q, R, r, M, A, B, c):
        T, n = Q.shape[0] - 1, Q.shape[1]

        def combine(nxt, prev):
            def split(e):
                return e[:n], e[n], e[n + 1:2 * n + 1], e[2 * n + 1], e[-n:]

            A_l, c_l, C_l, p_l, P_l = split(prev)
            A_r, c_r, C_r, p_r, P_r = split(nxt)
            eye = jnp.eye(n, dtype=Q.dtype)
            lu_left = jax.scipy.linalg.lu_factor(eye + C_l @ P_r)
            lu_right = jax.scipy.linalg.lu_factor(eye + P_r @ C_l)
            left = jax.scipy.linalg.lu_solve(lu_left, A_r.T, trans=1).T
            right = jax.scipy.linalg.lu_solve(lu_right, A_l, trans=1).T
            A_new = left @ A_l
            c_new = left @ (c_l - C_l @ p_r) + c_r
            C_new = left @ C_l @ A_r.T + C_r
            p_new = right @ (p_r + P_r @ c_l) + p_l
            P_new = right @ P_r @ A_l + P_l
            return jnp.concatenate([A_new, c_new[None], C_new, p_new[None], P_new])

        steps = jnp.arange(T)
        Rinv = jax.vmap(lambda t: jax.scipy.linalg.cho_solve(
            jax.scipy.linalg.cho_factor(R[t]), jnp.eye(R.shape[1], dtype=R.dtype)))(steps)
        BRinv = jnp.einsum("tnm,tmk->tnk", B, Rinv)
        MRinv = jnp.einsum("tnm,tmk->tnk", M, Rinv)
        zeros_nn = jnp.zeros((1, n, n), Q.dtype)
        zeros_1n = jnp.zeros((1, 1, n), Q.dtype)
        elems = jnp.concatenate([
            jnp.concatenate([A - jnp.einsum("tnm,tkm->tnk", BRinv, M), zeros_nn]),
            jnp.concatenate([(c - jnp.einsum("tnm,tm->tn", BRinv, r))[:, None], zeros_1n]),
            jnp.concatenate([jnp.einsum("tnm,tkm->tnk", BRinv, B), zeros_nn]),
            q[:, None] - jnp.concatenate([jnp.einsum("tnm,tm->tn", MRinv, r)[:, None], zeros_1n]),
            Q - jnp.concatenate([jnp.einsum("tnm,tkm->tnk", MRinv, M), zeros_nn]),
        ], axis=1)
        result = lax.associative_scan(lambda a, b: jax.vmap(combine)(a, b), elems, reverse=True)
        P = result[:, -n:, :]
        p = result[:, 2 * n + 1, :]

        def gains(t):
            BtP = B[t].T @ P[t + 1]
            H = BtP @ A[t] + M[t].T
            h = B[t].T @ p[t + 1] + BtP @ c[t] + r[t]
            Kk = jax.scipy.linalg.solve(R[t] + BtP @ B[t], -jnp.hstack((H, h[:, None])))
            return Kk[:, :-1], Kk[:, -1]

        K, k = jax.vmap(gains)(steps)
        return K, k, P, p

    return _compose(backward, mpx.rollout_gpu)


def _regularized_lqr(parallel: bool):
    """joaospinto/regularized_lqr_jax (arXiv:2509.16370) with zero dual regularization, which
    makes its KKT system identical to ours: x_0 = c_0, x_{t+1} = A x_t + B u_t + c_{t+1}.
    Factorization and solve are both inside the timed function."""
    from regularized_lqr_jax import solver as rlqr
    from regularized_lqr_jax.types import FactorizationInputs, SolveInputs

    factor = rlqr.factor_parallel if parallel else rlqr.factor
    solve_rhs = rlqr.solve_parallel if parallel else rlqr.solve

    def solve(case):
        n = case.A.shape[-1]
        lhs = FactorizationInputs(A=case.A, B=case.B, Q=case.Q, M=case.M, R=case.R,
                                  Δ_L=jnp.zeros((case.Q.shape[0], n, n), case.Q.dtype))
        out = solve_rhs(lhs, factor(lhs), SolveInputs(q=case.q, r=case.r, c=case.c))
        return out.X, out.U

    return solve


@register("rlqr_serial")
def _rlqr_serial():
    return _regularized_lqr(parallel=False)


@register("rlqr_scan")
def _rlqr_scan():
    return _regularized_lqr(parallel=True)


@register("socu_dual")
def _socu_dual():
    """socu (PREDICT-EPFL, arXiv:2601.03754): GPU nested-dissection Cholesky of an SPD
    block-tridiagonal matrix, written in Warp. The LQ is converted to its dual Schur complement
        Psi = C H^{-1} C^T,  Psi lambda = -c - C H^{-1} g,  z = -H^{-1} (g + C^T lambda),
    which is SPD block-tridiagonal in the multipliers (n x n blocks) when every stage Hessian
    H_k = [[Q_k, M_k], [M_k^T, R_k]] and Q_N are positive definite. Conversion and recovery are
    inside the timed function. Only valid for workloads with definite stage Hessians."""
    from socu.jax import cholesky_factor_and_solve

    def solve(case):
        Q, q, R, r, M, A, B, c = case
        N, n, m = B.shape
        H = jnp.concatenate([jnp.concatenate([Q[:-1], M], axis=2),
                             jnp.concatenate([jnp.swapaxes(M, 1, 2), R], axis=2)], axis=1)
        eye = jnp.eye(n + m, dtype=Q.dtype)
        W = jax.vmap(lambda h: jax.scipy.linalg.cho_solve(jax.scipy.linalg.cho_factor(h), eye))(H)
        W_N = jax.scipy.linalg.cho_solve(jax.scipy.linalg.cho_factor(Q[-1]), jnp.eye(n, dtype=Q.dtype))
        G = jnp.concatenate([A, B], axis=2)                       # (N, n, n+m)
        GW = jnp.einsum("tij,tjk->tik", G, W)                     # (N, n, n+m)
        Wxx = jnp.concatenate([W[:, :n, :n], W_N[None]])          # (N+1, n, n)
        diag = Wxx.at[1:].add(jnp.einsum("tij,tkj->tik", GW, G))
        diag = 0.5 * (diag + jnp.swapaxes(diag, 1, 2))
        lower = -GW[:, :, :n]                                     # Psi[k+1, k]
        g = jnp.concatenate([q[:-1], r], axis=1)                  # (N, n+m)
        v = jnp.einsum("tij,tj->ti", W, g)
        v_N = W_N @ q[-1]
        Cv = jnp.concatenate([v[:, :n], v_N[None]]).at[1:].add(-jnp.einsum("tij,tj->ti", G, v))
        rhs = (-c - Cv)[..., None]
        lam = cholesky_factor_and_solve(diag, lower, rhs)[-1][..., 0]
        Ct_lam = jnp.concatenate([lam[:-1], jnp.zeros((N, m), Q.dtype)], axis=1) \
            - jnp.einsum("tji,tj->ti", G, lam[1:])
        z = -jnp.einsum("tij,tj->ti", W, g + Ct_lam)
        x_N = -W_N @ (q[-1] + lam[-1])
        return jnp.concatenate([z[:, :n], x_N[None]]), z[:, n:]

    return solve

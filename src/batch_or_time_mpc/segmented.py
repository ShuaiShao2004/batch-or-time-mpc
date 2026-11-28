"""Segmented Riccati solver for time-varying LQ problems with a configurable segment length.

The horizon of N steps is split into K = ceil(N / L) segments of L steps (padded with
cost-free identity steps when L does not divide N). With the cost

    sum_t 1/2 x_t' Q_t x_t + q_t' x_t + 1/2 u_t' R_t u_t + r_t' u_t + x_t' M_t u_t
          + 1/2 x_N' Q_N x_N + q_N' x_N,          x_{t+1} = A_t x_t + B_t u_t + c_{t+1},  x_0 = c_0,

the solve has four phases:

1. Segment summaries (parallel over segments, sequential within a segment). Each step is written
   as a conditional value function V(x, y) = 1/2 x'Jx + eta'x + max_l [l'(F x + b - y) - 1/2 l'C l]
   after eliminating the cross term (u = v - R^{-1} M' x). Folding the L step elements of a
   segment gives the conditional value function between its first and last state.
2. Boundary value functions (across segments). The segment summaries are composed with the
   terminal cost from the last segment backwards, either sequentially over the K segments
   ("serial") or with an associative scan of depth O(log K) ("scan").
3. Riccati recursion (parallel over segments, sequential within). Starting from the value
   function at its end, each segment runs the standard Riccati recursion with a Cholesky
   factorization of R + B'PB, which yields the feedback gains of every step.
4. Forward recovery. The closed-loop affine maps of each segment are composed (parallel over
   segments), the states at the segment boundaries are propagated across segments (serially
   or with an associative scan), and every segment then rolls out its own states and controls.

The modes "schur" and "schur_cr" replace phases 2 to 4 by a Schur-complement formulation. The
segment summaries define a block-tridiagonal linear system in the boundary states z_k and the
multipliers lambda_k of the segment end constraints (the reduced KKT system):

    z_{k+1} = F_k z_k + b_k - C_k lambda_k,    lambda_{k-1} = J_k z_k + eta_k + F_k' lambda_k,
    lambda_{K-1} = Q_N z_K + q_N,

solved with block LU elimination across segments ("schur", sequential over K) or with cyclic
reduction ("schur_cr", depth O(log K)). Given its start state z_k and the multiplier lambda_k,
which is the gradient of the cost-to-go at the segment end, every segment then solves its own
problem with the linear terminal cost lambda_k' x and rolls out its states independently.

With L = N there is one segment and the solver reduces to the standard Riccati recursion and
rollout; with L = 1 phases 2 and 4 are a parallel scan over all N steps. The combination of
conditional value functions uses linear solves with I + C J (LU), not explicit inverses.
"""

from functools import partial

import jax
import jax.numpy as jnp
from jax.scipy.linalg import cho_solve

from .lq import LQProblem

MODES = ("serial", "scan", "schur", "schur_cr")


def _t(x):
    return jnp.swapaxes(x, -1, -2)


def _sym(x):
    return 0.5 * (x + _t(x))


def _mv(a, v):
    return (a @ v[..., None])[..., 0]


def _combine(first, second):
    """Compose conditional value functions: `first` covers the earlier interval."""
    F1, b1, C1, eta1, J1 = first
    F2, b2, C2, eta2, J2 = second
    n = F1.shape[-1]
    eye = jnp.eye(n, dtype=F1.dtype)
    system = eye + C1 @ J2
    # system^{-1} [F1, C1 F2', b1 - C1 eta2]
    right = jnp.concatenate([F1, C1 @ _t(F2), (b1 - _mv(C1, eta2))[..., None]], axis=-1)
    solved = jnp.linalg.solve(system, right)
    F = F2 @ solved[..., :n]
    C = _sym(F2 @ solved[..., n:2 * n] + C2)
    b = _mv(F2, solved[..., -1]) + b2
    # system'^{-1} = (I + J2 C1)^{-1}; applied to [J2 F1, eta2 + J2 b1]
    left = jnp.concatenate([J2 @ F1, (eta2 + _mv(J2, b1))[..., None]], axis=-1)
    solved_t = jnp.linalg.solve(_t(system), left)
    J = _sym(_t(F1) @ solved_t[..., :n] + J1)
    eta = _mv(_t(F1), solved_t[..., -1]) + eta1
    return F, b, C, eta, J


def _to_value(element, P, p):
    """Value function at the start of `element` given the value function (P, p) at its end."""
    F, b, C, eta, J = element
    n = F.shape[-1]
    eye = jnp.eye(n, dtype=F.dtype)
    right = jnp.concatenate([P @ F, (p + _mv(P, b))[..., None]], axis=-1)
    solved = jnp.linalg.solve(eye + P @ C, right)
    return _sym(J + _t(F) @ solved[..., :n]), eta + _mv(_t(F), solved[..., -1])


def _pad(problem: LQProblem, steps: int) -> LQProblem:
    """Append cost-free identity steps before the terminal cost; the solution is unchanged."""
    if steps == 0:
        return problem
    Q, q, R, r, M, A, B, c = problem
    n, m = B.shape[-2:]
    dtype = A.dtype
    zeros = lambda *shape: jnp.zeros((steps, *shape), dtype)
    eye = lambda k: jnp.broadcast_to(jnp.eye(k, dtype=dtype), (steps, k, k))
    return LQProblem(
        jnp.concatenate([Q[:-1], zeros(n, n), Q[-1:]]), jnp.concatenate([q[:-1], zeros(n), q[-1:]]),
        jnp.concatenate([R, eye(m)]), jnp.concatenate([r, zeros(m)]),
        jnp.concatenate([M, zeros(n, m)]), jnp.concatenate([A, eye(n)]),
        jnp.concatenate([B, zeros(n, m)]), jnp.concatenate([c, zeros(n)]),
    )


def _riccati_step(carry, step, cholesky=True):
    P, p = carry
    Q, q, R, r, M, A, B, c = step
    Pc_p = _mv(P, c) + p
    PA, PB = P @ A, P @ B
    G = _sym(R + _t(B) @ PB)
    H = M + _t(A) @ PB
    rhs = jnp.concatenate([_t(H), (r + _mv(_t(B), Pc_p))[..., None]], axis=-1)
    gains = -(cho_solve((jnp.linalg.cholesky(G), True), rhs) if cholesky else jnp.linalg.solve(G, rhs))
    K, k = gains[..., :-1], gains[..., -1]
    P_new = _sym(Q + _t(A) @ PA + H @ K)
    p_new = q + _mv(_t(A), Pc_p) + _mv(H, k)
    return (P_new, p_new), (K, k)


def _thomas(lower, diag, upper, rhs):
    """Block LU elimination for lower_k y_{k-1} + diag_k y_k + upper_k y_{k+1} = rhs_k."""
    def forward(carry, row):
        D_prev, r_prev, U_prev = carry
        lower_k, D_k, U_k, r_k = row
        solved = jnp.linalg.solve(D_prev, jnp.concatenate([U_prev, r_prev[:, None]], axis=-1))
        D_new = D_k - lower_k @ solved[:, :-1]
        r_new = r_k - lower_k @ solved[:, -1]
        return (D_new, r_new, U_k), solved

    first = (diag[0], rhs[0], upper[0])
    (D_last, r_last, _), solved = jax.lax.scan(forward, first, (lower[1:], diag[1:], upper[1:], rhs[1:]))
    y_last = jnp.linalg.solve(D_last, r_last)

    def backward(y_next, solved_k):
        y = solved_k[:, -1] - solved_k[:, :-1] @ y_next
        return y, y

    _, ys = jax.lax.scan(backward, y_last, solved, reverse=True)
    return jnp.concatenate([ys, y_last[None]])


def _cyclic_reduction(lower, diag, upper, rhs):
    """Block cyclic reduction for the same system; the number of rows is padded to a power of 2."""
    size = diag.shape[0]
    if size == 1:
        return jnp.linalg.solve(diag, rhs[..., None])[..., 0]
    if size % 2:
        width = diag.shape[-1]
        eye = jnp.eye(width, dtype=diag.dtype)[None]
        zero = jnp.zeros((1, width, width), diag.dtype)
        lower, diag, upper = (jnp.concatenate([lower, zero]), jnp.concatenate([diag, eye]),
                              jnp.concatenate([upper, zero]))
        rhs = jnp.concatenate([rhs, jnp.zeros((1, width), rhs.dtype)])
        return _cyclic_reduction(lower, diag, upper, rhs)[:size]
    # Keep the odd rows; eliminate their even neighbours i - 1 and i + 1.
    odd = slice(1, None, 2)
    before = slice(0, None, 2)  # row i - 1 of every odd row i
    width = diag.shape[-1]
    nxt_diag = jnp.concatenate([diag[2::2], jnp.eye(width, dtype=diag.dtype)[None]])
    nxt_lower = jnp.concatenate([lower[2::2], jnp.zeros((1, width, width), diag.dtype)])
    nxt_upper = jnp.concatenate([upper[2::2], jnp.zeros((1, width, width), diag.dtype)])
    nxt_rhs = jnp.concatenate([rhs[2::2], jnp.zeros((1, width), rhs.dtype)])
    a = _t(jnp.linalg.solve(_t(diag[before]), _t(lower[odd])))       # lower_i D_{i-1}^{-1}
    c = _t(jnp.linalg.solve(_t(nxt_diag), _t(upper[odd])))           # upper_i D_{i+1}^{-1}
    reduced = (
        -a @ lower[before],
        diag[odd] - a @ upper[before] - c @ nxt_lower,
        -c @ nxt_upper,
        rhs[odd] - _mv(a, rhs[before]) - _mv(c, nxt_rhs),
    )
    y_odd = _cyclic_reduction(*reduced)
    y_prev = jnp.concatenate([jnp.zeros_like(y_odd[:1]), y_odd[:-1]])  # y_{i-1} for even i
    y_even = jnp.linalg.solve(
        diag[before], (rhs[before] - _mv(lower[before], y_prev) - _mv(upper[before], y_odd))[..., None])[..., 0]
    return jnp.stack([y_even, y_odd], axis=1).reshape(size, width)


def _summaries(steps: LQProblem):
    """Conditional value function of each segment (leading axis), folded from its steps."""
    n = steps.A.shape[-1]
    factor = jnp.linalg.cholesky(_sym(steps.R))
    solved = cho_solve((factor, True), jnp.concatenate(
        [_t(steps.M), _t(steps.B), steps.r[..., None]], axis=-1))
    RiM, RiB, Rir = solved[..., :n], solved[..., n:2 * n], solved[..., -1]
    elements = (
        steps.A - steps.B @ RiM, steps.c - _mv(steps.B, Rir), _sym(steps.B @ RiB),
        steps.q - _mv(steps.M, Rir), _sym(steps.Q - steps.M @ RiM),
    )

    def fold(segment):
        last = jax.tree.map(lambda a: a[-1], segment)
        rest = jax.tree.map(lambda a: a[:-1], segment)
        total, _ = jax.lax.scan(lambda acc, e: (_combine(e, acc), None), last, rest, reverse=True)
        return total

    return jax.vmap(fold)(elements)


def _solve_schur(steps: LQProblem, PN, pN, x0, horizon: int, cyclic: bool):
    segments, L = steps.A.shape[:2]
    n, m = steps.B.shape[-2:]
    dtype = x0.dtype
    F, b, C, eta, J = _summaries(steps)
    eye = jnp.broadcast_to(jnp.eye(n, dtype=dtype), (segments, n, n))
    zero = jnp.zeros((segments, n, n), dtype)
    J_k = jnp.concatenate([J[1:], PN[None]])
    eta_k = jnp.concatenate([eta[1:], pN[None]])
    F_next = jnp.concatenate([F[1:], jnp.zeros((1, n, n), dtype)])
    # Unknowns y_k = (z_k, lambda_{k-1}) for k = 1..K.
    block = lambda tl, tr, bl, br: jnp.concatenate(
        [jnp.concatenate([tl, tr], -1), jnp.concatenate([bl, br], -1)], -2)
    diag = block(eye, C, J_k, -eye)
    lower = block(-F, zero, zero, zero).at[0].set(0)
    upper = block(zero, zero, zero, _t(F_next))
    rhs = jnp.concatenate([b.at[0].add(_mv(F[0], x0)), -eta_k], -1)
    y = (_cyclic_reduction if cyclic else _thomas)(lower, diag, upper, rhs)
    z, lam = y[:, :n], y[:, n:]
    starts = jnp.concatenate([x0[None], z[:-1]])

    def segment(x, terminal_gradient, steps_k):
        # With a linear terminal cost, R + B'PB need not be positive definite inside the segment
        # (the cost-to-go of the full problem is not included), so the gains use an LU solve.
        _, (K, k) = jax.lax.scan(partial(_riccati_step, cholesky=False),
                                 (jnp.zeros((n, n), dtype), terminal_gradient), steps_k, reverse=True)

        def body(x, step):
            K_t, k_t, A_t, B_t, c_t = step
            u = _mv(K_t, x) + k_t
            return _mv(A_t, x) + _mv(B_t, u) + c_t, (x, u)

        _, (xs, us) = jax.lax.scan(body, x, (K, k, steps_k.A, steps_k.B, steps_k.c))
        return xs, us

    xs, us = jax.vmap(segment)(starts, lam, steps)
    states = jnp.concatenate([xs.reshape(-1, n), z[-1:]])[:horizon + 1]
    return states, us.reshape(-1, m)[:horizon]


def _solve(problem: LQProblem, L: int, mode: str):
    horizon, n, m = problem.B.shape
    L = min(L, horizon)
    segments = -(-horizon // L)
    problem = _pad(problem, segments * L - horizon)
    Q, q, R, r, M, A, B, c = problem
    x0 = c[0]
    split = lambda a: a.reshape(segments, L, *a.shape[1:])
    steps = LQProblem(*(split(a) for a in (Q[:-1], q[:-1], R, r, M, A, B, c[1:])))

    PN, pN = Q[-1], q[-1]
    if mode in ("schur", "schur_cr") and segments > 1:
        return _solve_schur(steps, PN, pN, x0, horizon, cyclic=mode == "schur_cr")

    # Phases 1 and 2: value functions at the end of every segment.
    if segments == 1:
        P_end, p_end = PN[None], pN[None]
    else:
        summaries = _summaries(LQProblem(*(a[1:] for a in steps)))  # segments 1 .. K-1
        if mode == "serial":
            def backward(carry, element):
                value = _to_value(element, *carry)
                return value, value

            _, (P_start, p_start) = jax.lax.scan(backward, (PN, pN), summaries, reverse=True)
        else:
            dtype = PN.dtype
            terminal = (jnp.zeros((1, n, n), dtype), jnp.zeros((1, n), dtype),
                        jnp.zeros((1, n, n), dtype), pN[None], PN[None])
            reversed_elements = jax.tree.map(
                lambda t, s: jnp.concatenate([t, s[::-1]]), terminal, summaries)
            scanned = jax.lax.associative_scan(lambda later_, earlier: _combine(earlier, later_),
                                               reversed_elements)
            P_start, p_start = scanned[4][1:][::-1], scanned[3][1:][::-1]
        P_end = jnp.concatenate([P_start, PN[None]])
        p_end = jnp.concatenate([p_start, pN[None]])

    # Phase 3: Riccati recursion inside every segment.
    def segment_riccati(P, p, segment):
        _, gains = jax.lax.scan(_riccati_step, (P, p), segment, reverse=True)
        return gains

    K, k = jax.vmap(segment_riccati)(P_end, p_end, steps)

    # Phase 4: states at segment starts, then rollout inside every segment.
    if segments == 1:
        # Plain rollout, as in the serial Riccati solver; the closed-loop matrices A + BK are not
        # needed when no affine maps have to be composed.
        def plain(x, step):
            A_t, B_t, c_t, K_t, k_t = step
            u = _mv(K_t, x) + k_t
            return _mv(A_t, x) + _mv(B_t, u) + c_t, (x, u)

        final, (xs, us) = jax.lax.scan(plain, x0, (steps.A[0], steps.B[0], steps.c[0], K[0], k[0]))
        return jnp.concatenate([xs, final[None]])[:horizon + 1], us[:horizon]

    Phi = steps.A + steps.B @ K
    phi = _mv(steps.B, k) + steps.c
    def compose(maps):
        def body(acc, step):
            G, g = acc
            S, s = step
            return (S @ G, _mv(S, g) + s), None

        identity = (jnp.eye(n, dtype=x0.dtype), jnp.zeros(n, x0.dtype))
        total, _ = jax.lax.scan(body, identity, maps)
        return total

    G, g = jax.vmap(compose)((Phi[:-1], phi[:-1]))  # segments 0 .. K-2
    if mode == "serial":
        def forward(x, segment_map):
            x_next = _mv(segment_map[0], x) + segment_map[1]
            return x_next, x_next

        _, later_starts = jax.lax.scan(forward, x0, (G, g))
    else:
        def chain(earlier, later_):
            return later_[0] @ earlier[0], _mv(later_[0], earlier[1]) + later_[1]

        G_all, g_all = jax.lax.associative_scan(chain, (G, g))
        later_starts = _mv(G_all, jnp.broadcast_to(x0, g_all.shape)) + g_all
    starts = jnp.concatenate([x0[None], later_starts])

    def rollout(x, segment):
        def body(x, step):
            Phi_t, phi_t, K_t, k_t = step
            return _mv(Phi_t, x) + phi_t, (x, _mv(K_t, x) + k_t)

        _, (xs, us) = jax.lax.scan(body, x, segment)
        return xs, us

    xs, us = jax.vmap(rollout)(starts, (Phi, phi, K, k))
    xs = xs.reshape(-1, n)
    final = _mv(Phi[-1, -1], xs[-1]) + phi[-1, -1]
    # Padded steps keep the state, so the state after step `horizon` is x_N either way.
    states = jnp.concatenate([xs, final[None]])[:horizon + 1]
    return states, us.reshape(-1, m)[:horizon]


def make_segmented(L: int, mode: str):
    """Batched solver returning (states, controls) for an LQProblem with a leading batch axis."""
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}")
    return jax.jit(jax.vmap(partial(_solve, L=L, mode=mode)))

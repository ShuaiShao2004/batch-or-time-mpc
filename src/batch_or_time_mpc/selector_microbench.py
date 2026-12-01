"""Measure isolated stages on the target device; raw samples remain in the profile."""

from functools import partial
from time import perf_counter_ns

import jax
from jax import lax
import jax.numpy as jnp
from jax.scipy.linalg import cho_factor, cho_solve, solve
import numpy as np

from . import segmented
from .cost_model import PROBES
from .lq import LQProblem


def _forward(K, k, x, A, B, c):
    u = K @ x + k
    return A @ x + B @ u + c, u


def _forward_four(x, steps):
    def step(x, inputs):
        x, u = _forward(*inputs[:2], x, *inputs[2:])
        return x, (x, u)

    return lax.scan(step, x, steps, unroll=4)


def _prepare(Q, q, R, r, M, A, B, c):
    inverse = cho_solve(cho_factor(R), jnp.eye(R.shape[0], dtype=R.dtype))
    bi, mi = B @ inverse, M @ inverse
    return A - bi @ M.T, c - bi @ r, bi @ B.T, q - mi @ r, Q - mi @ M.T


def _combine(left, right, use_solve=False):
    A, c, C, p, P = left
    A2, c2, C2, p2, P2 = right
    eye = jnp.eye(A.shape[0], dtype=A.dtype)
    fmat, gmat = eye + C @ P2, eye + P2 @ C
    if use_solve:
        f, g = solve(fmat.T, A2.T).T, solve(gmat.T, A).T
    else:
        f, g = A2 @ jnp.linalg.inv(fmat), A.T @ jnp.linalg.inv(gmat)
    return f @ A, f @ (c - C @ p2) + c2, f @ C @ A2.T + C2, g @ (p2 + P2 @ c) + p, g @ P2 @ A + P


def _gains(P, p, R, r, M, A, B, c):
    bt_p = B.T @ P
    gain = bt_p @ A + M.T
    offset = B.T @ p + bt_p @ c + r
    return solve(R + bt_p @ B, -jnp.concatenate((gain, offset[:, None]), axis=1))


def _map_prepare(K, k, A, B, c):
    return A + B @ K, c + B @ k


def _map_merge(F, f, G, g):
    return G @ F, G @ f + g


def _map_finish(F, f, x0, K, k, previous_x):
    return F @ x0 + f, K @ previous_x + k


def _segment_prepare(*fields):
    step = LQProblem(*(field[None, None] for field in fields))
    return segmented._summaries(step)


def _segment_rollout(F, f, K, k, x):
    return F @ x + f, K @ x + k


def _sample(functions, rng, warmups, repeats, rounds):
    samples = {name: [[] for _ in range(rounds)] for name in functions}
    for fn in functions.values():
        for _ in range(warmups):
            jax.block_until_ready(fn())
    for i in range(rounds):
        for _ in range(repeats):
            for name in rng.permutation(list(functions)).tolist():
                start = perf_counter_ns()
                jax.block_until_ready(functions[name]())
                samples[name][i].append((perf_counter_ns() - start) / 1e6)
    return {
        name: {"rounds_ms": rows, "median_ms": float(np.median(rows))}
        for name, rows in samples.items()
    }


def benchmark(n, m, widths, dtype, device, warmups, repeats, rounds, seed):
    from jax_ocp_solvers.primal_tvlqr import lqr_step

    rng = np.random.default_rng(seed)

    def put(array):
        return jax.block_until_ready(jax.device_put(array, device))

    def prepare(fn, *args, mapped=True):
        compiled = jax.jit(jax.vmap(fn) if mapped else fn).lower(*args).compile()
        return partial(compiled, *args)

    def backward_four(P, p, steps):
        def step(carry, inputs):
            K, k, P, p = lqr_step(*carry, *inputs)
            return (P, p), (K, k, P, p)

        return lax.scan(step, (P, p), steps, reverse=True, unroll=4)

    tiny = put(np.ones(1, dtype=dtype))
    overhead = _sample({
        "jit_identity": prepare(lambda x: x, tiny, mapped=False),
        "jit_add_one": prepare(lambda x: x + 1, tiny, mapped=False),
    }, rng, warmups, repeats, rounds)

    stages = []
    for width in widths:
        def normal(*shape):
            return rng.standard_normal(shape, dtype=dtype) * dtype.type(0.05)

        def array(*shape):
            return put(normal(width, *shape))

        def spd(size, *leading):
            matrix = normal(width, *leading, size, size)
            return put(matrix @ matrix.swapaxes(-1, -2) + np.eye(size, dtype=dtype))

        A, Q, P, C = array(n, n), spd(n), spd(n), spd(n)
        A2, P2, C2 = array(n, n), spd(n), spd(n)
        B, M, R, K = array(n, m), array(n, m), spd(m), array(m, n)
        x, c, c2, q, p, p2 = (array(n) for _ in range(6))
        k, r = array(m), array(m)
        left, right = (A, c, C, p, P), (A2, c2, C2, p2, P2)
        four_backward = (
            spd(n, 4), array(4, n), spd(m, 4), array(4, m), array(4, n, m),
            array(4, n, n), array(4, n, m), array(4, n),
        )
        four_forward = (array(4, m, n), array(4, m), *four_backward[-3:])
        functions = {
            "serial_backward": prepare(lqr_step, P, p, Q, q, R, r, M, A, B, c),
            "serial_forward": prepare(_forward, K, k, x, A, B, c),
            "unroll4_backward": prepare(backward_four, P, p, four_backward),
            "unroll4_forward": prepare(_forward_four, x, four_forward),
            "scan_prepare": prepare(_prepare, Q, q, R, r, M, A, B, c),
            "scan_backward": prepare(_combine, left, right),
            "scan_solve_backward": prepare(partial(_combine, use_solve=True), left, right),
            "scan_gains": prepare(_gains, P, p, R, r, M, A, B, c),
            "scan_forward_prepare": prepare(_map_prepare, K, k, A, B, c),
            "scan_forward_merge": prepare(_map_merge, A, c, A2, c2),
            "scan_forward_finish": prepare(_map_finish, A, c, x, K, k, q),
            "seg_prepare": prepare(_segment_prepare, Q, q, R, r, M, A, B, c),
            "seg_merge": prepare(segmented._combine, left, right),
            "seg_value": prepare(segmented._to_value, left, P2, p2),
            "seg_riccati": prepare(segmented._riccati_step, (P, p), (Q, q, R, r, M, A, B, c)),
            "seg_rollout": prepare(_segment_rollout, A, c, K, k, x),
        }
        assert tuple(functions) == PROBES
        stages.append({"width": width, "ops": _sample(functions, rng, warmups, repeats, rounds)})
        del functions
        print(f"{dtype.name} {n}x{m} width {width}: {len(PROBES)} stages", flush=True)
    return {"jax_call_overhead": overhead, "stages": stages}

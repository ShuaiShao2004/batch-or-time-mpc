"""Measure prepared LQ solvers with synchronized, interleaved timings."""

from time import perf_counter_ns
from typing import NamedTuple

import jax
import numpy as np

from .lq import LQProblem, verify


class Timing(NamedTuple):
    warmups: int
    rounds: int
    repeats: int
    seed: int


def make_solvers():
    from jax_ocp_solvers import primal_tvlqr as mpx

    def solver(backward, forward):
        def solve(case):
            K, k, _, _ = backward(*case[:-1], case.c[1:])
            return forward(K, k, case.c[0], case.A, case.B, case.c[1:])

        return jax.jit(jax.vmap(solve))

    return {
        "mpx_serial": solver(mpx.tvlqr, mpx.rollout),
        "mpx_scan": solver(mpx.tvlqr_gpu, mpx.rollout_gpu),
    }


def measure(problems, reference, solvers, device, dtype, timing: Timing) -> dict:
    """Measure complete primal solves. Invalid results retain checks without timings."""
    batch = LQProblem(*(np.stack(items) for items in zip(*problems, strict=True)))
    start = perf_counter_ns()
    device_data = jax.block_until_ready(jax.device_put(batch, device))
    input_transfer_ms = (perf_counter_ns() - start) / 1e6
    rng = np.random.default_rng(timing.seed)
    executions = {}
    results = {}
    for name in rng.permutation(list(solvers)).tolist():
        start = perf_counter_ns()
        executable = solvers[name].lower(device_data).compile()
        compile_ms = (perf_counter_ns() - start) / 1e6
        states, controls = jax.device_get(jax.block_until_ready(executable(device_data)))
        if states.dtype != np.dtype(dtype) or controls.dtype != np.dtype(dtype):
            raise TypeError(f"{name} returned {states.dtype} and {controls.dtype}, expected {dtype}")
        checks = [
            verify(case, x, u, expected, dtype)
            for case, x, u, expected in zip(problems, states, controls, reference, strict=True)
        ]
        verified = all(check["passed"] for check in checks)
        memory = executable.memory_analysis()
        results[name] = {
            "verified": verified,
            "compile_ms": compile_ms,
            "compiler_memory_bytes": {
                "arguments": memory.argument_size_in_bytes,
                "outputs": memory.output_size_in_bytes,
                "temporaries": memory.temp_size_in_bytes,
                "aliases": memory.alias_size_in_bytes,
            } if memory is not None else None,
            "checks": checks,
            "rounds_ms": [],
        }
        if verified:
            executions[name] = executable

    for executable in executions.values():
        for _ in range(timing.warmups):
            jax.block_until_ready(executable(device_data))

    orders = []
    for _ in range(timing.rounds):
        round_samples = {name: [] for name in executions}
        round_orders = []
        for _ in range(timing.repeats):
            order = rng.permutation(list(executions)).tolist()
            round_orders.append(order)
            for name in order:
                start = perf_counter_ns()
                jax.block_until_ready(executions[name](device_data))
                round_samples[name].append((perf_counter_ns() - start) / 1e6)
        orders.append(round_orders)
        for name, samples in round_samples.items():
            results[name]["rounds_ms"].append(samples)

    for name, result in results.items():
        samples = [value for group in result["rounds_ms"] for value in group]
        result["solve_ms"] = samples
        result["median_ms"] = float(np.median(samples)) if samples else None
        result["iqr_ms"] = float(np.percentile(samples, 75) - np.percentile(samples, 25)) if samples else None
        result["p95_ms"] = float(np.percentile(samples, 95)) if samples else None
        if samples:
            print(f"{name}: {result['median_ms']:.3f} ms median; {len(samples)} timings", flush=True)
        else:
            failed = sorted({key for check in result["checks"] for key in check["failed_checks"]})
            print(f"{name}: reference checks failed: {', '.join(failed)}", flush=True)

    return {"input_transfer_ms": input_transfer_ms, "measurement_order": orders, "solvers": results}

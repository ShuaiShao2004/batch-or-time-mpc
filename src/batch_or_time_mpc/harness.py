"""In-process interleaved timing of several solver variants on one batch block.

One process measures one (workload, N, precision, B block). For every B the batch is placed on the
device once; every variant is compiled ahead of time (no persistent cache), its optimized HLO is
hashed, its first result is verified, and then all variants are timed in a fresh random order on
every repeat. Invalid solutions are timed too and labelled. Garbage collection is off inside the
timing loops. A null-op floor and a fixed canary kernel are timed at the start and end of the
process so drift and interference can be detected.
"""

import gc
import os
from time import perf_counter_ns, time
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from .lq import LQProblem, verify
from .telemetry import sha256_text

# Variant suffixes map to per-executable XLA options.
VARIANT_OPTIONS = {
    "nocmdbuf": {"xla_gpu_enable_command_buffer": ""},
}


class Protocol(NamedTuple):
    warmups: int = 5
    rounds: int = 3
    repeats: int = 20
    seed: int = 0
    spin_seconds: float = 1.0


def parse_variant(spec: str) -> tuple[str, dict]:
    name, *suffixes = spec.split("@")
    options = {}
    for suffix in suffixes:
        options.update(VARIANT_OPTIONS[suffix])
    return name, options


def _elapsed_ms(function, *args) -> float:
    start = perf_counter_ns()
    jax.block_until_ready(function(*args))
    return (perf_counter_ns() - start) / 1e6


_SPIN = {}


def spin(device, seconds: float) -> int:
    """Keep the GPU busy with a fixed matmul for `seconds` so clocks reach their loaded state.
    GPU clocks drop while the host compiles or verifies; timing right after that would include
    the ramp. Returns the number of kernels launched."""
    if seconds <= 0:
        return 0
    if device not in _SPIN:
        matrix = jax.device_put(jnp.ones((2048, 2048), jnp.float32), device)
        _SPIN[device] = (jax.jit(lambda a: a @ a).lower(matrix).compile(), matrix)
    kernel, matrix = _SPIN[device]
    end = perf_counter_ns() + int(seconds * 1e9)
    count = 0
    while perf_counter_ns() < end:
        jax.block_until_ready(kernel(matrix))
        count += 1
    return count


def calibration(device, repeats: int = 50, warm_seconds: float = 2.0) -> dict:
    """Null-op dispatch floor and a fixed FP32 matmul canary on `device`, after a warm spin."""
    scalar = jax.device_put(jnp.zeros((), jnp.float32), device)
    null = jax.jit(lambda x: x + 1).lower(scalar).compile()
    size = 64 if device.platform == "cpu" else 2048
    matrix = jax.device_put(jnp.ones((size, size), jnp.float32), device)
    canary = jax.jit(lambda a: a @ a).lower(matrix).compile()
    spin(device, warm_seconds)
    for _ in range(5):
        jax.block_until_ready(null(scalar))
        jax.block_until_ready(canary(matrix))
    gc.collect()
    gc.disable()
    try:
        floor = [_elapsed_ms(null, scalar) for _ in range(repeats)]
        work = [_elapsed_ms(canary, matrix) for _ in range(repeats)]
    finally:
        gc.enable()
    return {
        "time": time(),
        "null_ms": floor, "null_median_ms": float(np.median(floor)),
        "canary_ms": work, "canary_median_ms": float(np.median(work)),
    }


def _is_oom(error: Exception) -> bool:
    text = str(error)
    return "RESOURCE_EXHAUSTED" in text or "Out of memory" in text or "out of memory" in text


def stack(problems) -> LQProblem:
    return LQProblem(*(np.stack(items) for items in zip(*problems, strict=True)))


def check_summary(checks) -> dict:
    finite = [check for check in checks if "scaled_state_error" in check]
    worst = lambda key: max(check[key] for check in finite) if finite else None
    return {
        "passed": int(sum(check["passed"] for check in checks)),
        "total": len(checks),
        "non_finite": int(sum("non_finite_solution" in check["failed_checks"] for check in checks)),
        "max_scaled_state_error": worst("scaled_state_error"),
        "max_scaled_control_error": worst("scaled_control_error"),
        "max_first_control_error": worst("first_control_error"),
        "max_relative_objective_error": worst("relative_objective_error"),
        "max_dynamics_residual": worst("max_dynamics_residual"),
        "per_problem": [
            [check.get("scaled_state_error"), check.get("scaled_control_error"),
             check.get("first_control_error"), bool(check["passed"])]
            for check in checks
        ],
    }


def measure_batch(problems, references, solvers: dict, device, dtype, protocol: Protocol,
                  log=print, *, kkt_diagnostics=False) -> dict:
    """Compile, verify and interleave-time every variant in `solvers` ({spec: single-problem fn})."""
    rng = np.random.default_rng(protocol.seed)
    batch = stack(problems)
    record = {"B": len(problems), "seed": protocol.seed, "variants": {}}
    try:
        jax.block_until_ready(jax.device_put(batch, device))  # warm the transfer path
        start = perf_counter_ns()
        device_data = jax.block_until_ready(jax.device_put(batch, device))
        record["input_transfer_ms"] = (perf_counter_ns() - start) / 1e6
    except Exception as error:  # noqa: BLE001 - classify and record every failure
        if not _is_oom(error):
            raise
        record["status"] = "oom_input"
        for spec in solvers:
            record["variants"][spec] = {"status": "oom", "error": str(error)[:500]}
        return record

    executables = {}
    for spec in rng.permutation(list(solvers)).tolist():
        name, options = parse_variant(spec)
        entry = record["variants"].setdefault(spec, {"solver": name, "options": options})
        try:
            start = perf_counter_ns()
            lowered = jax.jit(jax.vmap(solvers[spec])).lower(device_data)
            executable = lowered.compile(compiler_options=options) if options else lowered.compile()
            entry["compile_ms"] = (perf_counter_ns() - start) / 1e6
            entry["hlo_sha256"] = sha256_text(executable.as_text())
            memory = executable.memory_analysis()
            entry["compiler_memory_bytes"] = None if memory is None else {
                "arguments": memory.argument_size_in_bytes,
                "outputs": memory.output_size_in_bytes,
                "temporaries": memory.temp_size_in_bytes,
                "aliases": memory.alias_size_in_bytes,
            }
        except Exception as error:  # noqa: BLE001
            entry.update(status="oom" if _is_oom(error) else "compile_fail", error=str(error)[:500])
            log(f"  {spec}: {entry['status']}")
            continue
        try:
            start = perf_counter_ns()
            states, controls = jax.device_get(jax.block_until_ready(executable(device_data)))
            entry["first_run_ms"] = (perf_counter_ns() - start) / 1e6
        except Exception as error:  # noqa: BLE001
            entry.update(status="oom" if _is_oom(error) else "run_fail", error=str(error)[:500])
            log(f"  {spec}: {entry['status']}")
            continue
        if states.dtype != np.dtype(dtype) or controls.dtype != np.dtype(dtype):
            raise TypeError(f"{spec} returned {states.dtype}/{controls.dtype}, expected {dtype}")
        checks = [verify(p, x, u, ref) for p, x, u, ref in zip(problems, states, controls, references, strict=True)]
        entry["checks"] = check_summary(checks)
        if kkt_diagnostics:
            from .selector_diagnostics import kkt_residual

            entry["kkt_diagnostics"] = [
                kkt_residual(p, x, u) if np.isfinite(x).all() and np.isfinite(u).all() else None
                for p, x, u in zip(problems, states, controls, strict=True)
            ]
        entry["status"] = "ok" if entry["checks"]["passed"] == len(checks) else "accuracy_fail"
        entry["rounds_ms"] = []
        executables[spec] = executable
        del states, controls

    record["spin_kernels"] = spin(device, protocol.spin_seconds) if executables else 0
    for executable in executables.values():
        for _ in range(protocol.warmups):
            jax.block_until_ready(executable(device_data))

    orders, round_times, round_loads, null_ms = [], [], [], []
    scalar = jax.device_put(jnp.zeros((), jnp.float32), device)
    null = jax.jit(lambda x: x + 1).lower(scalar).compile()
    jax.block_until_ready(null(scalar))
    gc.collect()
    gc.disable()
    try:
        for _ in range(protocol.rounds):
            samples = {spec: [] for spec in executables}
            round_times.append(time())
            round_loads.append(os.getloadavg()[0])
            for _ in range(protocol.repeats):
                order = rng.permutation(list(executables)).tolist()
                orders.append(order)
                for spec in order:
                    start = perf_counter_ns()
                    jax.block_until_ready(executables[spec](device_data))
                    samples[spec].append((perf_counter_ns() - start) / 1e6)
                start = perf_counter_ns()  # host dispatch floor, once per repeat
                jax.block_until_ready(null(scalar))
                null_ms.append((perf_counter_ns() - start) / 1e6)
            for spec, values in samples.items():
                record["variants"][spec]["rounds_ms"].append(values)
    finally:
        gc.enable()
    record["round_start_times"] = round_times
    record["round_loadavg_1min"] = round_loads
    record["null_ms"] = null_ms
    record["orders"] = orders
    for spec in executables:
        entry = record["variants"][spec]
        flat = np.concatenate(entry["rounds_ms"])
        entry["median_ms"] = float(np.median(flat))
        entry["iqr_ms"] = float(np.subtract(*np.percentile(flat, [75, 25])))
        log(f"  {spec}: {entry['median_ms']:.3f} ms; {entry['checks']['passed']}/{entry['checks']['total']} passed")
    del executables, device_data
    gc.collect()
    return record

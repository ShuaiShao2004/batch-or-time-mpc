"""Compile-only device memory estimates per (shape, precision, solver, B), optionally checked
against the measured peak of an actual run.

Compiling with abstract shapes allocates no batch, so every grid cell can be screened before
timing. The estimate is arguments + outputs + temporaries - aliases from XLA's memory analysis.
With --validate the batch is also run once with zero inputs and the allocator's peak is read.

Example:
    CUDA_VISIBLE_DEVICES=0 PYTHONPATH=data/upstream/jax_ocp_solvers .venv/bin/python \\
        scripts/memory_model.py --n 61 --m 12 --horizons 25,128 --batches 64,1024 \\
        --dtype float64 --solvers mpx_serial mpx_scan --out runs/memory/go2.jsonl
"""

import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--n", type=int, required=True)
    parser.add_argument("--m", type=int, required=True)
    parser.add_argument("--horizons", required=True)
    parser.add_argument("--batches", required=True)
    parser.add_argument("--dtype", choices=("float32", "float64"), required=True)
    parser.add_argument("--solvers", nargs="+", required=True)
    parser.add_argument("--validate", action="store_true", help="also run once and read the peak")
    parser.add_argument("--label", default="")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--skip-existing", action="store_true", help="skip rows already in --out")
    args = parser.parse_args()
    done = set()
    if args.skip_existing and args.out.exists():
        for line in args.out.read_text().splitlines():
            row = json.loads(line)
            done.add((row["n"], row["m"], row["N"], row["B"], row["dtype"], row["solver"]))

    import jax
    import jax.numpy as jnp
    import numpy as np
    jax.config.update("jax_enable_x64", args.dtype == "float64")
    jax.config.update("jax_default_matmul_precision", "highest")
    from batch_or_time_mpc import harness, solvers
    from batch_or_time_mpc.lq import LQProblem

    device = jax.devices("gpu")[0]
    dtype = np.dtype(args.dtype)
    registry = solvers.build({harness.parse_variant(s)[0] for s in args.solvers})
    args.out.parent.mkdir(parents=True, exist_ok=True)
    n, m = args.n, args.m
    with args.out.open("a") as stream:
        for N in map(int, args.horizons.split(",")):
            for B in map(int, args.batches.split(",")):
                shapes = ((B, N + 1, n, n), (B, N + 1, n), (B, N, m, m), (B, N, m),
                          (B, N, n, m), (B, N, n, n), (B, N, n, m), (B, N + 1, n))
                abstract = LQProblem(*(jax.ShapeDtypeStruct(s, dtype) for s in shapes))
                input_bytes = sum(int(np.prod(s)) for s in shapes) * dtype.itemsize
                for spec in args.solvers:
                    if (n, m, N, B, args.dtype, spec) in done:
                        continue
                    name, options = harness.parse_variant(spec)
                    row = {"label": args.label, "n": n, "m": m, "N": N, "B": B, "dtype": args.dtype,
                           "solver": spec, "input_bytes": input_bytes}
                    try:
                        lowered = jax.jit(jax.vmap(registry[name])).lower(abstract)
                        executable = lowered.compile(compiler_options=options) if options else lowered.compile()
                        mem = executable.memory_analysis()
                        row.update(arguments=mem.argument_size_in_bytes, outputs=mem.output_size_in_bytes,
                                   temporaries=mem.temp_size_in_bytes, aliases=mem.alias_size_in_bytes)
                        row["estimate_bytes"] = (mem.argument_size_in_bytes + mem.output_size_in_bytes
                                                 + mem.temp_size_in_bytes - mem.alias_size_in_bytes)
                        if args.validate:
                            eye = jnp.broadcast_to(jnp.eye(max(n, m), dtype=dtype), (1, 1, max(n, m), max(n, m)))
                            data = LQProblem(*(jnp.zeros(s, dtype) for s in shapes))
                            data = data._replace(Q=jnp.broadcast_to(eye[..., :n, :n], shapes[0]) + 0,
                                                 R=jnp.broadcast_to(eye[..., :m, :m], shapes[2]) + 0)
                            jax.block_until_ready(data)
                            device.memory_stats()  # touch
                            before = device.memory_stats()["bytes_in_use"]
                            jax.block_until_ready(executable(data))
                            stats = device.memory_stats()
                            row["measured_peak_bytes"] = stats["peak_bytes_in_use"]
                            row["bytes_in_use_before"] = before
                            del data
                        row["status"] = "ok"
                    except Exception as error:  # noqa: BLE001
                        text = str(error)
                        row["status"] = "oom" if "RESOURCE_EXHAUSTED" in text or "memory" in text.lower() else "error"
                        row["error"] = text[:300]
                    stream.write(json.dumps(row) + "\n")
                    stream.flush()
                    print(json.dumps({k: row.get(k) for k in ("N", "B", "dtype", "solver", "estimate_bytes",
                                                             "measured_peak_bytes", "status")}), flush=True)


if __name__ == "__main__":
    main()

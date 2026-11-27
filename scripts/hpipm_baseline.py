"""CPU reference point: HPIPM (BLASFEO, single thread) on the same LQ problems, FP64.

Each problem becomes an HPIPM OCP QP without inequality constraints. The initial state is
eliminated (nx[0] = 0): stage 0 keeps only u_0 with b_0 = A_0 x_0 + c_1 and r_0 + M_0^T x_0.
Only the C-level `solve` call is timed; data setup through the Python wrapper is excluded. The
classical Riccati recursion (ric_alg = 0) is used because Go2 stage Hessians are indefinite.

Example:
    LD_LIBRARY_PATH=data/upstream/hpipm-build/install/blasfeo/lib:data/upstream/hpipm-build/install/hpipm/lib \\
    PYTHONPATH=data/upstream/hpipm-build/hpipm-<rev>/interfaces/python/hpipm_python \\
    taskset -c 10 .venv/bin/python scripts/hpipm_baseline.py data/go2-n25 --count 64 --out runs/hpipm/go2-n25.json
"""

import argparse
import json
import os
from pathlib import Path
from time import perf_counter_ns

import numpy as np

from batch_or_time_mpc import workloads
from batch_or_time_mpc.lq import verify


def build_qp(problem, hp):
    Q, q, R, r, M, A, B, c = problem
    N, n, m = B.shape
    x0 = c[0]
    dim = hp.hpipm_ocp_qp_dim(N)
    for k in range(N + 1):  # the ctypes wrapper needs Python ints, one stage at a time
        dim.set("nx", 0 if k == 0 else int(n), k)
        dim.set("nu", int(m) if k < N else 0, k)
    qp = hp.hpipm_ocp_qp(dim)
    qp.set("B", B[0], 0)
    qp.set("b", A[0] @ x0 + c[1], 0)
    qp.set("R", R[0], 0)
    qp.set("r", r[0] + M[0].T @ x0, 0)
    for k in range(1, N):
        qp.set("A", A[k], k)
        qp.set("B", B[k], k)
        qp.set("b", c[k + 1], k)
        qp.set("Q", Q[k], k)
        qp.set("S", M[k].T, k)
        qp.set("R", R[k], k)
        qp.set("q", q[k], k)
        qp.set("r", r[k], k)
    qp.set("Q", Q[N], N)
    qp.set("q", q[N], N)
    return dim, qp


def set_ric_alg(arg, value: int) -> None:
    """The Python wrapper does not expose `ric_alg` (every mode defaults to the square-root
    Riccati, which needs definite Hessians); set it through the same C entry point."""
    from ctypes import POINTER, c_char_p, c_int, cast

    holder = np.zeros((1, 1), dtype=int)
    holder[0, 0] = value
    library = arg._hpipm_ocp_qp_solver_arg__hpipm
    library.d_ocp_qp_ipm_arg_set(c_char_p(b"ric_alg"), cast(holder.ctypes.data, POINTER(c_int)), arg.arg_struct)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("pool", type=Path)
    parser.add_argument("--count", type=int, default=64)
    parser.add_argument("--repeats", type=int, default=20)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    import hpipm_python as hp

    problems, metas = workloads.load_pool(args.pool)
    indices = workloads.batch_indices(len(problems), min(args.count, len(problems)), 20261127)
    references, _ = workloads.references(args.pool, problems, metas, "float64")
    rows = []
    for i in indices.tolist():
        problem = problems[i]
        N, n, m = problem.B.shape
        dim, qp = build_qp(problem, hp)
        sol = hp.hpipm_ocp_qp_sol(dim)
        arg = hp.hpipm_ocp_qp_solver_arg(dim, "speed")
        set_ric_alg(arg, 0)
        arg.set("iter_max", 30)
        solver = hp.hpipm_ocp_qp_solver(dim, arg)
        solver.solve(qp, sol)
        status, iterations = solver.get("status"), solver.get("iter")
        X = np.vstack([problem.c[0]] + [np.ravel(sol.get("x", k)) for k in range(1, N + 1)])
        U = np.vstack([np.ravel(sol.get("u", k)) for k in range(N)])
        check = verify(problem, X, U, references[i])
        times = []
        for _ in range(args.repeats):
            start = perf_counter_ns()
            solver.solve(qp, sol)
            times.append((perf_counter_ns() - start) / 1e6)
        rows.append({"index": i, "file": metas[i]["file"], "status": int(status), "iterations": int(iterations),
                     "passed": check["passed"], "scaled_state_error": check.get("scaled_state_error"),
                     "scaled_control_error": check.get("scaled_control_error"),
                     "median_ms": float(np.median(times)), "solve_ms": times})
    per_problem = np.array([row["median_ms"] for row in rows])
    report = {
        "kind": "hpipm", "pool": str(args.pool), "N": N, "n": n, "m": m, "count": len(rows),
        "cpu_affinity": sorted(os.sched_getaffinity(0)),
        "passed": sum(row["passed"] for row in rows),
        "median_ms_per_problem": float(np.median(per_problem)),
        "iterations": sorted({row["iterations"] for row in rows}),
        "rows": rows,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report) + "\n")
    print(json.dumps({k: report[k] for k in ("pool", "count", "passed", "median_ms_per_problem", "iterations")}))


if __name__ == "__main__":
    main()

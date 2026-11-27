"""Per-problem conditioning diagnostics for the FP32 accuracy study (plan P4), in CPU FP64.

For every problem of a pool:
  kkt_condition      1-norm condition estimate of the KKT matrix (sparse LU + Higham estimator)
  max_cond_G         largest condition number of G_t = R_t + B_t^T P_{t+1} B_t in the serial recursion
  min_eig_P          smallest eigenvalue of the value matrices P_t (negative: P lost definiteness)
  max_cond_combine   largest cond(I + C_t P_{t+1}) when each scan element is combined with the
                     exact suffix (the sequential limit of the associative scan's combines)
  max_cond_level1    largest cond(I + C_l P_r) over the first level of pairwise combines
The scan elements follow mpx.tvlqr_gpu: C_t = B_t R_t^{-1} B_t^T, P_t-element = Q_t - M_t R_t^{-1} M_t^T.

Example:
    .venv/bin/python scripts/accuracy_diagnostics.py data/go2-n25 data/go2-n128 --out runs/accuracy/diagnostics.jsonl
"""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.sparse.linalg import LinearOperator, onenormest, splu

from batch_or_time_mpc import workloads
from batch_or_time_mpc.reference import kkt_matrix


def kkt_condition(problem) -> float:
    K = kkt_matrix(problem).tocsc()
    lu = splu(K)
    size = K.shape[0]
    inverse = LinearOperator((size, size), matvec=lu.solve, rmatvec=lambda v: lu.solve(v, trans="T"),
                             dtype=np.float64)
    return float(onenormest(K) * onenormest(inverse))


def diagnostics(item):
    name, problem = item
    Q, q, R, r, M, A, B, c = problem
    N, n, m = B.shape
    P = Q[N]
    max_cond_G, min_eig_P, values = 0.0, float(np.linalg.eigvalsh(P).min()), [P]
    for t in reversed(range(N)):
        G = R[t] + B[t].T @ P @ B[t]
        max_cond_G = max(max_cond_G, float(np.linalg.cond(G)))
        H = M[t].T + B[t].T @ P @ A[t]
        K = -np.linalg.solve(G, H)
        P = Q[t] + A[t].T @ P @ A[t] + H.T @ K
        P = 0.5 * (P + P.T)
        min_eig_P = min(min_eig_P, float(np.linalg.eigvalsh(P).min()))
        values.append(P)
    values = values[::-1]  # values[t] = P_t
    Rinv = np.linalg.inv(R)
    C = np.einsum("tij,tjk,tlk->til", B, Rinv, B)
    Pel = np.concatenate([Q[:-1] - np.einsum("tij,tjk,tlk->til", M, Rinv, M), Q[-1:]])
    eye = np.eye(n)
    max_cond_combine = max(float(np.linalg.cond(eye + C[t] @ values[t + 1])) for t in range(N))
    max_cond_level1 = max(float(np.linalg.cond(eye + C[t] @ Pel[t + 1])) for t in range(0, N - 1, 2))
    return {"problem": name, "N": N, "n": n, "m": m, "kkt_condition": kkt_condition(problem),
            "max_cond_G": max_cond_G, "min_eig_P": min_eig_P,
            "max_cond_combine": max_cond_combine, "max_cond_level1": max_cond_level1}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("pools", type=Path, nargs="+")
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("a") as stream, ProcessPoolExecutor(args.workers) as executor:
        for pool in args.pools:
            problems, metas = workloads.load_pool(pool)
            items = [(f"{pool.name}/{meta['file']}", p) for p, meta in zip(problems, metas)]
            for row in executor.map(diagnostics, items, chunksize=4):
                row["pool"] = pool.name
                stream.write(json.dumps(row) + "\n")
            print(f"{pool.name}: {len(items)} problems", flush=True)


if __name__ == "__main__":
    main()

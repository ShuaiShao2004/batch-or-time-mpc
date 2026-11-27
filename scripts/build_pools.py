"""Build seeded LQ problem pools that need no simulation.

  synthetic:  random time-varying LQ (batch_or_time_mpc.synthetic), one scenario per seed.
  quadcopter: OSQP's linear quadcopter (12 states, 4 inputs) at any horizon, one scenario per
              random initial state around hover; costs and dynamics from the saved N=10 fixture.

Examples:
    .venv/bin/python scripts/build_pools.py synthetic data/syn-n16-N64 --n 16 --horizon 64 --count 64
    .venv/bin/python scripts/build_pools.py quadcopter data/quad-N64 --horizon 64 --count 64 \\
        --fixture data/quadcopter/osqp-n10.npz
"""

import argparse
import json
from pathlib import Path

import numpy as np

from batch_or_time_mpc.lq import LQProblem, load, save
from batch_or_time_mpc.synthetic import synthetic_problem


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("kind", choices=("synthetic", "quadcopter"))
    parser.add_argument("output", type=Path)
    parser.add_argument("--horizon", type=int, required=True)
    parser.add_argument("--count", type=int, default=64)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--n", type=int)
    parser.add_argument("--m", type=int)
    parser.add_argument("--rho", type=float, default=0.98)
    parser.add_argument("--q-condition", type=float, default=1e2)
    parser.add_argument("--r-condition", type=float, default=1e1)
    parser.add_argument("--fixture", type=Path, default=Path("data/quadcopter/osqp-n10.npz"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)

    for k in range(args.count):
        seed = args.seed + k
        if args.kind == "synthetic":
            if args.n is None:
                parser.error("synthetic pools need --n")
            problem, meta = synthetic_problem(args.n, args.horizon, seed, m=args.m, rho=args.rho,
                                              q_condition=args.q_condition, r_condition=args.r_condition)
            name = f"syn-n{args.n}-s{seed}"
        else:
            base, base_meta = load(args.fixture)
            N = args.horizon
            rng = np.random.default_rng(seed)
            x0 = rng.normal(0.0, 0.5, base.A.shape[1])
            problem = LQProblem(
                np.repeat(base.Q[:1], N + 1, axis=0), np.repeat(base.q[:1], N + 1, axis=0),
                np.repeat(base.R[:1], N, axis=0), np.repeat(base.r[:1], N, axis=0),
                np.repeat(base.M[:1], N, axis=0), np.repeat(base.A[:1], N, axis=0),
                np.repeat(base.B[:1], N, axis=0),
                np.vstack((x0, np.zeros((N, base.A.shape[1])))),
            )
            meta = {"kind": "osqp-quadcopter-lq", "N": N, "seed": seed, "x0_std": 0.5,
                    "fixture": str(args.fixture), "fixture_source": base_meta.get("source")}
            name = f"quad-s{seed}"
        save(args.output / f"{name}.npz", problem, {**meta, "scenario": name})
    (args.output / "manifest.json").write_text(json.dumps({"args": {
        k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}}, indent=1) + "\n")
    print(f"{args.output}: {args.count} {args.kind} problems, N={args.horizon}")


if __name__ == "__main__":
    main()

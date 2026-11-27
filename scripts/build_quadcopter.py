"""Build an equality-constrained LQ fixture from OSQP's versioned example."""

import argparse
import ast
import hashlib
from pathlib import Path
from textwrap import dedent

import numpy as np

from batch_or_time_mpc.lq import LQProblem, save


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--horizon", type=int, help="planning steps; defaults to the example's N")
    args = parser.parse_args()

    source = args.source.read_bytes()
    block = source.decode().split(".. code:: python", 1)[1].lstrip("\n").splitlines()
    code = []
    for line in block:
        if line and not line[0].isspace():
            break
        code.append(line)
    example = ast.parse(dedent("\n".join(code)))
    constants = {
        item.targets[0].id: item.value
        for item in example.body
        if isinstance(item, ast.Assign) and isinstance(item.targets[0], ast.Name)
    }
    dynamics = np.array(ast.literal_eval(constants["Ad"].args[0]))
    actuation = np.array(ast.literal_eval(constants["Bd"].args[0]))
    cost = np.diag(ast.literal_eval(constants["Q"].args[0]))
    reference = np.array(ast.literal_eval(constants["xr"].args[0]))
    initial = np.zeros(ast.literal_eval(constants["x0"].args[0]))
    control_cost = ast.literal_eval(constants["R"].left) * np.eye(actuation.shape[1])
    horizon = args.horizon or ast.literal_eval(constants["N"])
    n, m = actuation.shape

    problem = LQProblem(
        np.repeat(cost[None], horizon + 1, axis=0),
        np.repeat((-cost @ reference)[None], horizon + 1, axis=0),
        np.repeat(control_cost[None], horizon, axis=0),
        np.zeros((horizon, m)),
        np.zeros((horizon, n, m)),
        np.repeat(dynamics[None], horizon, axis=0),
        np.repeat(actuation[None], horizon, axis=0),
        np.vstack((initial, np.zeros((horizon, n)))),
    )
    save(args.output, problem, {
        "source": "https://github.com/osqp/osqp/blob/v1.0.0/docs/examples/mpc.rst",
        "source_sha256": hashlib.sha256(source).hexdigest(),
        "kind": "linear-quadcopter-equality-lq",
        "robot": "quadrotor",
        "N": horizon,
    })
    print(f"{args.output}: N={horizon}, n={n}, m={m}")


if __name__ == "__main__":
    main()

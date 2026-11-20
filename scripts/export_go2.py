"""Capture LQ inputs from mpx's Go2 forward-dynamics controller in MuJoCo."""

import argparse
import json
from pathlib import Path
from unittest.mock import patch

import jax
import jax.numpy as jnp
import mujoco
import numpy as np

from batch_or_time_mpc.lq import LQProblem, save
from mpx.config import config_go2 as config
from mpx.utils import mpc_wrapper, sim


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--steps", type=int, default=9)
    parser.add_argument("--forward-speed", type=float, default=0.2)
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("--steps must be positive")
    args.output.mkdir(parents=True, exist_ok=False)
    checkout = Path(config.__file__).resolve().parents[2]
    revisions = json.loads((checkout / "source-revisions.json").read_text())

    model_path = Path(config.model_path).with_name("scene_mjx.xml")
    model = mujoco.MjModel.from_xml_path(str(model_path))
    data = mujoco.MjData(model)
    model.opt.timestep = 1 / 200
    control_period = round(1 / (model.opt.timestep * config.mpc_frequency))
    frame_ids = sim.geom_ids(model, config.contact_frame)
    wrapper = mpc_wrapper.MPCWrapper(config, limited_memory=True)
    optimizers = mpc_wrapper.optimizers
    original_backward = optimizers.tvlqr
    original_forward = optimizers.rollout

    def feet():
        return jnp.asarray(sim.geom_positions(data, frame_ids))

    data.qpos[:] = np.concatenate((config.p0, config.quat0, config.q0))
    mujoco.mj_forward(model, data)
    carry = jax.jit(wrapper.reset)(wrapper.make_data(), data.qpos, data.qvel, feet())
    command = jnp.asarray([
        args.forward_speed, 0, 0, 0, 0, 0, config.robot_height,
    ], dtype=jnp.float32)
    state_dtype = carry.X0.dtype

    @jax.jit
    def solve_once(mpc_data, position, velocity, foot, contact):
        state = (
            wrapper.initial_state
            .at[wrapper.qpos_slice].set(position)
            .at[wrapper.qvel_slice].set(velocity)
            .at[wrapper.foot_slice].set(foot)
        )
        return wrapper.run(mpc_data, state, command, contact)

    # At this pinned call site, tvlqr receives the cost and dynamics arrays
    # and rollout receives the initial offset. Both run in one JAX trace.
    traced = []
    saved = 0
    step = 0

    def record(*arrays):
        nonlocal saved
        problem = LQProblem(*(np.asarray(array) for array in arrays))
        path = args.output / f"go2-{saved:04d}.npz"
        save(path, problem, {
            "kind": "go2-mujoco-forward-dynamics-lq",
            **revisions,
            "simulation_step": step,
            "capture_index": saved,
            "forward_speed_mps": args.forward_speed,
            "source_dtype": str(problem.A.dtype),
        })
        saved += 1

    def capture_backward(Q, q, R, r, M, A, B, offsets):
        traced[:] = (Q, q, R, r, M, A, B)
        return original_backward(Q, q, R, r, M, A, B, offsets)

    def capture_forward(K, k, initial, A, B, offsets):
        if len(traced) != 7:
            raise RuntimeError("mpx rollout did not follow a captured Riccati trace")
        jax.debug.callback(
            record, *traced, jnp.concatenate((initial[None], offsets)), ordered=True
        )
        traced.clear()
        return original_forward(K, k, initial, A, B, offsets)

    with patch.object(optimizers, "tvlqr", capture_backward), patch.object(
        optimizers, "rollout", capture_forward
    ):
        for step in range(args.steps):
            if step % control_period == 0:
                contact = jnp.asarray(sim.estimate_contacts(data, frame_ids))
                carry, control = solve_once(
                    carry,
                    jnp.asarray(data.qpos, dtype=state_dtype),
                    jnp.asarray(data.qvel, dtype=state_dtype),
                    feet(),
                    contact,
                )
                control.block_until_ready()
                jax.effects_barrier()
                if not np.isfinite(control).all():
                    raise RuntimeError(f"Non-finite control at simulation step {step}")
                data.ctrl[:] = np.asarray(control)
            mujoco.mj_step(model, data)

    if saved == 0:
        raise RuntimeError("No LQ subproblems captured")
    print(f"Exported {saved} Go2 LQ subproblems to {args.output}")


if __name__ == "__main__":
    main()

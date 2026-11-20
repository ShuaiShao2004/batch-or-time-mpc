"""Capture LQ inputs from mpx's Go2 forward-dynamics controller in MuJoCo."""

import argparse
import json
from pathlib import Path
import tomllib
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
    parser.add_argument("--plan", type=Path, help="TOML trajectory plan")
    args = parser.parse_args()
    if args.plan:
        plan = tomllib.loads(args.plan.read_text())
        simulation = plan["simulation"]
        steps = simulation["steps"]
        seeds = simulation["seeds"]
        joint_noise = simulation["joint_noise_rad"]
        scenarios = plan["scenarios"]
    else:
        steps, seeds, joint_noise = args.steps, [0], 0.0
        scenarios = [{"name": "straight", "forward_speed": args.forward_speed, "yaw_rate": 0.0}]
    if steps < 1 or not seeds or not scenarios:
        parser.error("the plan must specify positive steps, seeds, and scenarios")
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

    initial_position = np.concatenate((config.p0, config.quat0, config.q0))
    reset_controller = jax.jit(wrapper.reset)
    state_dtype = wrapper.initial_state.dtype

    @jax.jit
    def solve_once(mpc_data, position, velocity, foot, contact, command):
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
    trajectory = {}

    def record(*arrays):
        nonlocal saved
        problem = LQProblem(*(np.asarray(array) for array in arrays))
        path = args.output / f"go2-{saved:04d}.npz"
        save(path, problem, {
            "kind": "go2-mujoco-forward-dynamics-lq",
            **revisions,
            "simulation_step": step,
            "capture_index": saved,
            **trajectory,
            "base_height_m": float(data.qpos[2]),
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
        for seed in seeds:
            rng = np.random.default_rng(seed)
            perturbation = rng.normal(0, joint_noise, config.n_joints)
            for scenario in scenarios:
                name = scenario["name"]
                forward, yaw = scenario["forward_speed"], scenario["yaw_rate"]
                trajectory = {
                    "trajectory": f"{name}-seed{seed}",
                    "scenario": name,
                    "seed": seed,
                    "forward_speed_mps": forward,
                    "yaw_rate_rad_s": yaw,
                    "initial_joint_noise_rad": joint_noise,
                }
                mujoco.mj_resetData(model, data)
                data.qpos[:] = initial_position
                data.qpos[-config.n_joints:] += perturbation
                mujoco.mj_forward(model, data)
                carry = reset_controller(
                    wrapper.make_data(), data.qpos, data.qvel, feet()
                )
                command = jnp.asarray(
                    [forward, 0, 0, 0, 0, yaw, config.robot_height], dtype=state_dtype
                )
                first_capture = saved
                for step in range(steps):
                    if step % control_period == 0:
                        contact = jnp.asarray(sim.estimate_contacts(data, frame_ids))
                        carry, control = solve_once(
                            carry,
                            jnp.asarray(data.qpos, dtype=state_dtype),
                            jnp.asarray(data.qvel, dtype=state_dtype),
                            feet(),
                            contact,
                            command,
                        )
                        control.block_until_ready()
                        jax.effects_barrier()
                        if not np.isfinite(control).all():
                            raise RuntimeError(f"Non-finite control in {name} at step {step}")
                        data.ctrl[:] = np.asarray(control)
                    mujoco.mj_step(model, data)
                print(f"{name}, seed={seed}: exported {saved - first_capture} subproblems", flush=True)

    if saved == 0:
        raise RuntimeError("No LQ subproblems captured")
    print(f"Exported {saved} Go2 LQ subproblems to {args.output}")


if __name__ == "__main__":
    main()

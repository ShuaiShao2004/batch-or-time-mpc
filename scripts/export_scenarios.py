"""Export Go2 LQ subproblems from randomized closed-loop scenarios at a chosen MPC horizon.

A scenario is the independent unit: a seeded sequence of velocity commands that switch every
1.5-3.5 s (15% of segments stand still), an optional horizontal push, and small initial joint
noise. The mpx controller runs in MuJoCo at 200 Hz with MPC at 50 Hz. The LQ subproblem of one
MPC solve is saved every 0.5 s after a 1 s start-up phase, with a per-scenario random phase. A
scenario stops early if the robot falls (base below 0.15 m, |roll| or |pitch| above 0.8 rad, or
a non-finite command); the fall is recorded in the manifest.

Example:
    PYTHONPATH=data/upstream/mpx-source .venv/bin/python scripts/export_scenarios.py \\
        data/go2-n25 --horizon 25 --scenarios 40 --seed 1000
"""

import argparse
import json
import types
from functools import partial
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import jax
import jax.numpy as jnp
import mujoco
import numpy as np

from batch_or_time_mpc.lq import LQProblem, save


def horizon_config(base, horizon: int):
    """Clone an mpx config module with a different horizon; dt stays fixed."""
    import mpx.utils.mpc_utils as mpc_utils
    import mpx.utils.objectives as mpc_objectives

    config = types.SimpleNamespace(**{k: v for k, v in vars(base).items() if not k.startswith("__")})
    config.N = horizon
    config.cost = partial(mpc_objectives.quadruped_wb_obj, True, base.n_joints, base.n_contact,
                          base.n_contact, horizon)
    config.reference_generator = partial(
        mpc_utils.reference_generator, base.use_terrain_estimation, horizon, base.dt,
        base.n_joints, base.n_contact, foot0=base.p_legs0, q0=base.q0,
        clearence_speed=base.clearance_speed,
    )
    return config


def command_schedule(rng, duration: float):
    """Piecewise-constant (time, vx, vy, yaw_rate) segments covering `duration` seconds."""
    segments, t = [], 0.0
    while t < duration:
        if rng.random() < 0.15:
            vx = vy = yaw = 0.0
        else:
            vx, vy, yaw = rng.uniform(-0.2, 0.5), rng.uniform(-0.2, 0.2), rng.uniform(-0.5, 0.5)
        segments.append((round(t, 4), float(vx), float(vy), float(yaw)))
        t += rng.uniform(1.5, 3.5)
    return segments


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("output", type=Path)
    parser.add_argument("--horizon", type=int, required=True)
    parser.add_argument("--scenarios", type=int, default=40)
    parser.add_argument("--seed", type=int, default=1000, help="scenario k uses seed + k")
    parser.add_argument("--duration", type=float, default=10.0)
    parser.add_argument("--start", type=float, default=1.0, help="no samples before this time (s)")
    parser.add_argument("--every", type=float, default=0.5, help="sampling period (s)")
    parser.add_argument("--push-probability", type=float, default=0.5)
    parser.add_argument("--joint-noise", type=float, default=0.02)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)

    from mpx.config import config_go2
    from mpx.utils import mpc_wrapper, sim

    config = horizon_config(config_go2, args.horizon)
    checkout = Path(config_go2.__file__).resolve().parents[2]
    revisions = json.loads((checkout / "source-revisions.json").read_text())

    model = mujoco.MjModel.from_xml_path(str(Path(config.model_path).with_name("scene_mjx.xml")))
    data = mujoco.MjData(model)
    model.opt.timestep = 1 / 200
    control_period = round(1 / (model.opt.timestep * config.mpc_frequency))
    base_body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "base")
    base_body = base_body if base_body >= 0 else 1
    frame_ids = sim.geom_ids(model, config.contact_frame)
    wrapper = mpc_wrapper.MPCWrapper(config, limited_memory=True)
    optimizers = mpc_wrapper.optimizers
    original_backward, original_forward = optimizers.tvlqr, optimizers.rollout
    initial_position = np.concatenate((config.p0, config.quat0, config.q0))
    reset_controller = jax.jit(wrapper.reset)
    state_dtype = wrapper.initial_state.dtype

    @jax.jit
    def solve_once(mpc_data, position, velocity, foot, contact, command):
        state = (wrapper.initial_state.at[wrapper.qpos_slice].set(position)
                 .at[wrapper.qvel_slice].set(velocity).at[wrapper.foot_slice].set(foot))
        return wrapper.run(mpc_data, state, command, contact)

    traced, captured = [], []
    capture_now = False

    def record(*arrays):
        if capture_now:
            captured.append(LQProblem(*(np.asarray(array) for array in arrays)))

    def capture_backward(Q, q, R, r, M, A, B, offsets):
        traced[:] = (Q, q, R, r, M, A, B)
        return original_backward(Q, q, R, r, M, A, B, offsets)

    def capture_forward(K, k, initial, A, B, offsets):
        if len(traced) != 7:
            raise RuntimeError("mpx rollout did not follow a captured Riccati trace")
        jax.debug.callback(record, *traced, jnp.concatenate((initial[None], offsets)), ordered=True)
        traced.clear()
        return original_forward(K, k, initial, A, B, offsets)

    manifest = {"args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                "revisions": revisions, "N": args.horizon, "scenarios": []}
    saved = 0
    steps = int(round(args.duration / model.opt.timestep))
    with patch.object(optimizers, "tvlqr", capture_backward), patch.object(optimizers, "rollout", capture_forward):
        for k in range(args.scenarios):
            seed = args.seed + k
            rng = np.random.default_rng(seed)
            schedule = command_schedule(rng, args.duration)
            push = None
            if rng.random() < args.push_probability:
                angle = rng.uniform(0, 2 * np.pi)
                magnitude = rng.uniform(20, 50)
                push = {"time": float(rng.uniform(2.0, args.duration - 2.0)), "duration": 0.1,
                        "force": [float(magnitude * np.cos(angle)), float(magnitude * np.sin(angle)), 0.0]}
            phase = float(rng.uniform(0, args.every))
            sample_times = np.arange(args.start + phase, args.duration, args.every)
            sample_steps = {int(round(t / model.opt.timestep / control_period)) * control_period for t in sample_times}
            scenario_id = f"go2-s{seed}"
            mujoco.mj_resetData(model, data)
            data.qpos[:] = initial_position
            data.qpos[-config.n_joints:] += rng.normal(0, args.joint_noise, config.n_joints)
            mujoco.mj_forward(model, data)
            carry = reset_controller(wrapper.make_data(), data.qpos, data.qvel, jnp.asarray(sim.geom_positions(data, frame_ids)))
            info = {"scenario": scenario_id, "seed": seed, "commands": schedule, "push": push,
                    "phase_s": phase, "fell_at_s": None, "samples": 0}
            started = perf_counter()
            segment = 0
            for step in range(steps):
                t = step * model.opt.timestep
                while segment + 1 < len(schedule) and t >= schedule[segment + 1][0]:
                    segment += 1
                _, vx, vy, yaw = schedule[segment]
                data.xfrc_applied[base_body] = 0.0
                if push and push["time"] <= t < push["time"] + push["duration"]:
                    data.xfrc_applied[base_body, :3] = push["force"]
                if step % control_period == 0:
                    contact = jnp.asarray(sim.estimate_contacts(data, frame_ids))
                    command = jnp.asarray([vx, vy, 0, 0, 0, yaw, config.robot_height], dtype=state_dtype)
                    capture_now = step in sample_steps
                    carry, control = solve_once(
                        carry, jnp.asarray(data.qpos, dtype=state_dtype), jnp.asarray(data.qvel, dtype=state_dtype),
                        jnp.asarray(sim.geom_positions(data, frame_ids)), contact, command)
                    control.block_until_ready()
                    jax.effects_barrier()
                    capture_now = False
                    finite = np.isfinite(np.asarray(control)).all()
                    if finite:
                        data.ctrl[:] = np.asarray(control)
                    w, x, y, z = data.qpos[3:7]
                    roll = np.arctan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))
                    pitch = np.arcsin(np.clip(2 * (w * y - z * x), -1, 1))
                    if not finite or data.qpos[2] < 0.15 or abs(roll) > 0.8 or abs(pitch) > 0.8:
                        info["fell_at_s"] = round(t, 3)
                        captured.clear()
                        break
                    for problem in captured:
                        path = args.output / f"{scenario_id}-t{step:05d}.npz"
                        save(path, problem, {
                            "kind": "go2-mujoco-forward-dynamics-lq", **revisions, "N": args.horizon,
                            "scenario": scenario_id, "scenario_seed": seed, "simulation_step": step,
                            "time_s": round(t, 4), "command": [vx, vy, yaw], "push": push,
                            "base_height_m": float(data.qpos[2]), "source_dtype": str(problem.A.dtype),
                        })
                        saved += 1
                        info["samples"] += 1
                    captured.clear()
                mujoco.mj_step(model, data)
            info["wall_s"] = round(perf_counter() - started, 1)
            manifest["scenarios"].append(info)
            print(f"{scenario_id}: {info['samples']} samples, fell_at={info['fell_at_s']}, "
                  f"push={push is not None}, {info['wall_s']} s", flush=True)
    manifest["saved"] = saved
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    print(f"Exported {saved} problems from {args.scenarios} scenarios to {args.output}")


if __name__ == "__main__":
    main()

"""Export Unitree H1 humanoid (75 states, 19 torques) LQ subproblems from mpx's whole-body MPC.

Follows mpx's mjx_h1 example (500 Hz simulation, 50 Hz MPC, torque clip and joint damping) with
the scenario, push, sampling and fall rules of export_scenarios.py; commands are scaled to
walking speeds and the robot counts as fallen below 0.6 m base height. The config is re-executed
from its source with the horizon line replaced, so every horizon-dependent partial is rebuilt.

Example:
    PYTHONPATH=data/upstream/mpx-full .venv/bin/python scripts/export_h1.py \\
        data/h1-n25 --horizon 25 --scenarios 48 --seed 1000
"""

import argparse
import json
import re
import sys
import types
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import jax
import jax.numpy as jnp
import mujoco
import numpy as np

from batch_or_time_mpc.lq import LQProblem, save


def load_config(module_name: str, horizon: int):
    import importlib.util
    spec = importlib.util.find_spec(module_name)
    source = Path(spec.origin).read_text()
    source, count = re.subn(r"^N\s*=\s*\d+", f"N = {horizon}", source, flags=re.MULTILINE)
    if count != 1:
        raise RuntimeError(f"expected one horizon line in {spec.origin}")
    module = types.ModuleType(f"{module_name}_N{horizon}")
    module.__file__ = spec.origin
    exec(compile(source, spec.origin, "exec"), module.__dict__)
    return module


def command_schedule(rng, duration: float):
    segments, t = [], 0.0
    while t < duration:
        if rng.random() < 0.15:
            vx = vy = yaw = 0.0
        else:
            vx, vy, yaw = rng.uniform(-0.1, 0.4), rng.uniform(-0.1, 0.1), rng.uniform(-0.3, 0.3)
        segments.append((round(t, 4), float(vx), float(vy), float(yaw)))
        t += rng.uniform(1.5, 3.5)
    return segments


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("output", type=Path)
    parser.add_argument("--horizon", type=int, required=True)
    parser.add_argument("--scenarios", type=int, default=48)
    parser.add_argument("--seed", type=int, default=1000)
    parser.add_argument("--duration", type=float, default=10.0)
    parser.add_argument("--start", type=float, default=1.0)
    parser.add_argument("--every", type=float, default=0.5)
    parser.add_argument("--push-probability", type=float, default=0.5)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)

    config = load_config("mpx.config.config_h1", args.horizon)
    from mpx.utils import mpc_wrapper
    revisions = json.loads((Path(config.__file__).resolve().parents[2] / "source-revisions.json").read_text())
    model = mujoco.MjModel.from_xml_path(str(Path(config.model_path).with_name("mjx_scene_h1_walk.xml")))
    data = mujoco.MjData(model)
    model.opt.timestep = 1 / 500.0
    period = int(500.0 / config.mpc_frequency)
    pelvis = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "pelvis")
    pelvis = pelvis if pelvis >= 0 else 1

    optimizers = mpc_wrapper.optimizers
    original_backward, original_forward = optimizers.tvlqr, optimizers.rollout
    traced, captured = [], []
    capture_now = False

    def record(*arrays):
        if capture_now:
            captured.append(LQProblem(*(np.asarray(a) for a in arrays)))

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
                "revisions": revisions, "N": args.horizon, "robot": "unitree-h1", "scenarios": []}
    saved = 0
    steps = int(round(args.duration / model.opt.timestep))
    with patch.object(optimizers, "tvlqr", capture_backward), patch.object(optimizers, "rollout", capture_forward):
        mpc = mpc_wrapper.MPCWrapper(config, limited_memory=True)

        @jax.jit
        def solve_mpc(mpc_data, qpos, qvel, foot, command, contact):
            x0 = (mpc.initial_state.at[mpc.qpos_slice].set(qpos)
                  .at[mpc.qvel_slice].set(qvel).at[mpc.foot_slice].set(foot))
            return mpc.run(mpc_data, x0, command, contact)

        reset_mpc = jax.jit(mpc.reset)
        for k in range(args.scenarios):
            seed = args.seed + k
            rng = np.random.default_rng(seed)
            schedule = command_schedule(rng, args.duration)
            push = None
            if rng.random() < args.push_probability:
                angle, magnitude = rng.uniform(0, 2 * np.pi), rng.uniform(20, 60)
                push = {"time": float(rng.uniform(2.0, args.duration - 2.0)), "duration": 0.1,
                        "force": [float(magnitude * np.cos(angle)), float(magnitude * np.sin(angle)), 0.0]}
            phase = float(rng.uniform(0, args.every))
            sample_steps = {int(round(t / model.opt.timestep / period)) * period
                            for t in np.arange(args.start + phase, args.duration, args.every)}
            scenario_id = f"h1-s{seed}"
            mujoco.mj_resetData(model, data)
            data.qpos[:] = np.asarray(jnp.concatenate([config.p0, config.quat0, config.q0]))
            mujoco.mj_forward(model, data)
            foot = mpc.foot_positions(data.qpos.copy())
            mpc_data = reset_mpc(mpc.make_data(), data.qpos.copy(), data.qvel.copy(), foot)
            tau = np.zeros(config.n_joints)
            info = {"scenario": scenario_id, "seed": seed, "commands": schedule, "push": push,
                    "phase_s": phase, "fell_at_s": None, "samples": 0}
            started = perf_counter()
            segment = 0
            for step in range(steps):
                t = step * model.opt.timestep
                while segment + 1 < len(schedule) and t >= schedule[segment + 1][0]:
                    segment += 1
                _, vx, vy, yaw = schedule[segment]
                data.xfrc_applied[pelvis] = 0.0
                if push and push["time"] <= t < push["time"] + push["duration"]:
                    data.xfrc_applied[pelvis, :3] = push["force"]
                qpos, qvel = data.qpos.copy(), data.qvel.copy()
                if step % period == 0:
                    command = jnp.asarray([vx, vy, 0.0, 0.0, 0.0, yaw, config.robot_height])
                    capture_now = step in sample_steps
                    mpc_data, tau_new = solve_mpc(mpc_data, qpos, qvel, mpc.foot_positions(qpos),
                                                  command, jnp.zeros(config.n_contact))
                    tau_new.block_until_ready()
                    jax.effects_barrier()
                    capture_now = False
                    tau = np.clip(np.asarray(tau_new), config.min_torque, config.max_torque)
                    w, x, y, z = data.qpos[3:7]
                    roll = np.arctan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))
                    pitch = np.arcsin(np.clip(2 * (w * y - z * x), -1, 1))
                    if not np.isfinite(tau).all() or data.qpos[2] < 0.6 or abs(roll) > 0.8 or abs(pitch) > 0.8:
                        info["fell_at_s"] = round(t, 3)
                        captured.clear()
                        break
                    for problem in captured:
                        save(args.output / f"{scenario_id}-t{step:05d}.npz", problem, {
                            "kind": "unitree-h1-wb-lq", **revisions, "N": args.horizon, "scenario": scenario_id,
                            "scenario_seed": seed, "simulation_step": step, "time_s": round(t, 4),
                            "command": [vx, vy, yaw], "push": push, "base_height_m": float(data.qpos[2]),
                            "source_dtype": str(problem.A.dtype),
                        })
                        saved += 1
                        info["samples"] += 1
                    captured.clear()
                data.ctrl[:] = tau - 3.0 * qvel[6:6 + config.n_joints]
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

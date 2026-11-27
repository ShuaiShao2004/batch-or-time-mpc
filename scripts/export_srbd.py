"""Export SRBD (13 states, 12 ground-reaction-force inputs) LQ subproblems from mpx's Aliengo
single-rigid-body MPC with whole-body torque control in MuJoCo.

Scenarios, pushes, sampling and fall detection follow export_scenarios.py; MPC runs at 50 Hz
and the whole-body controller at 200 Hz, as in mpx's srbd_quad example. Needs the full pinned mpx
tree from fetch_sources.py.

Example:
    PYTHONPATH=data/upstream/mpx-full .venv/bin/python scripts/export_srbd.py \\
        data/srbd-n25 --horizon 25 --scenarios 48 --seed 1000
"""

import argparse
import json
import sys
import types
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import jax
import jax.numpy as jnp
import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from export_scenarios import command_schedule  # noqa: E402

from batch_or_time_mpc.lq import LQProblem, save  # noqa: E402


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

    import mpx.config.config_srbd as base
    import mpx.jax_ocp_solvers.jax_ocp_solvers.optimizers as optimizers
    import mpx.utils.mpc_wrapper_srbd as wrapper_module
    import mpx.utils.sim as sim

    config = types.SimpleNamespace(**{k: v for k, v in vars(base).items() if not k.startswith("__")})
    config.N = args.horizon
    revisions = json.loads((Path(base.__file__).resolve().parents[2] / "source-revisions.json").read_text())
    scene = Path(base.model_path).with_name("scene_flat.xml")
    model = mujoco.MjModel.from_xml_path(str(scene))
    data = mujoco.MjData(model)
    model.opt.timestep = 1.0 / float(config.whole_body_frequency)
    period = int(config.whole_body_frequency / config.mpc_frequency)
    contact_ids = sim.geom_ids(model, config.contact_frame)
    trunk = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "trunk")

    # mpx's SRBD wrapper calls optimizers.mpc with limited_memory=False, which uses the
    # associative-scan pair (tvlqr_gpu, rollout_gpu); both pairs are captured the same way.
    originals = {name: getattr(optimizers, name) for name in ("tvlqr", "rollout", "tvlqr_gpu", "rollout_gpu")}
    traced, captured = [], []
    capture_now = False

    def record(*arrays):
        if capture_now:
            arrays = [np.asarray(a) for a in arrays]
            if arrays[0].ndim == 4:  # batched over environments
                arrays = [a[0] for a in arrays]
            captured.append(LQProblem(*arrays))

    def capture_backward(name):
        def wrapped(Q, q, R, r, M, A, B, offsets):
            traced[:] = (Q, q, R, r, M, A, B)
            return originals[name](Q, q, R, r, M, A, B, offsets)
        return wrapped

    def capture_forward(name):
        def wrapped(K, k, initial, A, B, offsets, *rest):
            if len(traced) != 7:
                raise RuntimeError("mpx rollout did not follow a captured Riccati trace")
            jax.debug.callback(record, *traced, jnp.concatenate((initial[None], offsets)), ordered=True)
            traced.clear()
            return originals[name](K, k, initial, A, B, offsets, *rest)
        return wrapped

    def srbd_state(qpos, qvel):
        return jnp.concatenate([jnp.asarray(qpos[:3]), jnp.asarray(qpos[3:7]),
                                jnp.asarray(qvel[:3]), jnp.asarray(qvel[3:6])])

    manifest = {"args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                "revisions": revisions, "N": args.horizon, "robot": "aliengo-srbd", "scenarios": []}
    saved = 0
    steps = int(round(args.duration / model.opt.timestep))
    with patch.object(optimizers, "tvlqr", capture_backward("tvlqr")), \
            patch.object(optimizers, "rollout", capture_forward("rollout")), \
            patch.object(optimizers, "tvlqr_gpu", capture_backward("tvlqr_gpu")), \
            patch.object(optimizers, "rollout_gpu", capture_forward("rollout_gpu")):
        mpc = wrapper_module.BatchedMPCControllerWrapper(config, n_env=1)
        jax.config.update("jax_compilation_cache_dir", None)  # the wrapper enables a cache in cwd
        for k in range(args.scenarios):
            seed = args.seed + k
            rng = np.random.default_rng(seed)
            schedule = command_schedule(rng, args.duration)
            push = None
            if rng.random() < args.push_probability:
                angle, magnitude = rng.uniform(0, 2 * np.pi), rng.uniform(30, 80)
                push = {"time": float(rng.uniform(2.0, args.duration - 2.0)), "duration": 0.1,
                        "force": [float(magnitude * np.cos(angle)), float(magnitude * np.sin(angle)), 0.0]}
            phase = float(rng.uniform(0, args.every))
            sample_steps = {int(round(t / model.opt.timestep / period)) * period
                            for t in np.arange(args.start + phase, args.duration, args.every)}
            scenario_id = f"srbd-s{seed}"
            mujoco.mj_resetData(model, data)
            if model.nkey > 0:
                mujoco.mj_resetDataKeyframe(model, data, 0)
            else:
                data.qpos[:] = np.asarray(jnp.concatenate([config.p0, config.quat0, config.q0]))
            data.qvel[:] = 0.0
            mujoco.mj_forward(model, data)
            mpc.reset()
            info = {"scenario": scenario_id, "seed": seed, "commands": schedule, "push": push,
                    "phase_s": phase, "fell_at_s": None, "samples": 0}
            started = perf_counter()
            segment = 0
            for step in range(steps):
                t = step * model.opt.timestep
                while segment + 1 < len(schedule) and t >= schedule[segment + 1][0]:
                    segment += 1
                _, vx, vy, yaw = schedule[segment]
                data.xfrc_applied[trunk] = 0.0
                if push and push["time"] <= t < push["time"] + push["duration"]:
                    data.xfrc_applied[trunk, :3] = push["force"]
                qpos, qvel = data.qpos.copy(), data.qvel.copy()
                if step % period == 0:
                    foot = jnp.asarray(sim.geom_positions(data, contact_ids))
                    contact = jnp.asarray(sim.estimate_contacts(data, contact_ids))
                    command = jnp.asarray([vx, vy, 0.0, 0.0, 0.0, yaw, config.robot_height])
                    capture_now = step in sample_steps
                    mpc.run(srbd_state(qpos, qvel)[None], command[None], foot[None], contact[None])
                    jax.block_until_ready(mpc.grf)
                    jax.effects_barrier()
                    capture_now = False
                tau, _ = mpc.whole_body_run(jnp.asarray(qpos)[None], jnp.asarray(qvel)[None])
                tau = np.asarray(tau[0])
                w, x, y, z = data.qpos[3:7]
                roll = np.arctan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))
                pitch = np.arcsin(np.clip(2 * (w * y - z * x), -1, 1))
                if not np.isfinite(tau).all() or data.qpos[2] < 0.18 or abs(roll) > 0.8 or abs(pitch) > 0.8:
                    info["fell_at_s"] = round(t, 3)
                    captured.clear()
                    break
                for problem in captured:
                    save(args.output / f"{scenario_id}-t{step:05d}.npz", problem, {
                        "kind": "aliengo-srbd-lq", **revisions, "N": args.horizon, "scenario": scenario_id,
                        "scenario_seed": seed, "simulation_step": step, "time_s": round(t, 4),
                        "command": [vx, vy, yaw], "push": push, "base_height_m": float(data.qpos[2]),
                        "source_dtype": str(problem.A.dtype),
                    })
                    saved += 1
                    info["samples"] += 1
                captured.clear()
                data.ctrl[:] = tau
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

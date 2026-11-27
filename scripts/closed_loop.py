"""Go2 closed loop with interchangeable LQ backends (plan P6).

Three modes:
  record  Run the closed loop with mpx's own serial Riccati and save every MPC call's complete
          input (carry, measured state, command, contact) and its torque.
  replay  Feed the recorded inputs to every backend in one process, interleaved in random order
          per step, timing each full MPC update and comparing torques with the recording.
  closed  Run the real closed loop with one backend, either paced (50 Hz: compute latency
          delays when the new torque takes effect, overruns skip cycles) or free-running.

Backends are mpx-style (backward, forward) pairs from batch_or_time_mpc.solvers. mpx's
compute_search_direction is jitted at module level and looks the pair up at trace time, so each
backend is compiled ahead of time after clearing JAX's caches, and the optimized HLO hashes are
recorded to show the backends differ.

Example:
    PYTHONPATH=data/upstream/mpx-source:data/upstream/jax_ocp_solvers .venv/bin/python \\
        scripts/closed_loop.py record --episodes 30 --out runs/closed-loop/record
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path
from time import perf_counter, perf_counter_ns
from unittest.mock import patch

import jax
import jax.numpy as jnp
import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from export_scenarios import command_schedule, horizon_config  # noqa: E402


class Controller:
    """mpx Go2 MPC compiled ahead of time with one LQ backend."""

    def __init__(self, config, backend: str | None, example_inputs):
        from mpx.utils import mpc_wrapper
        from batch_or_time_mpc.solvers import build

        jax.clear_caches()
        optimizers = mpc_wrapper.optimizers
        patches = []
        if backend not in (None, "mpx_serial"):
            backward, forward = build([backend])[backend].pair
            patches = [patch.object(optimizers, "tvlqr", backward), patch.object(optimizers, "rollout", forward)]
        for item in patches:
            item.start()
        try:
            self.wrapper = mpc_wrapper.MPCWrapper(config, limited_memory=True)
            wrapper = self.wrapper

            def solve_once(mpc_data, position, velocity, foot, contact, command):
                state = (wrapper.initial_state.at[wrapper.qpos_slice].set(position)
                         .at[wrapper.qvel_slice].set(velocity).at[wrapper.foot_slice].set(foot))
                return wrapper.run(mpc_data, state, command, contact)

            carry = wrapper.make_data()
            self.reset = jax.jit(wrapper.reset).lower(carry, *example_inputs[:3]).compile()
            self.step = jax.jit(solve_once).lower(carry, *example_inputs).compile()
            self.hlo_sha256 = hashlib.sha256(self.step.as_text().encode()).hexdigest()
        finally:
            for item in patches:
                item.stop()
        self.backend = backend or "mpx_serial"


def make_sim(config):
    from mpx.utils import sim
    model = mujoco.MjModel.from_xml_path(str(Path(config.model_path).with_name("scene_mjx.xml")))
    model.opt.timestep = 1 / 200
    data = mujoco.MjData(model)
    frame_ids = sim.geom_ids(model, config.contact_frame)
    base = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "base")
    return model, data, frame_ids, base if base >= 0 else 1


def episode_setup(seed: int, duration: float, joint_noise: float, n_joints: int):
    rng = np.random.default_rng(seed)
    schedule = command_schedule(rng, duration)
    push = None
    if rng.random() < 0.5:
        angle, magnitude = rng.uniform(0, 2 * np.pi), rng.uniform(20, 50)
        push = {"time": float(rng.uniform(2.0, duration - 2.0)), "duration": 0.1,
                "force": [float(magnitude * np.cos(angle)), float(magnitude * np.sin(angle)), 0.0]}
    noise = rng.normal(0, joint_noise, n_joints)
    return schedule, push, noise


def attitude(qpos):
    w, x, y, z = qpos[3:7]
    roll = np.arctan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))
    pitch = np.arcsin(np.clip(2 * (w * y - z * x), -1, 1))
    yaw_rate_unused = None
    return roll, pitch


def run_episode(controller, config, seed, args, record=False, paced=False):
    """Simulate one episode. Returns metrics and, if `record`, the per-call inputs."""
    from mpx.utils import sim
    model, data, frame_ids, base = make_sim(config)
    period = round(1 / (model.opt.timestep * config.mpc_frequency))
    schedule, push, noise = episode_setup(seed, args.duration, 0.02, config.n_joints)
    mujoco.mj_resetData(model, data)
    data.qpos[:] = np.concatenate((config.p0, config.quat0, config.q0))
    data.qpos[-config.n_joints:] += noise
    mujoco.mj_forward(model, data)
    dtype = controller.wrapper.initial_state.dtype
    feet = lambda: jnp.asarray(sim.geom_positions(data, frame_ids), dtype=dtype)
    carry = controller.reset(controller.wrapper.make_data(), jnp.asarray(data.qpos, dtype),
                             jnp.asarray(data.qvel, dtype), feet())
    steps = int(round(args.duration / model.opt.timestep))
    tau = np.zeros(config.n_joints)
    pending = None              # (apply_at_step, torque) for paced latency emulation
    busy_until = -1             # paced: controller busy until this sim step
    latencies, misses20, misses10, errors = [], 0, 0, []
    recorded = []
    fell_at = None
    segment = 0
    for step in range(steps):
        t = step * model.opt.timestep
        while segment + 1 < len(schedule) and t >= schedule[segment + 1][0]:
            segment += 1
        _, vx, vy, yaw = schedule[segment]
        data.xfrc_applied[base] = 0.0
        if push and push["time"] <= t < push["time"] + push["duration"]:
            data.xfrc_applied[base, :3] = push["force"]
        if pending is not None and step >= pending[0]:
            tau = pending[1]
            pending = None
        if step % period == 0 and step >= busy_until:
            inputs = (jnp.asarray(data.qpos, dtype), jnp.asarray(data.qvel, dtype), feet(),
                      jnp.asarray(sim.estimate_contacts(data, frame_ids), dtype),
                      jnp.asarray([vx, vy, 0, 0, 0, yaw, config.robot_height], dtype))
            if record:
                leaves = [np.asarray(x) for x in jax.tree_util.tree_leaves(carry)]
            start = perf_counter_ns()
            carry, control = controller.step(carry, *inputs)
            control = np.asarray(jax.block_until_ready(control))
            latency = (perf_counter_ns() - start) / 1e6
            latencies.append(latency)
            misses20 += latency > 20.0
            misses10 += latency > 10.0
            if record:
                recorded.append({"carry": leaves, "inputs": [np.asarray(x) for x in inputs], "tau": control})
            if not np.isfinite(control).all():
                fell_at = round(t, 3)
                break
            if paced:
                delay = int(np.ceil(latency / (1000 * model.opt.timestep)))
                pending = (step + delay, control)
                busy_until = step + delay
            else:
                tau = control
        roll, pitch = attitude(data.qpos)
        if data.qpos[2] < 0.15 or abs(roll) > 0.8 or abs(pitch) > 0.8:
            fell_at = round(t, 3)
            break
        if step % period == 0 and t >= 1.0:
            # tracking error in the yaw frame: commanded vs measured base velocity
            w, x, y, z = data.qpos[3:7]
            heading = np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
            c, s = np.cos(heading), np.sin(heading)
            v_body = np.array([c * data.qvel[0] + s * data.qvel[1], -s * data.qvel[0] + c * data.qvel[1]])
            errors.append([v_body[0] - vx, v_body[1] - vy, data.qvel[5] - yaw,
                           data.qpos[2] - config.robot_height, roll, pitch])
        data.ctrl[:] = tau
        mujoco.mj_step(model, data)
    errors = np.asarray(errors) if errors else np.zeros((0, 6))
    rms = lambda column: float(np.sqrt(np.mean(errors[:, column] ** 2))) if len(errors) else None
    lat = np.asarray(latencies)
    metrics = {
        "seed": seed, "backend": controller.backend, "paced": paced, "fell_at_s": fell_at,
        "updates": len(lat), "latency_ms": {
            "p50": float(np.percentile(lat, 50)), "p90": float(np.percentile(lat, 90)),
            "p95": float(np.percentile(lat, 95)), "p99": float(np.percentile(lat, 99)),
            "max": float(lat.max()), "jitter_p99_minus_p50": float(np.percentile(lat, 99) - np.percentile(lat, 50)),
        } if len(lat) else None,
        "deadline_misses": {"20ms": int(misses20), "10ms": int(misses10)},
        "tracking_rms": {"vx": rms(0), "vy": rms(1), "yaw_rate": rms(2), "height": rms(3),
                         "roll": rms(4), "pitch": rms(5)},
        "push": push, "commands": schedule,
    }
    return metrics, recorded


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("mode", choices=("record", "replay", "closed"))
    parser.add_argument("--backends", nargs="+", default=["mpx_serial"])
    parser.add_argument("--episodes", type=int, default=30)
    parser.add_argument("--seed", type=int, default=5000)
    parser.add_argument("--duration", type=float, default=10.0)
    parser.add_argument("--horizon", type=int, default=25)
    parser.add_argument("--dtype", choices=("float32", "float64"), default="float32")
    parser.add_argument("--paced", action="store_true")
    parser.add_argument("--recordings", type=Path, help="replay: directory written by record")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    jax.config.update("jax_enable_x64", args.dtype == "float64")
    jax.config.update("jax_compilation_cache_dir", None)

    from mpx.config import config_go2
    config = horizon_config(config_go2, args.horizon)
    args.out.mkdir(parents=True, exist_ok=True)
    dtype = jnp.float64 if args.dtype == "float64" else jnp.float32
    nq, nv = 7 + config.n_joints, 6 + config.n_joints
    example = (jnp.zeros(nq, dtype), jnp.zeros(nv, dtype), jnp.zeros(3 * config.n_contact, dtype),
               jnp.zeros(config.n_contact, dtype), jnp.zeros(7, dtype))
    from batch_or_time_mpc.telemetry import environment
    manifest = environment({"argv": {k: str(v) for k, v in vars(args).items()}})

    if args.mode in ("record", "closed"):
        backend = args.backends[0] if args.mode == "closed" else "mpx_serial"
        controller = Controller(config, backend, example)
        manifest["hlo_sha256"] = {controller.backend: controller.hlo_sha256}
        rows = []
        for k in range(args.episodes):
            seed = args.seed + k
            metrics, recorded = run_episode(controller, config, seed, args,
                                            record=args.mode == "record", paced=args.paced)
            rows.append(metrics)
            if recorded:
                np.savez_compressed(
                    args.out / f"episode-{seed}.npz",
                    **{f"carry{i}": np.stack([r["carry"][i] for r in recorded]) for i in range(len(recorded[0]["carry"]))},
                    **{f"input{i}": np.stack([r["inputs"][i] for r in recorded]) for i in range(5)},
                    tau=np.stack([r["tau"] for r in recorded]))
            print(json.dumps({k2: metrics[k2] for k2 in ("seed", "backend", "fell_at_s", "updates")}
                             | {"p50": metrics["latency_ms"]["p50"], "p99": metrics["latency_ms"]["p99"]}), flush=True)
        (args.out / f"{args.mode}-{backend}{'-paced' if args.paced else ''}.json").write_text(
            json.dumps({"manifest": manifest, "episodes": rows}, default=float) + "\n")
        return

    # replay: interleave all backends on identical recorded inputs
    controllers = [Controller(config, name, example) for name in args.backends]
    manifest["hlo_sha256"] = {c.backend: c.hlo_sha256 for c in controllers}
    if len(set(manifest["hlo_sha256"].values())) != len(controllers):
        raise RuntimeError(f"backends compiled to identical HLO: {manifest['hlo_sha256']}")
    treedef = jax.tree_util.tree_structure(controllers[0].wrapper.make_data())
    rng = np.random.default_rng(args.seed)
    results = {c.backend: {"ms": [], "tau_error": [], "tau_rel_error": []} for c in controllers}
    files = sorted(args.recordings.glob("episode-*.npz"))
    for path in files:
        with np.load(path) as archive:
            carries = [archive[f"carry{i}"] for i in range(treedef.num_leaves)]
            inputs = [archive[f"input{i}"] for i in range(5)]
            taus = archive["tau"]
        for _ in range(3):  # warm every executable on this episode's first input
            for c in controllers:
                carry = jax.tree_util.tree_unflatten(treedef, [jnp.asarray(x[0]) for x in carries])
                jax.block_until_ready(c.step(carry, *(jnp.asarray(x[0]) for x in inputs)))
        for i in range(len(taus)):
            carry = jax.tree_util.tree_unflatten(treedef, [jnp.asarray(x[i]) for x in carries])
            args_i = [jnp.asarray(x[i]) for x in inputs]
            jax.block_until_ready((carry, args_i))
            for j in rng.permutation(len(controllers)):
                c = controllers[j]
                start = perf_counter_ns()
                _, tau = c.step(carry, *args_i)
                tau = np.asarray(jax.block_until_ready(tau))
                results[c.backend]["ms"].append((perf_counter_ns() - start) / 1e6)
                error = float(np.abs(tau - taus[i]).max())
                results[c.backend]["tau_error"].append(error)
                results[c.backend]["tau_rel_error"].append(error / max(float(np.abs(taus[i]).max()), 1e-12))
        print(f"{path.name}: {len(taus)} steps", flush=True)
    summary = {name: {"median_ms": float(np.median(r["ms"])), "p99_ms": float(np.percentile(r["ms"], 99)),
                      "max_tau_rel_error": float(np.max(r["tau_rel_error"])),
                      "median_tau_rel_error": float(np.median(r["tau_rel_error"]))}
               for name, r in results.items()}
    print(json.dumps(summary, indent=1))
    (args.out / "replay.json").write_text(json.dumps({"manifest": manifest, "summary": summary,
                                                       "results": results}, default=float) + "\n")


if __name__ == "__main__":
    main()

"""Capture LQ subproblems from mpx controllers in MuJoCo for several robots and horizons.

Each mpx configuration is loaded with its horizon N replaced, its controller is run in a headless
MuJoCo simulation under a set of velocity commands, and the LQ subproblem that the controller
solves at each MPC call is saved. Equality-constrained subproblems (go2_inv) are reduced to the
unconstrained form by eliminating the stage constraints in the null space of their control block.

Run with the full mpx checkout on PYTHONPATH (see docs/workloads.md).
"""

import argparse
import importlib.util
import json
import re
import sys
import tomllib
from pathlib import Path
from unittest.mock import patch

import jax
import jax.numpy as jnp
import mujoco
import numpy as np

from batch_or_time_mpc.lq import LQProblem, dense_reference, is_strictly_convex, save

ROBOTS = {
    # name: (config module, scene relative to mpx/data, simulation frequency in Hz)
    "srbd": ("config_srbd", "aliengo/scene_flat.xml", None),
    "go2_inv": ("config_go2_inv", "go2/scene_mjx.xml", 200.0),
    "go2": ("config_go2", "go2/scene_mjx.xml", 200.0),
    "h1": ("config_h1", "unitree_h1/mjx_scene_h1_walk.xml", 500.0),
}
SOLVER_NAMES = (
    "tvlqr", "tvlqr_gpu", "rollout", "rollout_gpu",
    "tvlqr_constrained", "tvlqr_gpu_constrained", "rollout_constrained", "rollout_gpu_constrained",
)


def load_config(robot: str, horizon: int):
    """Import an mpx config module with its horizon N replaced."""
    import mpx

    name = ROBOTS[robot][0]
    path = Path(mpx.__file__).parent / "config" / f"{name}.py"
    source = path.read_text()
    source, count = re.subn(r"^N\s*=\s*\d+", f"N = {horizon}", source, count=1, flags=re.M)
    if count != 1:
        raise RuntimeError(f"{path}: could not locate the horizon assignment")
    module_name = f"mpx.config.{name}"
    spec = importlib.util.spec_from_file_location(module_name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    exec(compile(source, str(path), "exec"), module.__dict__)
    if module.N != horizon:
        raise RuntimeError(f"{name}: horizon is {module.N}, expected {horizon}")
    return module, path


def reduce_equality(Q, q, R, r, M, A, B, c, hx, hu, h):
    """Eliminate stage constraints hx x + hu u + h = 0 (full row rank hu) from an LQ problem.

    With u = F x + f + Z w, where F = -hu^+ hx, f = -hu^+ h and the columns of Z span the null
    space of hu, the problem becomes an unconstrained LQ problem in (x, w). Returns the reduced
    stage arrays and (F, f, Z) to map a reduced solution back to u.
    """
    Q, q, R, r, M, A, B, c, hx, hu, h = (np.asarray(a, dtype=np.float64) for a in (Q, q, R, r, M, A, B, c, hx, hu, h))
    horizon, p, m = hu.shape
    F, f, Z = [], [], []
    for t in range(horizon):
        u_svd, s, vt = np.linalg.svd(hu[t])
        if s[-1] <= s[0] * 1e-10:
            raise RuntimeError(f"stage {t}: constraint Jacobian on the controls is rank deficient")
        pinv = vt[:p].T @ np.diag(1.0 / s) @ u_svd.T
        F.append(-pinv @ hx[t]); f.append(-pinv @ h[t]); Z.append(vt[p:].T)
    F, f, Z = np.array(F), np.array(f), np.array(Z)
    sym = lambda X: 0.5 * (X + np.swapaxes(X, -1, -2))
    RF = np.einsum("tij,tjk->tik", R, F)
    Qn = Q.copy()
    Qn[:-1] = sym(Q[:-1] + np.einsum("tji,tjk->tik", F, RF) + np.einsum("tij,tjk->tik", M, F)
                  + np.einsum("tji,tkj->tik", F, M))
    qn = q.copy()
    qn[:-1] = (q[:-1] + np.einsum("tji,tj->ti", F, np.einsum("tij,tj->ti", R, f) + r)
               + np.einsum("tij,tj->ti", M, f))
    Rn = sym(np.einsum("tji,tjk,tkl->til", Z, R, Z))
    rn = np.einsum("tji,tj->ti", Z, np.einsum("tij,tj->ti", R, f) + r)
    Mn = np.einsum("tji,tjk->tik", F, np.einsum("tij,tjk->tik", R, Z)) + np.einsum("tij,tjk->tik", M, Z)
    An = A + np.einsum("tij,tjk->tik", B, F)
    Bn = np.einsum("tij,tjk->tik", B, Z)
    cn = c.copy()
    cn[1:] = c[1:] + np.einsum("tij,tj->ti", B, f)
    return LQProblem(Qn, qn, Rn, rn, Mn, An, Bn, cn), (F, f, Z)


def constrained_reference(Q, q, R, r, M, A, B, c, hx, hu, h):
    """Dense KKT solution of the equality-constrained LQ problem (states, controls)."""
    Q, q, R, r, M, A, B, c, hx, hu, h = (np.asarray(a, dtype=np.float64) for a in (Q, q, R, r, M, A, B, c, hx, hu, h))
    horizon, n, m = B.shape
    p = hu.shape[1]
    S = (horizon + 1) * n
    size = S + horizon * m
    H = np.zeros((size, size)); C = np.zeros((S + horizon * p, size)); I = np.eye(n)
    C[:n, :n] = I
    H[horizon * n:S, horizon * n:S] = Q[-1]
    rhs_c = [c[0]]
    for t in range(horizon):
        s = slice(t * n, (t + 1) * n); s1 = slice((t + 1) * n, (t + 2) * n)
        u = slice(S + t * m, S + (t + 1) * m); e = slice(S + t * p, S + (t + 1) * p)
        H[s, s] = Q[t]; H[u, u] = R[t]; H[s, u] = M[t]; H[u, s] = M[t].T
        C[s1, s] = -A[t]; C[s1, u] = -B[t]; C[s1, s1] = I
        C[e, s] = hx[t]; C[e, u] = hu[t]
        rhs_c.append(c[t + 1])
    H = (H + H.T) / 2
    K = np.block([[H, C.T], [C, np.zeros((C.shape[0], C.shape[0]))]])
    rhs = np.concatenate((-q.ravel(), -r.ravel(), np.concatenate(rhs_c), -h.ravel()))
    z = np.linalg.solve(K, rhs)
    return z[:S].reshape(horizon + 1, n), z[S:size].reshape(horizon, m)


class Capture:
    """Patch the mpx LQ solvers so that every solved subproblem is passed to `record`."""

    def __init__(self, optimizers, record):
        self.optimizers = optimizers
        self.record = record
        self.traced = []
        self.originals = {name: getattr(optimizers, name) for name in SOLVER_NAMES}

    def patches(self):
        o = self.originals

        def backward(name):
            def wrapped(*arrays):
                self.traced[:] = arrays
                return o[name](*arrays)
            return wrapped

        def forward(name, constrained):
            def wrapped(K, k, x0, A, B, c, *rest):
                if not self.traced:
                    raise RuntimeError("mpx rollout did not follow a captured backward pass")
                arrays = list(self.traced)
                # Primal solves receive the offsets of steps 1..N; constrained solves receive the
                # full offset sequence and the initial state through the rollout.
                jax.debug.callback(self.record, constrained, jnp.asarray(x0), *arrays, ordered=True)
                self.traced.clear()
                return o[name](K, k, x0, A, B, c, *rest)
            return wrapped

        return [
            patch.object(self.optimizers, "tvlqr", backward("tvlqr")),
            patch.object(self.optimizers, "tvlqr_gpu", backward("tvlqr_gpu")),
            patch.object(self.optimizers, "tvlqr_constrained", backward("tvlqr_constrained")),
            patch.object(self.optimizers, "tvlqr_gpu_constrained", backward("tvlqr_gpu_constrained")),
            patch.object(self.optimizers, "rollout", forward("rollout", False)),
            patch.object(self.optimizers, "rollout_gpu", forward("rollout_gpu", False)),
            patch.object(self.optimizers, "rollout_constrained", forward("rollout_constrained", True)),
            patch.object(self.optimizers, "rollout_gpu_constrained", forward("rollout_gpu_constrained", True)),
        ]


class Simulator:
    """One mpx controller per (robot, horizon), compiled once and reused across trajectories."""

    def __init__(self, robot, config, scene, sim_frequency):
        import mpx.utils.sim as sim

        self.robot, self.config, self.scene, self.sim = robot, config, scene, sim
        self.sim_frequency = float(config.whole_body_frequency) if robot == "srbd" else sim_frequency
        if robot == "srbd":
            import mpx.utils.mpc_wrapper_srbd as wrapper_module

            self.mpc = wrapper_module.BatchedMPCControllerWrapper(config, n_env=1)
        elif robot == "go2_inv":
            mpc = self.mpc = config.MPCWrapper(config, limited_memory=True)

            @jax.jit
            def solve(mpc_data, qpos, qvel, command):
                x0 = mpc.initial_state.at[mpc.qpos_slice].set(qpos).at[mpc.qvel_slice].set(qvel)
                return mpc.run(mpc_data, x0, command)

            self.solve, self.reset = solve, jax.jit(mpc.reset)
        else:
            import mpx.utils.mpc_wrapper as wrapper_module

            mpc = self.mpc = wrapper_module.MPCWrapper(config, limited_memory=True)

            @jax.jit
            def solve(mpc_data, qpos, qvel, foot, contact, command):
                x0 = (mpc.initial_state.at[mpc.qpos_slice].set(qpos)
                      .at[mpc.qvel_slice].set(qvel).at[mpc.foot_slice].set(foot))
                return mpc.run(mpc_data, x0, command, contact)

            self.solve, self.reset = solve, jax.jit(mpc.reset)

    def run(self, command, perturbation, mpc_calls, on_call):
        """Simulate one trajectory; `on_call(step, data)` runs after every MPC call."""
        robot, config, sim, mpc = self.robot, self.config, self.sim, self.mpc
        model = mujoco.MjModel.from_xml_path(str(self.scene))
        data = mujoco.MjData(model)
        model.opt.timestep = 1.0 / self.sim_frequency
        period = int(round(self.sim_frequency / config.mpc_frequency))
        command = jnp.asarray(command, dtype=jnp.float32 if robot == "srbd" else mpc.initial_state.dtype)
        contact_ids = sim.geom_ids(model, config.contact_frame)

        if robot == "srbd":
            if model.nkey > 0:
                mujoco.mj_resetDataKeyframe(model, data, 0)
            else:
                data.qpos[:] = np.concatenate([config.p0, config.quat0, config.q0])
            data.qvel[:] = 0.0
            data.qpos[-config.n_joints:] += perturbation
            mujoco.mj_forward(model, data)
            mpc.reset()
            for step in range(mpc_calls * period):
                if step % period == 0:
                    foot = jnp.asarray(sim.geom_positions(data, contact_ids))
                    contact = jnp.asarray(sim.estimate_contacts(data, contact_ids))
                    x0 = jnp.concatenate([jnp.asarray(data.qpos[:7]), jnp.asarray(data.qvel[:6])])
                    mpc.run(x0[None], command[None], foot[None], contact[None])
                    jax.effects_barrier()
                    on_call(step, data)
                tau, _ = mpc.whole_body_run(jnp.asarray(data.qpos)[None], jnp.asarray(data.qvel)[None])
                data.ctrl[:] = np.asarray(tau[0])
                mujoco.mj_step(model, data)
            return

        data.qpos[:] = np.concatenate([config.p0, config.quat0, config.q0])
        data.qpos[-config.n_joints:] += perturbation
        if robot == "go2_inv":
            mujoco.mj_forward(model, data)
            mpc_data = self.reset(mpc.make_data(), data.qpos.copy(), data.qvel.copy())
            tau = q = dq = np.zeros(config.n_joints)
            for step in range(mpc_calls * period):
                if step % period == 0:
                    mpc_data, tau, q, dq, *_ = self.solve(mpc_data, data.qpos.copy(), data.qvel.copy(), command)
                    tau.block_until_ready(); jax.effects_barrier()
                    on_call(step, data)
                control = (np.asarray(tau) + 30.0 * (np.asarray(q) - data.qpos[7:19])
                           + 1.5 * (np.asarray(dq) - data.qvel[6:18]))
                data.ctrl[:] = np.clip(control, config.min_torque, config.max_torque)
                mujoco.mj_step(model, data)
            return

        if robot == "h1":
            mujoco.mj_step(model, data)
            feet = lambda: mpc.foot_positions(data.qpos.copy())
            contacts = lambda: jnp.zeros(config.n_contact)
        else:
            mujoco.mj_forward(model, data)
            feet = lambda: jnp.asarray(sim.geom_positions(data, contact_ids))
            contacts = lambda: jnp.asarray(sim.estimate_contacts(data, contact_ids))
        dtype = mpc.initial_state.dtype
        mpc_data = self.reset(mpc.make_data(), data.qpos.copy(), data.qvel.copy(), feet())
        tau = np.zeros(config.n_joints)
        for step in range(mpc_calls * period):
            if step % period == 0:
                mpc_data, tau = self.solve(mpc_data, jnp.asarray(data.qpos, dtype=dtype),
                                           jnp.asarray(data.qvel, dtype=dtype), feet(), contacts(), command)
                tau.block_until_ready(); jax.effects_barrier()
                if not np.isfinite(tau).all():
                    raise RuntimeError(f"non-finite control at step {step}")
                on_call(step, data)
            if robot == "h1":
                data.ctrl[:] = (np.asarray(jnp.clip(tau, config.min_torque, config.max_torque))
                                - 3.0 * data.qvel[6:6 + config.n_joints])
            else:
                data.ctrl[:] = np.asarray(tau)
            mujoco.mj_step(model, data)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("robot", choices=sorted(ROBOTS))
    parser.add_argument("horizon", type=int)
    parser.add_argument("output", type=Path)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--revisions", type=Path, required=True,
                        help="JSON with the mpx and solver commits of the checkout")
    args = parser.parse_args()
    plan = tomllib.loads(args.plan.read_text())
    simulation = plan["simulation"]
    args.output.mkdir(parents=True, exist_ok=False)
    revisions = json.loads(args.revisions.read_text())

    config, config_path = load_config(args.robot, args.horizon)
    from mpx.jax_ocp_solvers.jax_ocp_solvers import optimizers

    scene = config_path.parents[1] / "data" / ROBOTS[args.robot][1]
    selection = plan.get("selection", {})
    convex_only = selection.get("convex_only", False)
    target = selection.get("inputs", len(simulation["seeds"]) * len(plan["scenarios"]) * simulation["mpc_calls"])
    max_trajectories = selection.get("max_trajectories", len(simulation["seeds"]) * len(plan["scenarios"]))
    state = {"saved": 0, "trajectory": {}, "step": 0, "checked": 0, "pending": None, "rejected": 0}
    log = []

    def record(constrained, x0, *arrays):
        arrays = [np.asarray(a) for a in arrays]
        if arrays[0].ndim == 4:  # batched wrapper with a single environment
            arrays = [a[0] for a in arrays]
            x0 = np.asarray(x0)[0]
        metadata = {"robot": args.robot, "N": args.horizon, "constrained_source": bool(constrained)}
        if constrained:
            Q, q, R, r, M, A, B, c, hx, hu, h = arrays
            if c.shape[0] != B.shape[0]:
                raise RuntimeError(f"unexpected constrained offset shape {c.shape}")
            full_c = np.concatenate((np.asarray(x0)[None], c))
            reduced, _ = reduce_equality(Q, q, R, r, M, A, B, full_c, hx, hu, h)
            problem = LQProblem(*(a.astype(Q.dtype) for a in reduced))
            metadata["eliminated_constraints_per_stage"] = int(hu.shape[1])
            dense_order = 2 * (B.shape[0] + 1) * B.shape[1] + B.shape[0] * (B.shape[2] + hu.shape[1])
            if dense_order > 12000:  # the dense KKT check would need tens of GB; the algebra does not depend on N
                metadata["reduction_check"] = "skipped: dense KKT too large"
            elif state["checked"] < simulation.get("reduction_checks", 2):
                xs, us = dense_reference(reduced)
                xc, uc = constrained_reference(Q, q, R, r, M, A, B, full_c, hx, hu, h)
                _, (F, f, Z) = reduce_equality(Q, q, R, r, M, A, B, full_c, hx, hu, h)
                ur = np.einsum("tij,tj->ti", F, xs[:-1]) + f + np.einsum("tij,tj->ti", Z, us)
                error = max(np.abs(xs - xc).max() / np.abs(xc).max(), np.abs(ur - uc).max() / np.abs(uc).max())
                metadata["reduction_check_relative_error"] = float(error)
                if error > 1e-6:
                    raise RuntimeError(f"equality elimination does not reproduce the constrained solution: {error:.2e}")
                np.savez(args.output / f"constrained-source-{state['saved']:04d}.npz", x0=np.asarray(x0),
                         **dict(zip(("Q", "q", "R", "r", "M", "A", "B", "c", "hx", "hu", "h"), arrays)))
                state["checked"] += 1
        else:
            Q, q, R, r, M, A, B, c = arrays
            if c.shape[0] != B.shape[0]:
                raise RuntimeError(f"unexpected offset shape {c.shape}")
            problem = LQProblem(Q, q, R, r, M, A, B, np.concatenate((np.asarray(x0)[None], c)))
        state["pending"] = (problem, metadata)

    def on_call(step, data):
        problem, metadata = state["pending"]
        state["pending"] = None
        if state["saved"] >= target:
            return
        if convex_only and not is_strictly_convex(problem):
            state["rejected"] += 1
            return
        path = args.output / f"{args.robot}-N{args.horizon}-{state['saved']:04d}.npz"
        save(path, problem, {
            "kind": "mpx-mujoco-lq", **revisions, **metadata, **state["trajectory"],
            "simulation_step": step, "capture_index": state["saved"],
            "base_height_m": float(data.qpos[2]), "source_dtype": str(problem.A.dtype),
            "n": int(problem.B.shape[1]), "m": int(problem.B.shape[2]),
        })
        state["saved"] += 1

    simulator = Simulator(args.robot, config, scene, ROBOTS[args.robot][2])
    capture = Capture(optimizers, record)
    patches = capture.patches()
    for item in patches:
        item.start()
    try:
        seeds = list(simulation["seeds"])
        seeds += [1000 + i for i in range(-(-max_trajectories // len(plan["scenarios"])) - len(seeds))]
        trajectories = 0
        for seed in seeds:
            if state["saved"] >= target or trajectories >= max_trajectories:
                break
            rng = np.random.default_rng(seed)
            perturbation = rng.normal(0, simulation["joint_noise_rad"], config.n_joints)
            for scenario in plan["scenarios"]:
                if state["saved"] >= target or trajectories >= max_trajectories:
                    break
                trajectories += 1
                rejected_before = state["rejected"]
                command = [scenario["forward_speed"], 0.0, 0.0, 0.0, 0.0, scenario["yaw_rate"], config.robot_height]
                state["trajectory"] = {
                    "trajectory": f"{scenario['name']}-seed{seed}", "scenario": scenario["name"], "seed": seed,
                    "forward_speed_mps": scenario["forward_speed"], "yaw_rate_rad_s": scenario["yaw_rate"],
                    "initial_joint_noise_rad": simulation["joint_noise_rad"],
                }
                first = state["saved"]
                heights = []
                simulator.run(command, perturbation, simulation["mpc_calls"],
                              lambda step, data: (on_call(step, data), heights.append(float(data.qpos[2]))))
                log.append({**state["trajectory"], "captured": state["saved"] - first,
                            "rejected_not_convex": state["rejected"] - rejected_before,
                            "min_base_height_m": min(heights), "final_base_height_m": heights[-1],
                            "nominal_height_m": float(config.robot_height)})
                print(f"{args.robot} N={args.horizon} {state['trajectory']['trajectory']}: "
                      f"{state['saved'] - first} subproblems kept, {state['rejected'] - rejected_before} not convex, "
                      f"total {state['saved']}/{target}, base height {heights[-1]:.3f} m", flush=True)
    finally:
        for item in patches:
            item.stop()
    (args.output / "trajectories.json").write_text(json.dumps(log, indent=2) + "\n")
    if state["saved"] == 0:
        raise RuntimeError("no LQ subproblems captured")
    if state["saved"] < target:
        print(f"only {state['saved']} of {target} inputs after {trajectories} trajectories", flush=True)


if __name__ == "__main__":
    main()

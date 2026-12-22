"""HalfCheetah-v4 PHYSICAL return ceiling: dt-robust MPPI (v2).

v1 showed MPPI finds an integrator blow-up (energy created from nothing, ~1e6
return). v2 scores each sample by min(R at the env timestep 0.01, R of the same
controls at timestep 0.005 with 10 substeps). A physical motion converges with
dt; an Euler/soft-constraint exploit does not, so the min rejects it. Execution
and validation remain in the unmodified v4 env (h=0.01). Below is v1's text.

HalfCheetah-v4 return ceiling via receding-horizon MPPI on the TRUE simulator.

Plans with batched `mujoco.rollout` (C rollouts, one process per CPU) from the
exact current MjData state (qpos, qvel, qacc_warmstart) of a real
`gymnasium.make("HalfCheetah-v4")` env, executes the first action in that env, and
repeats for 1000 steps. The executed env return IS the true return; the saved
action sequence is then replayed in a fresh env as a determinism check, and a
substep-level diagnostic pass measures pitch, contacts, penetration and the
energy balance (Delta E versus actuator work).

Planner objective over horizon H (exactly the v4 reward summed):
  sum_t [ (x_{t+1}-x_t)/dt - 0.1 |a_t|^2 ] = (x_H - x_0)/dt - 0.1 sum_t |a_t|^2
Actions are clipped to [-1, 1] before evaluation, so the ctrl cost the planner
sees equals the env's (the env charges the unclipped action; we never send one).

Configs: "H:N:temp:sigma:iters" comma separated. temp scales the MPPI
temperature by the batch return std (lambda = temp * std(R)).
"""
import argparse
import copy
import json
import os
import time
from multiprocessing import get_context

import gymnasium as gym
import mujoco
import numpy as np
from mujoco import rollout

FRAME_SKIP = 5
DT = 0.05
CTRL_W = 0.1
FINE = 2
ROBUST = True

_W = {}


def _xml_path():
    import gymnasium.envs.mujoco as gm
    return os.path.join(os.path.dirname(gm.__file__), "assets", "half_cheetah.xml")


def _init_worker(xml):
    m = mujoco.MjModel.from_xml_path(xml)
    mf = mujoco.MjModel.from_xml_path(xml)
    mf.opt.timestep = m.opt.timestep / FINE
    _W["m"], _W["d"] = m, mujoco.MjData(m)
    _W["mf"], _W["df"] = mf, mujoco.MjData(mf)


def _eval_chunk(args):
    """Return per-sample horizon return for a chunk of action sequences."""
    state0, warm0, U = args  # U: (n, H, nu) already clipped
    m, d = _W["m"], _W["d"]
    n, H, nu = U.shape
    ctrl = np.ascontiguousarray(np.repeat(U, FRAME_SKIP, axis=1))
    init = np.ascontiguousarray(np.tile(state0, (n, 1)))
    warm = np.ascontiguousarray(np.tile(warm0, (n, 1)))
    st, _ = rollout.rollout(m, d, init, ctrl, initial_warmstart=warm)
    cost = CTRL_W * np.sum(U * U, axis=(1, 2))
    R = (st[:, -1, 0] - state0[0]) / DT - cost
    if ROBUST:
        ctrl_f = np.ascontiguousarray(np.repeat(U, FRAME_SKIP * FINE, axis=1))
        stf, _ = rollout.rollout(_W["mf"], _W["df"], init, ctrl_f, initial_warmstart=warm)
        R = np.minimum(R, (stf[:, -1, 0] - state0[0]) / DT - cost)
    return R


class Evaluator:
    def __init__(self, xml, nproc):
        self.nproc = nproc
        self.pool = get_context("fork").Pool(nproc, _init_worker, (xml,))

    def __call__(self, state0, warm0, U):
        chunks = np.array_split(U, self.nproc)
        out = self.pool.map(_eval_chunk, [(state0, warm0, c) for c in chunks])
        return np.concatenate(out)


def env_state(env):
    d = env.unwrapped.data
    return np.concatenate([d.qpos, d.qvel, d.act]).copy(), d.qacc_warmstart.copy()


def run_mppi(ev, H, N, temp, sigma, iters, seed, first_iters=30, log_every=100):
    env = gym.make("HalfCheetah-v4")
    env.reset(seed=1)
    nu = env.action_space.shape[0]
    rng = np.random.default_rng(seed)
    mean = np.zeros((H, nu))
    actions, rewards, plan_R = [], [], []
    t0 = time.time()
    for t in range(1000):
        s0, w0 = env_state(env)
        best_U, best_R = None, -np.inf
        for it in range(first_iters if t == 0 else iters):
            eps = rng.standard_normal((N, H, nu)) * sigma
            eps[0] = 0.0  # always evaluate the warm-started mean itself
            U = np.clip(mean[None] + eps, -1.0, 1.0)
            R = ev(s0, w0, U)
            i = int(np.argmax(R))
            if R[i] > best_R:
                best_R, best_U = R[i], U[i].copy()
            w = np.exp((R - R.max()) / (temp * R.std() + 1e-8))
            mean = np.einsum("n,nhu->hu", w / w.sum(), U)
        # execute the best evaluated sequence's first action (elitist, avoids
        # averaging bang-bang modes into a mush); mean keeps the smooth estimate
        a = best_U[0]
        _, r, _, _, _ = env.step(a)
        actions.append(a.copy()); rewards.append(r); plan_R.append(best_R)
        # warm start: shift the elite plan, blend with the MPPI mean
        mean = np.concatenate([0.5 * (best_U[1:] + mean[1:]), mean[-1:]], 0)
        if (t + 1) % log_every == 0:
            print(f"  H={H} N={N} t={t+1} ret={sum(rewards):.1f} "
                  f"x={env.unwrapped.data.qpos[0]:.1f} {time.time()-t0:.0f}s", flush=True)
    env.close()
    return np.array(actions), float(np.sum(rewards)), time.time() - t0


def replay(actions):
    env = gym.make("HalfCheetah-v4")
    env.reset(seed=1)
    ret, vx = 0.0, []
    for a in actions:
        _, r, term, trunc, info = env.step(a)
        ret += r; vx.append(info["x_velocity"])
    env.close()
    return ret, np.array(vx), bool(trunc)


def diagnose(actions):
    """Substep diagnostics on a copy of the reset MjData (identical dynamics)."""
    env = gym.make("HalfCheetah-v4")
    env.reset(seed=1)
    m = env.unwrapped.model
    me = copy.deepcopy(m)
    me.opt.enableflags |= mujoco.mjtEnableBit.mjENBL_ENERGY  # energy only, no dynamics change
    d = copy.deepcopy(env.unwrapped.data)
    floor = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "floor")
    gname = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) for g in range(m.ngeom)]
    pitch, qv, rew = [], [], []
    contact_steps = {g: 0 for g in gname if g != "floor"}
    min_dist, ncon_hist = np.inf, []
    dE_minus_W, Wtot, dEtot, damp_tot = [], 0.0, 0.0, 0.0
    prevE, prevW = None, 0.0
    for a in actions:
        x0 = d.qpos[0]
        d.ctrl[:] = a
        touched = set()
        for _ in range(FRAME_SKIP):
            mujoco.mj_step(me, d)  # me == m except the energy flag
            # after mj_step, data.energy / actuator_* refer to the pre-integration state
            E = float(d.energy.sum())
            if prevE is not None:
                dE_minus_W.append(E - prevE - prevW)
                dEtot += E - prevE
            P = float(np.dot(d.actuator_force, d.actuator_velocity))
            prevE, prevW = E, P * m.opt.timestep
            Wtot += P * m.opt.timestep
            damp_tot += float(np.sum(m.dof_damping * d.qvel ** 2)) * m.opt.timestep
            for c in d.contact[: d.ncon]:
                min_dist = min(min_dist, c.dist)
                other = c.geom2 if c.geom1 == floor else c.geom1
                if floor in (c.geom1, c.geom2):
                    touched.add(gname[other])
            ncon_hist.append(d.ncon)
        for g in touched:
            contact_steps[g] += 1
        rew.append((d.qpos[0] - x0) / DT - CTRL_W * np.sum(np.clip(a, -1, 1) ** 2))
        pitch.append(d.qpos[2]); qv.append(d.qvel.copy())
    env.close()
    pitch, qv, res = np.array(pitch), np.array(qv), np.array(dE_minus_W)
    wrapped = (pitch + np.pi) % (2 * np.pi) - np.pi
    return {
        "diag_return": float(np.sum(rew)),
        "pitch_mean": float(pitch.mean()), "pitch_min": float(pitch.min()),
        "pitch_max": float(pitch.max()), "pitch_final": float(pitch[-1]),
        "net_rotations": float(pitch[-1] / (2 * np.pi)),
        "frac_flipped(|wrapped pitch|>pi/2)": float(np.mean(np.abs(wrapped) > np.pi / 2)),
        "pitch_by_100": [float(p) for p in pitch[99::100]],
        "contact_frac_per_geom": {g: v / len(actions) for g, v in contact_steps.items()},
        "mean_ncon": float(np.mean(ncon_hist)), "min_contact_dist": float(min_dist),
        "max_abs_qvel": {n: float(v) for n, v in zip(
            ["vx", "vz", "wy", "bthigh", "bshin", "bfoot", "fthigh", "fshin", "ffoot"],
            np.abs(qv).max(0))},
        "mean_qvel": [float(v) for v in qv.mean(0)],
        "energy_delta_total": dEtot, "actuator_work_total": Wtot,
        "joint_damping_dissipation_total": damp_tot,
        "max_substep_dE_minus_W": float(res.max()),
        "frac_substeps_dE_gt_W_plus_0.5J": float(np.mean(res > 0.5)),
        "sum_positive_residual": float(res[res > 0].sum()),
    }, pitch, qv


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--configs", default="40:1024:0.3:0.4:1")
    p.add_argument("--tag", default="sweep")
    p.add_argument("--out", default=os.path.dirname(os.path.abspath(__file__)))
    args = p.parse_args()
    nproc = len(os.sched_getaffinity(0))
    print(f"mujoco {mujoco.__version__}, procs {nproc}", flush=True)
    ev = Evaluator(_xml_path(), nproc)
    results = []
    for k, cfg in enumerate(args.configs.split(",")):
        H, N, temp, sigma, iters = cfg.split(":")
        H, N, iters, temp, sigma = int(H), int(N), int(iters), float(temp), float(sigma)
        acts, ret, secs = run_mppi(ev, H, N, temp, sigma, iters, seed=k)
        vret, vx, trunc = replay(acts)
        name = f"{args.tag}_H{H}_N{N}_T{temp}_S{sigma}_I{iters}"
        np.save(os.path.join(args.out, f"actions_{name}.npy"), acts)
        r = {"name": name, "H": H, "N": N, "temp": temp, "sigma": sigma, "iters": iters,
             "exec_return": ret, "replay_return": vret, "truncated_at_1000": trunc,
             "mean_vx": float(vx.mean()), "seconds": secs}
        print(json.dumps(r), flush=True)
        results.append(r)
    best = max(results, key=lambda r: r["replay_return"])
    acts = np.load(os.path.join(args.out, f"actions_{best['name']}.npy"))
    diag, pitch, qv = diagnose(acts)
    np.savez(os.path.join(args.out, f"traj_{best['name']}.npz"), pitch=pitch, qvel=qv)
    out = {"results": results, "best": best["name"], "diagnostics": diag}
    with open(os.path.join(args.out, f"results_{args.tag}.json"), "w") as f:
        json.dump(out, f, indent=1)
    print(json.dumps(diag, indent=1), flush=True)


if __name__ == "__main__":
    main()

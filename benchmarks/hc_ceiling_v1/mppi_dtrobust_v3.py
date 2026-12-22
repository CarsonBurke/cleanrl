"""HalfCheetah-v4 PHYSICAL ceiling: dt-robust, constraint-gated, high-budget MPPI (v3).

v1 found an integrator exploit, which gives about 1e6 return from energy created out of nothing.
v2 (min-over-dt scoring, 512 samples, 1 iteration) reached 10.8k, which is below RL's 18.8k.
v3 keeps the exploit rejection and spends the budget where it matters:
  * every sample is rolled at the env timestep (h=0.01). A sample is infeasible if any
    substep has a joint speed above 50 rad/s.
  * the top-K feasible samples are re-rolled at h/2 and scored by min(R_h, R_h/2) plus
    the same joint-speed gate. Only these robust scores enter the MPPI weights.
  * the executed plan must also pass a substep penetration check (contact dist >= -3 cm)
    along its whole horizon. Otherwise the next robust elite is taken.
  * 3-5 warm-started iterations per control step. The terminal value guess is
    term_steps * (mean torso vx over the last 5 planned steps) at the coarse dt.
Execution and validation happen in an unmodified gym HalfCheetah-v4 (seed 1). We also report
the open-loop return at h/2 and a windowed h-vs-h/2 consistency from the true states.

Configs are "H:N:temp:sigma:iters", comma separated.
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

FRAME_SKIP, DT, CTRL_W, FINE = 5, 0.05, 0.1, 2
NQ = 9
_W = {}


def _xml_path():
    import gymnasium.envs.mujoco as gm
    return os.path.join(os.path.dirname(gm.__file__), "assets", "half_cheetah.xml")


def _init_worker(xml):
    for key, scale in (("c", 1), ("f", FINE)):
        m = mujoco.MjModel.from_xml_path(xml)
        m.opt.timestep /= scale
        _W[key] = (m, mujoco.MjData(m))


def _eval_chunk(args):
    """Return (return incl. terminal value, true horizon return, joint-speed-feasible)."""
    key, s0, w0, U, term_steps, max_jv = args
    m, d = _W[key]
    sub = FRAME_SKIP * (FINE if key == "f" else 1)
    n, H, _ = U.shape
    ctrl = np.ascontiguousarray(np.repeat(U, sub, axis=1))
    st, _ = rollout.rollout(m, d, np.ascontiguousarray(np.tile(s0, (n, 1))), ctrl,
                            initial_warmstart=np.ascontiguousarray(np.tile(w0, (n, 1))))
    R = (st[:, -1, 0] - s0[0]) / DT - CTRL_W * np.sum(U * U, axis=(1, 2))
    k = min(5, H)
    vx_end = (st[:, -1, 0] - st[:, -1 - k * sub, 0]) / (k * DT) if H > k else 0.0
    ok = np.abs(st[:, :, NQ + 3:NQ + 9]).max(axis=(1, 2)) <= max_jv
    return R + term_steps * vx_end, R, ok


class Evaluator:
    def __init__(self, xml, nproc):
        self.nproc = nproc
        self.pool = get_context("fork").Pool(nproc, _init_worker, (xml,))

    def __call__(self, key, s0, w0, U, term_steps, max_jv):
        parts = self.pool.map(_eval_chunk, [(key, s0, w0, c, term_steps, max_jv)
                                            for c in np.array_split(U, self.nproc) if len(c)])
        return tuple(np.concatenate(x) for x in zip(*parts))


def env_state(env):
    d = env.unwrapped.data
    return np.concatenate([d.qpos, d.qvel, d.act]), d.qacc_warmstart.copy()


def min_contact_dist(m, d, s0, w0, U):
    """Smallest contact dist over all substeps of plan U from state (s0, w0)."""
    d.qpos[:], d.qvel[:] = s0[:NQ], s0[NQ:NQ + 9]
    d.qacc_warmstart[:] = w0
    lo = np.inf
    for u in U:
        d.ctrl[:] = u
        for _ in range(FRAME_SKIP):
            mujoco.mj_step(m, d)  # contacts refer to the pre-integration positions
            if d.ncon:
                lo = min(lo, min(c.dist for c in d.contact[:d.ncon]))
    return lo


def run(ev, H, N, temp, sigma, iters, term_steps, max_jv, max_pen, topk, seed,
        first_iters=20):
    env = gym.make("HalfCheetah-v4")
    env.reset(seed=1)
    m = env.unwrapped.model
    chk = mujoco.MjData(m)
    nu = m.nu
    rng = np.random.default_rng(seed)
    mean, prev_best = np.zeros((H, nu)), np.zeros((H, nu))
    acts, rews, n_fallback, t0 = [], [], 0, time.time()
    K = min(topk, N)
    for t in range(1000):
        s0, w0 = env_state(env)
        cands = []  # (robust score, U)
        for it in range(first_iters if t == 0 else iters):
            U = np.clip(mean[None] + rng.standard_normal((N, H, nu)) * sigma, -1, 1)
            U[0], U[1] = mean, prev_best
            Rv, _, ok = ev("c", s0, w0, U, term_steps, max_jv)
            score = np.where(ok, Rv, -np.inf)
            top = np.argsort(-score)[:K]
            top = top[np.isfinite(score[top])]
            if len(top) == 0:
                continue
            Rvf, _, okf = ev("f", s0, w0, U[top], term_steps, max_jv)
            rob = np.where(okf, np.minimum(Rv[top], Rvf), -np.inf)
            good = np.isfinite(rob)
            if not good.any():
                continue
            r, Ug = rob[good], U[top][good]
            w = np.exp((r - r.max()) / (temp * r.std() + 1e-8))
            mean = np.einsum("n,nhu->hu", w / w.sum(), Ug)
            order = np.argsort(-r)[:8]
            cands += [(r[i], Ug[i]) for i in order]
        cands.sort(key=lambda c: -c[0])
        chosen = None
        for _, Uc in cands[:16]:
            if min_contact_dist(m, chk, s0, w0, Uc) >= -max_pen:
                chosen = Uc
                break
        if chosen is None:  # no candidate passes: least-penetrating of the top few
            n_fallback += 1
            pool = [c[1] for c in cands[:16]] or [mean]
            chosen = max(pool, key=lambda Uc: min_contact_dist(m, chk, s0, w0, Uc))
        _, rwd, _, _, _ = env.step(chosen[0])
        acts.append(chosen[0].copy()); rews.append(rwd)
        prev_best = np.concatenate([chosen[1:], chosen[-1:]], 0)
        mean = np.concatenate([mean[1:], mean[-1:]], 0)
        if (t + 1) % 100 == 0:
            print(f"  H={H} N={N} I={iters} t={t+1} ret={sum(rews):.1f} "
                  f"x={env.unwrapped.data.qpos[0]:.1f} fallbacks={n_fallback} "
                  f"{time.time()-t0:.0f}s", flush=True)
    env.close()
    return np.array(acts), float(np.sum(rews)), n_fallback, time.time() - t0


def validate(acts, xml):
    """Gym replay, open-loop h/2 replay, windowed h vs h/2, substep physics audit."""
    env = gym.make("HalfCheetah-v4")
    env.reset(seed=1)
    m = copy.deepcopy(env.unwrapped.model)
    m.opt.enableflags |= mujoco.mjtEnableBit.mjENBL_ENERGY  # diagnostics only
    d0 = copy.deepcopy(env.unwrapped.data)
    ret, states = 0.0, []
    for a in acts:
        d = env.unwrapped.data
        states.append((np.concatenate([d.qpos, d.qvel]), d.qacc_warmstart.copy()))
        ret += env.step(a)[1]
    env.close()
    # substep audit on a bit-identical copy
    d = copy.deepcopy(d0)
    floor = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "floor")
    names = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) for g in range(m.ngeom)]
    touch = {n: 0 for n in names if n != "floor"}
    E0, Wact, max_ratio, max_jv, min_dist = None, 0.0, 0.0, 0.0, np.inf
    pitch, vx = [], []
    for t, a in enumerate(acts):
        x0, seen = d.qpos[0], set()
        d.ctrl[:] = a
        for _ in range(FRAME_SKIP):
            mujoco.mj_step(m, d)
            E = float(d.energy.sum())
            E0 = E if E0 is None else E0
            Wact += m.opt.timestep * float(d.actuator_force @ d.actuator_velocity)
            for c in d.contact[:d.ncon]:
                min_dist = min(min_dist, c.dist)
                if floor in (c.geom1, c.geom2):
                    seen.add(names[c.geom2 if c.geom1 == floor else c.geom1])
            max_jv = max(max_jv, float(np.abs(d.qvel[3:]).max()))
        if t >= 50:
            max_ratio = max(max_ratio, (E - E0) / max(Wact, 1.0))
        for n in seen:
            touch[n] += 1
        pitch.append(float(d.qpos[2])); vx.append((d.qpos[0] - x0) / DT)
    # open-loop h/2 replay and windowed consistency (40-step windows from true states)
    mf = mujoco.MjModel.from_xml_path(xml)
    mf.opt.timestep /= FINE
    df = mujoco.MjData(mf)

    def fine_ret(s, w, A):
        df.qpos[:], df.qvel[:], df.qacc_warmstart[:] = s[:NQ], s[NQ:], w
        x0 = df.qpos[0]
        for a in A:
            df.ctrl[:] = a
            mujoco.mj_step(mf, df, FRAME_SKIP * FINE)
        return (df.qpos[0] - x0) / DT - CTRL_W * float(np.sum(np.clip(A, -1, 1) ** 2))

    open_loop_fine = fine_ret(*states[0], acts)
    vx = np.array(vx)
    win_c, win_f = [], []
    for s in range(0, 1000, 40):
        A = acts[s:s + 40]
        win_c.append(float(vx[s:s + 40].sum() - CTRL_W * np.sum(A ** 2)))
        win_f.append(fine_ret(*states[s], A))
    pitch = np.array(pitch)
    wrapped = (pitch + np.pi) % (2 * np.pi) - np.pi
    return {
        "gym_return": float(ret), "mean_vx": float(vx.mean()), "max_step_vx": float(vx.max()),
        "open_loop_half_dt_return": float(open_loop_fine),
        "windowed40_return_h": float(np.sum(win_c)), "windowed40_return_half_h": float(np.sum(win_f)),
        "windowed40_min_ratio": float(np.min(np.array(win_f) / np.maximum(np.array(win_c), 1e-6))),
        "net_rotations": float(pitch[-1] / (2 * np.pi)),
        "frac_inverted": float(np.mean(np.abs(wrapped) > np.pi / 2)),
        "pitch_by_100": [round(float(p), 2) for p in pitch[99::100]],
        "contact_frac": {k: v / len(acts) for k, v in touch.items()},
        "min_contact_dist": float(min_dist), "max_joint_speed": max_jv,
        "max_energy_over_actuator_work": float(max_ratio),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--configs", default="40:2048:0.2:0.6:3")
    p.add_argument("--tag", default="v3")
    p.add_argument("--term-steps", type=float, default=10.0)
    p.add_argument("--max-joint-speed", type=float, default=50.0)
    p.add_argument("--max-pen", type=float, default=0.03)
    p.add_argument("--topk", type=int, default=256)
    p.add_argument("--out", default=os.path.dirname(os.path.abspath(__file__)))
    a = p.parse_args()
    nproc = len(os.sched_getaffinity(0))
    print(f"mujoco {mujoco.__version__}, procs {nproc}", flush=True)
    ev = Evaluator(_xml_path(), nproc)
    results = []
    for k, cfg in enumerate(a.configs.split(",")):
        H, N, temp, sigma, iters = cfg.split(":")
        H, N, iters, temp, sigma = int(H), int(N), int(iters), float(temp), float(sigma)
        acts, ret, nfb, secs = run(ev, H, N, temp, sigma, iters, a.term_steps,
                                   a.max_joint_speed, a.max_pen, a.topk, seed=k)
        name = f"{a.tag}_H{H}_N{N}_T{temp}_S{sigma}_I{iters}"
        np.save(os.path.join(a.out, f"actions_{name}.npy"), acts)
        r = {"name": name, "H": H, "N": N, "temp": temp, "sigma": sigma, "iters": iters,
             "term_steps": a.term_steps, "exec_return": ret, "penetration_fallbacks": nfb,
             "seconds": secs, **validate(acts, _xml_path())}
        print(json.dumps(r), flush=True)
        results.append(r)
        with open(os.path.join(a.out, f"results_{a.tag}.json"), "w") as f:
            json.dump(results, f, indent=1)


if __name__ == "__main__":
    main()

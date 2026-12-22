"""HalfCheetah-v4 TRUE PHYSICAL ceiling: RK4-Verified C+OpenMP 3-Stage Halving MPPI (v10).

Eliminates the O(dt) mid-air semi-implicit Euler space-swimming exploit discovered in v3A-v9A:
  * Stage-4 verification uses RK4 dt=0.01 (mjINT_RK4), reducing mid-air phantom dvx by 1400x.
  * Coarse stages 1-3 track exact CoM x (subtree_com[3]) and penalize phantom airborne dvx.
  * Landing-anchored halving stages (via 5-us pbest probe) + bang-bang block proposals (25%).
  * Optional B-beam startup shootout (t=0..200) -> single-beam heavy continuation (t=200..1000).
  * Full Newton's-1st-law physicality audit: dvx_com_airborne, dvx_com_contact, windowed40 RK4.
  * Live TensorBoard logging using only standard planner/* tags.
"""
import argparse
import ctypes
import json
import os
import subprocess
import time

import gymnasium as gym
import mujoco
import numpy as np
from torch.utils.tensorboard import SummaryWriter

from benchmarks.hc_ceiling_v1.mppi_physical_v4 import _xml_path, env_state, validate

FRAME_SKIP, DT, CTRL_W = 5, 0.05, 0.1
NQ, NV, NU = 9, 9, 6
HERE = os.path.dirname(os.path.abspath(__file__))


def _load_c_lib():
    c_src = os.path.join(HERE, "hc_rk4_v11.c")
    so_path = os.path.join(HERE, "libhc_rk4_v11.so")
    mj_dir = os.path.dirname(mujoco.__file__)
    mj_inc = os.path.join(mj_dir, "include")
    if (not os.path.exists(so_path)) or (os.path.getmtime(c_src) > os.path.getmtime(so_path)):
        cmd = [
            "gcc", "-O3", "-march=native", "-fopenmp", "-shared", "-fPIC",
            f"-I{mj_inc}", c_src,
            f"-L{mj_dir}", f"-Wl,-rpath,{mj_dir}", "-l:libmujoco.so.2.3.3", "-lm",
            "-o", so_path,
        ]
        subprocess.check_call(cmd)
    lib = ctypes.CDLL(so_path)
    c_dp = ctypes.POINTER(ctypes.c_double)
    lib.engine_create.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_uint64]
    lib.engine_create.restype = ctypes.c_void_p
    lib.engine_destroy.argtypes = [ctypes.c_void_p]
    lib.engine_destroy.restype = None
    lib.engine_mppi_plan.argtypes = [
        ctypes.c_void_p, c_dp, c_dp, c_dp, c_dp,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int,
        ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_int,
        ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
        c_dp, c_dp,
    ]
    lib.engine_mppi_plan.restype = ctypes.c_int
    return lib


class RK4CEngine:
    def __init__(self, xml_path, nthreads, max_N1, max_H, seed):
        self.lib = _load_c_lib()
        self.ptr = self.lib.engine_create(xml_path.encode(), int(nthreads), int(max_N1), int(max_H), int(seed))
        if not self.ptr:
            raise RuntimeError("engine_create failed")

    def plan(self, s0, w0, mean, pbest, N1, N2, N3, K_rk4, iters, exec_steps,
             temp, sigma, term_eff, k_vx, max_jv, jv_soft, jv_weight, pen_thresh, pen_weight):
        H = mean.shape[0]
        s0_c = np.ascontiguousarray(s0[:NQ + NV], dtype=np.float64)
        w0_c = np.ascontiguousarray(w0[:NV], dtype=np.float64)
        mean_c = np.ascontiguousarray(mean, dtype=np.float64)
        pbest_c = np.ascontiguousarray(pbest, dtype=np.float64)
        best_U = np.empty((H, NU), dtype=np.float64)
        best_sc = ctypes.c_double(0.0)
        c_dp = ctypes.POINTER(ctypes.c_double)
        ok = self.lib.engine_mppi_plan(
            self.ptr,
            s0_c.ctypes.data_as(c_dp), w0_c.ctypes.data_as(c_dp),
            mean_c.ctypes.data_as(c_dp), pbest_c.ctypes.data_as(c_dp),
            H, int(N1), int(N2), int(N3), int(K_rk4), int(iters), int(exec_steps),
            float(temp), float(sigma), float(term_eff), int(k_vx),
            float(max_jv), float(jv_soft), float(jv_weight), float(pen_thresh), float(pen_weight),
            best_U.ctypes.data_as(c_dp), ctypes.byref(best_sc),
        )
        return mean_c, pbest_c, best_U, float(best_sc.value), bool(ok)

    def close(self):
        if self.ptr:
            self.lib.engine_destroy(self.ptr)
            self.ptr = None


def audit_newton_rk4(acts, xml):
    """Verify Newton's 1st law (dvx_com_airborne vs dvx_com_contact) and windowed-40 RK4 dt=0.005."""
    env = gym.make("HalfCheetah-v4")
    env.reset(seed=1)
    m = env.unwrapped.model
    d = env.unwrapped.data
    mujoco.mj_subtreeVel(m, d)
    prev_vx = float(d.subtree_linvel[1, 0])
    dvx_air, dvx_con, n_air, n_con = 0.0, 0.0, 0, 0
    states = []
    ret = 0.0
    for a in acts:
        states.append((np.concatenate([d.qpos, d.qvel]).copy(), d.qacc_warmstart.copy()))
        d.ctrl[:] = a
        x0 = d.qpos[0]
        for _ in range(FRAME_SKIP):
            mujoco.mj_step(m, d)
            mujoco.mj_subtreeVel(m, d)
            vx = float(d.subtree_linvel[1, 0])
            if d.ncon == 0:
                dvx_air += vx - prev_vx
                n_air += 1
            else:
                dvx_con += vx - prev_vx
                n_con += 1
            prev_vx = vx
        ret += (d.qpos[0] - x0) / DT - CTRL_W * float(np.sum(np.clip(a, -1, 1) ** 2))
    env.close()

    # Windowed-40 RK4 dt=0.005 check
    mr = mujoco.MjModel.from_xml_path(xml)
    mr.opt.integrator = mujoco.mjtIntegrator.mjINT_RK4
    mr.opt.timestep = 0.005
    dr = mujoco.MjData(mr)
    w40_rk4 = 0.0
    for idx in range(0, len(acts), 40):
        A = acts[idx:idx + 40]
        st, wm = states[idx]
        dr.qpos[:], dr.qvel[:], dr.qacc_warmstart[:] = st[:NQ], st[NQ:], wm
        dr.time = 0.0
        x_start = dr.qpos[0]
        for u in A:
            dr.ctrl[:] = u
            mujoco.mj_step(mr, dr, FRAME_SKIP * 2)
        w40_rk4 += (dr.qpos[0] - x_start) / DT - CTRL_W * float(np.sum(A ** 2))

    tot_dvx = dvx_air + dvx_con
    return {
        "dvx_com_airborne": round(dvx_air, 3),
        "dvx_com_contact": round(dvx_con, 3),
        "airborne_dvx_frac": round(dvx_air / max(abs(tot_dvx), 1e-6), 4),
        "airborne_substep_frac": round(n_air / max(n_air + n_con, 1), 3),
        "windowed40_rk4_h2": round(w40_rk4, 2),
        "windowed40_rk4_h2_ratio": round(w40_rk4 / max(ret, 1e-6), 4),
    }


def run_segment(eng, H, N1, N2, N3, K_rk4, iters, first_iters, exec_steps,
                temp, sigma, term_steps, k_vx, max_jv, jv_soft, jv_weight,
                pen_thresh, pen_weight, total_steps=1000, init_acts=None,
                writer=None, label="main"):
    env = gym.make("HalfCheetah-v4")
    env.reset(seed=1)
    acts, rews = [], []
    if init_acts is not None:
        for idx, a in enumerate(init_acts):
            _, rwd, _, _, info = env.step(a)
            acts.append(a.copy())
            rews.append(float(rwd))
            if writer is not None:
                d = env.unwrapped.data
                writer.add_scalar("planner/cumulative_return", sum(rews), idx)
                writer.add_scalar("planner/step_reward", float(rwd), idx)
                writer.add_scalar("planner/x_velocity", float(info["x_velocity"]), idx)
                writer.add_scalar("planner/pitch_rad", float(d.qpos[2]), idx)
                writer.add_scalar("planner/pitch_rate", float(d.qvel[2]), idx)

    t = len(acts)
    mean = np.zeros((H, NU), dtype=np.float64)
    pbest = np.zeros((H, NU), dtype=np.float64)
    fallbacks, t0 = 0, time.time()
    next_log = ((t // 100) + 1) * 100

    while t < total_steps:
        s0, w0 = env_state(env)
        H_eff = min(H, 1000 - t)
        term_eff = min(term_steps, max(0, 1000 - t - H_eff))
        n_iters = first_iters if t == 0 else iters

        mean_t, pbest_t, best_U, _, ok = eng.plan(
            s0, w0, mean[:H_eff], pbest[:H_eff],
            N1, N2, N3, K_rk4, n_iters, exec_steps,
            temp, sigma, term_eff, k_vx, max_jv, jv_soft, jv_weight, pen_thresh, pen_weight,
        )
        if not ok:
            fallbacks += 1

        step_k = min(exec_steps, H_eff, total_steps - t)
        for j in range(step_k):
            a = np.clip(best_U[j], -1.0, 1.0)
            _, rwd, _, _, info = env.step(a)
            acts.append(a.copy())
            rews.append(float(rwd))
            if writer is not None:
                d = env.unwrapped.data
                writer.add_scalar("planner/cumulative_return", sum(rews), t + j)
                writer.add_scalar("planner/step_reward", float(rwd), t + j)
                writer.add_scalar("planner/x_velocity", float(info["x_velocity"]), t + j)
                writer.add_scalar("planner/pitch_rad", float(d.qpos[2]), t + j)
                writer.add_scalar("planner/pitch_rate", float(d.qvel[2]), t + j)
        t += step_k
        if writer is not None and t % 50 == 0:
            writer.flush()

        if H_eff > step_k:
            tail_b = np.repeat(0.5 * best_U[-1:], step_k, axis=0)
            tail_m = np.repeat(0.5 * mean_t[-1:], step_k, axis=0)
            pbest = np.concatenate([best_U[step_k:], tail_b], axis=0)
            mean = np.concatenate([mean_t[step_k:], tail_m], axis=0)
        else:
            pbest = best_U
            mean = mean_t

        if t >= next_log or t >= total_steps:
            d = env.unwrapped.data
            print(
                f"  [{label}] t={t:4d} ret={sum(rews):8.1f} vx100={sum(rews[-100:])/min(100,len(rews)):5.2f} "
                f"vx={d.qvel[0]:5.1f} wy={d.qvel[2]:5.1f} fb={fallbacks} {time.time()-t0:5.1f}s",
                flush=True,
            )
            if label == "main" and t >= 300 and sum(rews) < 1800.0:
                print(f"  [autocull] ret={sum(rews):.1f} < 1800 at t={t}; aborting early.", flush=True)
                break
            next_log += 100

    d = env.unwrapped.data
    mujoco.mj_subtreeVel(env.unwrapped.model, d)
    vx_com_end = float(d.subtree_linvel[1, 0])
    env.close()
    return np.asarray(acts, dtype=np.float64), float(sum(rews)), vx_com_end, fallbacks, time.time() - t0


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tag", default="v10")
    p.add_argument("--H", type=int, default=40)
    p.add_argument("--N1", type=int, default=3072)
    p.add_argument("--N2", type=int, default=768)
    p.add_argument("--N3", type=int, default=256)
    p.add_argument("--K-rk4", type=int, default=64)
    p.add_argument("--iters", type=int, default=4)
    p.add_argument("--first-iters", type=int, default=20)
    p.add_argument("--exec-steps", type=int, default=2)
    p.add_argument("--n-beams", type=int, default=3)
    p.add_argument("--beam-steps", type=int, default=150)
    p.add_argument("--temp", type=float, default=0.25)
    p.add_argument("--sigma", type=float, default=0.65)
    p.add_argument("--term-steps", type=float, default=20.0)
    p.add_argument("--k-vx", type=int, default=8)
    p.add_argument("--max-jv", type=float, default=50.0)
    p.add_argument("--jv-soft", type=float, default=42.0)
    p.add_argument("--jv-weight", type=float, default=0.5)
    p.add_argument("--pen-thresh", type=float, default=0.045)
    p.add_argument("--pen-weight", type=float, default=2000.0)
    p.add_argument("--threads", type=int, default=12)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--out", default=HERE)
    a = p.parse_args()

    t_all = time.time()
    xml = _xml_path()
    name = f"{a.tag}_rk4_H{a.H}_N{a.N1}_I{a.iters}_B{a.n_beams}_T{int(a.term_steps)}"
    tb_dir = os.path.join("runs", f"HalfCheetah-v4__hc_ceiling_{name}__1__{int(time.time())}")
    print(f"TensorBoard dir: {tb_dir}", flush=True)
    writer = SummaryWriter(tb_dir)

    best_pref = None
    if a.n_beams > 1:
        best_sc = -np.inf
        for b in range(a.n_beams):
            eng_b = RK4CEngine(xml, a.threads, a.N1, a.H, a.seed * 100 + b)
            try:
                pa, pr, pvx, _, ps = run_segment(
                    eng_b, a.H, a.N1 // 2, a.N2 // 2, a.N3 // 2, max(48, a.K_rk4),
                    max(2, a.iters - 1), a.first_iters, a.exec_steps,
                    a.temp, a.sigma + 0.05 * b, a.term_steps, a.k_vx,
                    a.max_jv, a.jv_soft, a.jv_weight, a.pen_thresh, a.pen_weight,
                    total_steps=a.beam_steps, label=f"beam{b}",
                )
            finally:
                eng_b.close()
            sc = pr + 40.0 * pvx
            print(f"  -> beam{b} score={sc:.1f} (ret={pr:.1f}, vx_com={pvx:.1f}, {ps:.1f}s)", flush=True)
            if sc > best_sc:
                best_sc = sc
                best_pref = pa

    eng = RK4CEngine(xml, a.threads, a.N1, a.H, a.seed * 100 + 99)
    try:
        acts, ret, _, nfb, secs = run_segment(
            eng, a.H, a.N1, a.N2, a.N3, a.K_rk4, a.iters, a.first_iters, a.exec_steps,
            a.temp, a.sigma, a.term_steps, a.k_vx,
            a.max_jv, a.jv_soft, a.jv_weight, a.pen_thresh, a.pen_weight,
            total_steps=1000, init_acts=best_pref, writer=writer, label="main",
        )
    finally:
        eng.close()

    writer.flush()
    writer.close()
    np.save(os.path.join(a.out, f"actions_{name}.npy"), acts)
    val = validate(acts, xml)
    rk4_audit = audit_newton_rk4(acts, xml)
    res = {
        "name": name, "tb_dir": tb_dir, "H": a.H, "N1": a.N1, "N2": a.N2, "N3": a.N3,
        "K_rk4": a.K_rk4, "iters": a.iters, "exec_steps": a.exec_steps,
        "n_beams": a.n_beams, "term_steps": a.term_steps, "threads": a.threads,
        "exec_return": ret, "fallbacks": nfb, "total_seconds": round(time.time() - t_all, 2),
        **val, **rk4_audit,
    }
    with open(os.path.join(a.out, f"results_{name}.json"), "w") as f:
        json.dump(res, f, indent=1)
    print(json.dumps(res, indent=1), flush=True)


if __name__ == "__main__":
    main()

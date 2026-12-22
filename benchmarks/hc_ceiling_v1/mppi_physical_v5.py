"""HalfCheetah-v4 PHYSICAL ceiling: C+OpenMP Closed-Loop Active Sep-CMA-ES + Residual MPPI (v5).

Breakthrough over open-loop shooting (v3/v4):
  * Stage 1 (C+OpenMP Active Sep-CMA-ES): optimizes a compact closed-loop MLP
    (18 -> H1 -> 6, default H1=20 -> 506 params, fan-in scaled, per-group physical obs
    scaling with sin/cos(pitch)) directly inside the C mj_step loop (~300+ full 1000-step
    episodes/sec on 8 CPUs).
    - Multi-start screening at H=300 escapes mediocre scoot/gallop local minima.
    - Full H=1000 optimization scores top-K (K >= popsize/2) at both h=0.01 and h=0.005
      via min(R_c, R_f), strictly capping unchecked candidates below verified ones so
      h=0.01 exploits can never leapfrog physical policies.
  * Stage 2 (Policy-Guided Closed-Loop Residual iCEM, optional polish):
    applies residual perturbations dU[H_ctrl, 6] on top of pi_theta while pi_theta closes
    the loop over the remaining horizon, verifying realized actions open-loop at h=0.005.
    Keeps max(Stage 1, Stage 2).
  * Live TensorBoard logging to runs/HalfCheetah-v4__hc_ceiling_<name>__1__<ts>/ during
    Stage 1 (es/*) and full trajectory replay (planner/* matching tb_export_v2.py).
"""
import argparse
import ctypes
import json
import os
import subprocess
import time

import cma
import gymnasium as gym
import mujoco
import numpy as np
from torch.utils.tensorboard import SummaryWriter

from benchmarks.hc_ceiling_v1.mppi_physical_v4 import (
    _xml_path, env_state, sample_mixed_noise, validate,
)

FRAME_SKIP, DT, CTRL_W = 5, 0.05, 0.1
NQ, NV, NU, OBS_DIM = 9, 9, 6, 18
HERE = os.path.dirname(os.path.abspath(__file__))


def _load_c_lib():
    c_src = os.path.join(HERE, "hc_policy_v5.c")
    so_path = os.path.join(HERE, "libhc_policy_v5.so")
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
    c_ip = ctypes.POINTER(ctypes.c_int)

    lib.engine_create.argtypes = [ctypes.c_char_p, ctypes.c_int]
    lib.engine_create.restype = ctypes.c_void_p
    lib.engine_destroy.argtypes = [ctypes.c_void_p]
    lib.engine_destroy.restype = None

    lib.engine_eval_policies.argtypes = [
        ctypes.c_void_p, ctypes.c_int, c_dp, c_dp, c_dp,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
        c_dp, c_dp, c_dp, c_dp, c_ip,
    ]
    lib.engine_rollout_policy_actions.argtypes = [
        ctypes.c_void_p, c_dp, c_dp, c_dp, ctypes.c_int, ctypes.c_int, c_dp,
    ]
    lib.engine_eval_residual.argtypes = [
        ctypes.c_void_p, c_dp, c_dp, c_dp, ctypes.c_int, c_dp,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
        c_dp, c_dp, c_dp, c_dp, c_dp, c_ip,
    ]
    lib.engine_eval_openloop_fine.argtypes = [
        ctypes.c_void_p, c_dp, c_dp, c_dp,
        ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
        c_dp, c_dp, c_ip,
    ]
    return lib


class PolicyCEngine:
    def __init__(self, xml_path, nthreads):
        self.lib = _load_c_lib()
        self.ptr = self.lib.engine_create(xml_path.encode(), int(nthreads))
        if not self.ptr:
            raise RuntimeError("engine_create failed")

    def eval_policies(self, is_fine, s0, w0, thetas, H1, H, k_vx, term_eff, max_jv, pen_thresh, pen_weight):
        N, D = thetas.shape
        th_c = np.ascontiguousarray(thetas, dtype=np.float64)
        s0_c = np.ascontiguousarray(s0[:NQ + NV], dtype=np.float64)
        w0_c = np.ascontiguousarray(w0[:NV], dtype=np.float64)
        Rv = np.empty(N, dtype=np.float64)
        Rr = np.empty(N, dtype=np.float64)
        jv = np.empty(N, dtype=np.float64)
        md = np.empty(N, dtype=np.float64)
        ok = np.empty(N, dtype=np.int32)
        c_dp, c_ip = ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_int)
        self.lib.engine_eval_policies(
            self.ptr, int(is_fine),
            s0_c.ctypes.data_as(c_dp), w0_c.ctypes.data_as(c_dp), th_c.ctypes.data_as(c_dp),
            N, D, int(H1), int(H), int(k_vx),
            float(term_eff), float(max_jv), float(pen_thresh), float(pen_weight),
            Rv.ctypes.data_as(c_dp), Rr.ctypes.data_as(c_dp),
            jv.ctypes.data_as(c_dp), md.ctypes.data_as(c_dp), ok.ctypes.data_as(c_ip),
        )
        return Rv, Rr, jv, md, ok

    def rollout_actions(self, s0, w0, theta, H1, H):
        s0_c = np.ascontiguousarray(s0[:NQ + NV], dtype=np.float64)
        w0_c = np.ascontiguousarray(w0[:NV], dtype=np.float64)
        th_c = np.ascontiguousarray(theta, dtype=np.float64)
        U = np.empty((H, NU), dtype=np.float64)
        c_dp = ctypes.POINTER(ctypes.c_double)
        self.lib.engine_rollout_policy_actions(
            self.ptr, s0_c.ctypes.data_as(c_dp), w0_c.ctypes.data_as(c_dp),
            th_c.ctypes.data_as(c_dp), int(H1), int(H), U.ctypes.data_as(c_dp),
        )
        return U

    def eval_residual(self, s0, w0, theta, H1, dU, H, k_vx, term_eff, max_jv, pen_thresh, pen_weight):
        N, H_ctrl, _ = dU.shape
        s0_c = np.ascontiguousarray(s0[:NQ + NV], dtype=np.float64)
        w0_c = np.ascontiguousarray(w0[:NV], dtype=np.float64)
        th_c = np.ascontiguousarray(theta, dtype=np.float64)
        dU_c = np.ascontiguousarray(dU, dtype=np.float64)
        U_real = np.empty((N, H, NU), dtype=np.float64)
        Rv = np.empty(N, dtype=np.float64)
        Rr = np.empty(N, dtype=np.float64)
        jv = np.empty(N, dtype=np.float64)
        md = np.empty(N, dtype=np.float64)
        ok = np.empty(N, dtype=np.int32)
        c_dp, c_ip = ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_int)
        self.lib.engine_eval_residual(
            self.ptr, s0_c.ctypes.data_as(c_dp), w0_c.ctypes.data_as(c_dp),
            th_c.ctypes.data_as(c_dp), int(H1), dU_c.ctypes.data_as(c_dp),
            N, H_ctrl, int(H), int(k_vx),
            float(term_eff), float(max_jv), float(pen_thresh), float(pen_weight),
            U_real.ctypes.data_as(c_dp), Rv.ctypes.data_as(c_dp), Rr.ctypes.data_as(c_dp),
            jv.ctypes.data_as(c_dp), md.ctypes.data_as(c_dp), ok.ctypes.data_as(c_ip),
        )
        return U_real, Rv, Rr, jv, md, ok

    def eval_openloop_fine(self, s0, w0, U, k_vx, term_eff, max_jv, pen_thresh, pen_weight):
        N, H, _ = U.shape
        s0_c = np.ascontiguousarray(s0[:NQ + NV], dtype=np.float64)
        w0_c = np.ascontiguousarray(w0[:NV], dtype=np.float64)
        U_c = np.ascontiguousarray(U, dtype=np.float64)
        Rv = np.empty(N, dtype=np.float64)
        Rr = np.empty(N, dtype=np.float64)
        ok = np.empty(N, dtype=np.int32)
        c_dp, c_ip = ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_int)
        self.lib.engine_eval_openloop_fine(
            self.ptr, s0_c.ctypes.data_as(c_dp), w0_c.ctypes.data_as(c_dp),
            U_c.ctypes.data_as(c_dp), N, H, int(k_vx),
            float(term_eff), float(max_jv), float(pen_thresh), float(pen_weight),
            Rv.ctypes.data_as(c_dp), Rr.ctypes.data_as(c_dp), ok.ctypes.data_as(c_ip),
        )
        return Rv, Rr, ok

    def close(self):
        if self.ptr:
            self.lib.engine_destroy(self.ptr)
            self.ptr = None


def eval_batch_dt_robust(eng, s0, w0, thetas, H1, H, K_fine, k_vx, term_eff, max_jv, pen_thresh, pen_weight):
    """Evaluate all N at h=0.01, top-K at h=0.005, and cap unchecked below verified."""
    N = len(thetas)
    Rv_c, Rr_c, jv_c, md_c, ok_c = eng.eval_policies(
        False, s0, w0, thetas, H1, H, k_vx, term_eff, max_jv, pen_thresh, pen_weight
    )
    K = min(K_fine, N)
    top = np.argsort(-Rv_c)[:K]
    Rv_f, Rr_f, jv_f, md_f, ok_f = eng.eval_policies(
        True, s0, w0, thetas[top], H1, H, k_vx, term_eff, max_jv, pen_thresh, pen_weight
    )
    both_ok = ok_c[top].astype(bool) & ok_f.astype(bool)
    rob_top = np.minimum(Rv_c[top], Rv_f)
    raw_top = np.where(both_ok, np.minimum(Rr_c[top], Rr_f), -1e9)

    # Strictly cap unchecked candidates below the worst verified feasible candidate
    scores = Rv_c.copy()
    if both_ok.any():
        floor_cap = float(rob_top[both_ok].min()) - 1.0
        scores = np.minimum(scores, floor_cap)
    scores[top] = rob_top

    best_local = int(np.argmax(rob_top))
    best_idx = int(top[best_local])
    return (
        scores,
        float(rob_top[best_local]),
        float(raw_top[best_local]),
        float(Rr_c[best_idx]),
        float(Rr_f[best_local]),
        bool(both_ok[best_local]),
        best_idx,
    )


def run_sep_cma(eng, s0, w0, H1, H, popsize, K_fine, sigma0, time_budget,
                term_eff, max_jv, pen_thresh, pen_weight, seed,
                x0=None, phase_label="main"):
    D = H1 * OBS_DIM + H1 + NU * H1 + NU
    if x0 is None:
        x0 = np.zeros(D, dtype=np.float64)
    opts = {
        "CMA_diagonal": True,
        "CMA_active": True,
        "popsize": popsize,
        "seed": int(seed),
        "verbose": -9,
    }
    es = cma.CMAEvolutionStrategy(x0, sigma0, opts)
    t0 = time.time()
    best_rob = -np.inf
    best_raw_min = -np.inf
    best_raw_c = -np.inf
    best_raw_f = -np.inf
    best_theta = x0.copy()
    gen = 0

    while (time.time() - t0) < time_budget:
        xs = np.asarray(es.ask(), dtype=np.float64)
        scores, g_rob, g_raw_min, g_rc, g_rf, g_ok, best_idx = eval_batch_dt_robust(
            eng, s0, w0, xs, H1, H, K_fine, 10, term_eff, max_jv, pen_thresh, pen_weight
        )
        es.tell(xs, (-scores).tolist())
        gen += 1

        if g_ok and g_rob > best_rob:
            best_rob = g_rob
            best_raw_min = g_raw_min
            best_raw_c = g_rc
            best_raw_f = g_rf
            best_theta = xs[best_idx].copy()

        if gen % 20 == 0 or (time.time() - t0) >= time_budget:
            el = time.time() - t0
            print(
                f"  [{phase_label} s={seed}] gen={gen:4d} {el:5.1f}s "
                f"best_min_dt={best_raw_min:8.1f} (c={best_raw_c:8.1f} f={best_raw_f:8.1f}) "
                f"sigma={es.sigma:.3f}",
                flush=True,
            )

    return best_theta, best_rob, best_raw_min, best_raw_c


def run_residual_polish(eng, theta, H1, H, H_ctrl, N, iters, K_fine, E, sigma_res,
                        exec_steps, term_steps, max_jv, pen_thresh, pen_weight, seed, time_budget):
    env = gym.make("HalfCheetah-v4")
    env.reset(seed=1)
    rng = np.random.default_rng(seed)
    mean_du = np.zeros((H_ctrl, NU), dtype=np.float64)
    acts, rews, t0 = [], [], time.time()
    t = 0
    next_log = 200

    while t < 1000:
        if (time.time() - t0) > time_budget:
            # Out of polish budget: finish episode with base policy
            s0, w0 = env_state(env)
            rem = 1000 - t
            U_rem = eng.rollout_actions(s0, w0, theta, H1, rem)
            for j in range(rem):
                a = np.clip(U_rem[j], -1.0, 1.0)
                _, rwd, _, _, _ = env.step(a)
                acts.append(a.copy())
                rews.append(float(rwd))
            break

        s0, w0 = env_state(env)
        H_eff = min(H, 1000 - t)
        Hc_eff = min(H_ctrl, H_eff)
        term_eff = min(term_steps, max(0, 1000 - t - H_eff))
        mean_t = mean_du[:Hc_eff].copy()
        std_t = np.full((Hc_eff, NU), sigma_res, dtype=np.float64)

        best_score = -np.inf
        best_U_real = None
        best_dU = None

        for it in range(iters):
            n_samp = max(0, N - 2)
            noise = sample_mixed_noise(rng, n_samp, Hc_eff, NU)
            dU_samp = mean_t[None] + noise * std_t[None]
            dU = np.concatenate([
                np.zeros((1, Hc_eff, NU), dtype=np.float64),  # exact base policy
                mean_t[None],
                dU_samp,
            ], axis=0)

            U_real, Rv_c, _, jv_c, _, ok_c = eng.eval_residual(
                s0, w0, theta, H1, dU, H_eff, 8, term_eff, max_jv, pen_thresh, pen_weight
            )
            feas = np.flatnonzero(ok_c)
            if len(feas) == 0:
                top = np.argsort(jv_c)[:min(K_fine, len(dU))]
            elif len(feas) <= K_fine:
                top = feas
            else:
                part = np.argpartition(-Rv_c[feas], K_fine - 1)[:K_fine]
                top = feas[part]

            Rv_f, _, ok_f = eng.eval_openloop_fine(
                s0, w0, U_real[top], 8, term_eff, max_jv, pen_thresh, pen_weight
            )
            good = ok_c[top].astype(bool) & ok_f.astype(bool)
            rob = np.where(good, np.minimum(Rv_c[top], Rv_f), -np.inf)
            order = np.argsort(-rob)
            valid = order[np.isfinite(rob[order])]
            if len(valid) == 0:
                continue

            if rob[valid[0]] > best_score:
                best_score = float(rob[valid[0]])
                best_U_real = U_real[top[valid[0]]].copy()
                best_dU = dU[top[valid[0]]].copy()

            elites = dU[top[valid[:min(E, len(valid))]]]
            mean_t = 0.5 * mean_t + 0.5 * elites.mean(axis=0)
            if len(elites) >= 2:
                std_t = np.maximum(0.05, 0.5 * std_t + 0.5 * elites.std(axis=0))

        if best_U_real is None:
            best_U_real = eng.rollout_actions(s0, w0, theta, H1, H_eff)
            best_dU = np.zeros((Hc_eff, NU), dtype=np.float64)

        step_k = min(exec_steps, H_eff)
        for j in range(step_k):
            a = np.clip(best_U_real[j], -1.0, 1.0)
            _, rwd, _, _, _ = env.step(a)
            acts.append(a.copy())
            rews.append(float(rwd))
        t += step_k

        if Hc_eff > step_k:
            mean_du = np.concatenate([best_dU[step_k:], np.zeros((step_k, NU))], axis=0)
        else:
            mean_du = np.zeros((H_ctrl, NU), dtype=np.float64)

        if t >= next_log:
            print(
                f"  [polish] t={t:4d} ret={sum(rews):8.1f} vx200={sum(rews[-200:])/200:5.2f} "
                f"{time.time()-t0:5.1f}s",
                flush=True,
            )
            next_log += 200

    env.close()
    return np.asarray(acts, dtype=np.float64), float(sum(rews)), time.time() - t0


def log_trajectory_tb(writer, acts):
    env = gym.make("HalfCheetah-v4")
    env.reset(seed=1)
    ret = 0.0
    for t, a in enumerate(acts):
        _, r, term, trunc, info = env.step(a)
        ret += r
        d = env.unwrapped.data
        writer.add_scalar("planner/cumulative_return", ret, t)
        writer.add_scalar("planner/step_reward", r, t)
        writer.add_scalar("planner/x_velocity", info["x_velocity"], t)
        writer.add_scalar("planner/pitch_rad", float(d.qpos[2]), t)
        writer.add_scalar("planner/pitch_rate", float(d.qvel[2]), t)
        if term or trunc:
            break
    env.close()
    writer.flush()
    return ret


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tag", default="v5")
    p.add_argument("--H1", type=int, default=20)
    p.add_argument("--popsize", type=int, default=96)
    p.add_argument("--K-fine", type=int, default=48)
    p.add_argument("--sigma0", type=float, default=2.0)
    p.add_argument("--sigma-main", type=float, default=0.5)
    p.add_argument("--n-restarts", type=int, default=4)
    p.add_argument("--screen-secs", type=float, default=15.0)
    p.add_argument("--main-secs", type=float, default=165.0)
    p.add_argument("--polish-secs", type=float, default=45.0)
    p.add_argument("--max-jv", type=float, default=50.0)
    p.add_argument("--pen-thresh", type=float, default=0.045)
    p.add_argument("--pen-weight", type=float, default=2000.0)
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--out", default=HERE)
    a = p.parse_args()

    t_start = time.time()
    xml = _xml_path()
    name = f"{a.tag}_H1{a.H1}_P{a.popsize}_s{a.seed}"
    tb_dir = os.path.join("runs", f"HalfCheetah-v4__hc_ceiling_{name}__1__{int(time.time())}")

    env = gym.make("HalfCheetah-v4")
    env.reset(seed=1)
    s0, w0 = env_state(env)
    env.close()

    eng = PolicyCEngine(xml, a.threads)
    try:
        # Phase 1a: Multi-start screening at H=300
        best_screen_theta = None
        best_screen_score = -np.inf
        for r in range(a.n_restarts):
            th, rob, raw_min, raw_c = run_sep_cma(
                eng, s0, w0, a.H1, 300, a.popsize, a.K_fine, a.sigma0, a.screen_secs,
                term_eff=20.0, max_jv=a.max_jv, pen_thresh=a.pen_thresh, pen_weight=a.pen_weight,
                seed=a.seed * 100 + r, phase_label=f"screen{r}",
            )
            if rob > best_screen_score:
                best_screen_score = rob
                best_screen_theta = th.copy()

        # Phase 1b: Full H=1000 Active Sep-CMA-ES from best screened policy
        theta_main, _, raw_min_1, raw_c_1 = run_sep_cma(
            eng, s0, w0, a.H1, 1000, a.popsize, a.K_fine, a.sigma_main, a.main_secs,
            term_eff=0.0, max_jv=a.max_jv, pen_thresh=a.pen_thresh, pen_weight=a.pen_weight,
            seed=a.seed * 100 + 99, x0=best_screen_theta, phase_label="H1000",
        )
        acts_s1 = eng.rollout_actions(s0, w0, theta_main, a.H1, 1000)
        val_s1 = validate(acts_s1, xml)
        print(f"Stage 1 gym_return={val_s1['gym_return']:.1f} h2={val_s1['windowed40_h2']:.1f} "
              f"h4={val_s1['windowed40_h4']:.1f} max_jv={val_s1['max_joint_speed']:.1f}", flush=True)

        # Phase 2: Optional closed-loop residual polish (keep best of Stage 1 vs Stage 2)
        best_acts, best_val, best_stage = acts_s1, val_s1, "stage1_policy"
        if a.polish_secs > 5.0:
            acts_s2, ret_s2, secs_s2 = run_residual_polish(
                eng, theta_main, a.H1, H=40, H_ctrl=16, N=384, iters=2, K_fine=48, E=16,
                sigma_res=0.25, exec_steps=2, term_steps=10.0,
                max_jv=a.max_jv, pen_thresh=a.pen_thresh, pen_weight=a.pen_weight,
                seed=a.seed * 100 + 777, time_budget=a.polish_secs,
            )
            val_s2 = validate(acts_s2, xml)
            print(f"Stage 2 gym_return={val_s2['gym_return']:.1f} h2={val_s2['windowed40_h2']:.1f} "
                  f"h4={val_s2['windowed40_h4']:.1f} ({secs_s2:.1f}s)", flush=True)
            if (val_s2["gym_return"] > val_s1["gym_return"]
                    and val_s2["windowed40_h2_ratio"] >= 0.85
                    and val_s2["max_joint_speed"] <= a.max_jv + 1.0):
                best_acts, best_val, best_stage = acts_s2, val_s2, "stage2_polish"
    finally:
        eng.close()

    writer = SummaryWriter(tb_dir)
    log_trajectory_tb(writer, best_acts)
    writer.close()
    print(f"TensorBoard dir: {tb_dir}", flush=True)

    np.save(os.path.join(a.out, f"actions_{name}.npy"), best_acts)
    np.save(os.path.join(a.out, f"theta_{name}.npy"), theta_main)
    res = {
        "name": name, "tb_dir": tb_dir, "best_stage": best_stage,
        "stage1_gym_return": val_s1["gym_return"],
        "H1": a.H1, "popsize": a.popsize, "K_fine": a.K_fine, "threads": a.threads,
        "total_seconds": round(time.time() - t_start, 2), **best_val,
    }
    with open(os.path.join(a.out, f"results_{name}.json"), "w") as f:
        json.dump(res, f, indent=1)
    print(json.dumps(res, indent=1), flush=True)


if __name__ == "__main__":
    main()

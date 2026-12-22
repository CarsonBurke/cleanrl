"""HalfCheetah-v4 PHYSICAL ceiling: C+OpenMP Successive-Halving DT-Robust MPPI (v6).

Builds directly on why v3A reached 19.3k (32.7 m/s in t=800..999) while fixing all four
of its root bottlenecks:
  1. Native C+OpenMP Successive-Halving rollout engine (hc_rollout_v6.c):
     Stage 1 rolls out N1 plans for H1=H/2 steps and saves exact MuJoCo state;
     Stage 2 resumes the top N2 survivors from t=H1 to H with zero redundant sim;
     Stage 3 verifies the top K survivors at h=0.005 (min(R_c, R_f)).
  2. Dual-center MPPI proposals: 50% centered on the MPPI softmax mean, 50% centered
     on prev_best (sharp bang-bang elite), with 70% white + 30% mild correlated noise.
  3. Soft penetration penalty beyond 4.5 cm inside C (eliminates v3A's 310 fallbacks).
  4. Live TensorBoard logging using only the standard planner/* tags (matching tb_export_v2.py).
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

from benchmarks.hc_ceiling_v1.mppi_physical_v4 import (
    _xml_path, env_state, sample_colored_noise, validate,
)

NQ, NV, NU, STATE_DIM = 9, 9, 6, 27
HERE = os.path.dirname(os.path.abspath(__file__))


def _load_c_lib():
    c_src = os.path.join(HERE, "hc_rollout_v6.c")
    so_path = os.path.join(HERE, "libhc_rollout_v6.so")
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

    lib.engine_eval_stage1.argtypes = [
        ctypes.c_void_p, c_dp, c_dp, c_dp,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
        c_dp, c_dp, c_dp, c_ip,
    ]
    lib.engine_eval_stage2.argtypes = [
        ctypes.c_void_p, ctypes.c_double, c_dp, c_dp, c_dp, c_ip,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
        c_dp, c_dp, c_ip,
    ]
    lib.engine_eval_fine.argtypes = [
        ctypes.c_void_p, c_dp, c_dp, c_dp,
        ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
        c_dp, c_dp, c_ip,
    ]
    return lib


class HalvingCEngine:
    def __init__(self, xml_path, nthreads):
        self.lib = _load_c_lib()
        self.ptr = self.lib.engine_create(xml_path.encode(), int(nthreads))
        if not self.ptr:
            raise RuntimeError("engine_create failed")

    def eval_halving(self, s0, w0, U, N2, K_fine, k_vx, term_eff, max_jv, pen_thresh, pen_weight):
        N1, H, _ = U.shape
        U_c = np.ascontiguousarray(U, dtype=np.float64)
        s0_c = np.ascontiguousarray(s0[:NQ + NV], dtype=np.float64)
        w0_c = np.ascontiguousarray(w0[:NV], dtype=np.float64)
        c_dp, c_ip = ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_int)

        if H >= 12 and N2 < N1:
            H1 = H // 2
            mid_state = np.empty((N1, STATE_DIM), dtype=np.float64)
            mid_acc = np.empty((N1, 4), dtype=np.float64)
            score_mid = np.empty(N1, dtype=np.float64)
            ok1 = np.empty(N1, dtype=np.int32)
            term_mid = max(10.0, term_eff)
            self.lib.engine_eval_stage1(
                self.ptr, s0_c.ctypes.data_as(c_dp), w0_c.ctypes.data_as(c_dp), U_c.ctypes.data_as(c_dp),
                N1, H, H1, min(5, H1), float(term_mid), float(max_jv), float(pen_thresh), float(pen_weight),
                mid_state.ctypes.data_as(c_dp), mid_acc.ctypes.data_as(c_dp),
                score_mid.ctypes.data_as(c_dp), ok1.ctypes.data_as(c_ip),
            )
            feas1 = np.flatnonzero(ok1)
            if len(feas1) == 0:
                surv = np.arange(min(N2, N1), dtype=np.int32)
            elif len(feas1) <= N2:
                surv = feas1.astype(np.int32)
            else:
                part = np.argpartition(-score_mid[feas1], N2 - 1)[:N2]
                surv = feas1[part].astype(np.int32)
            # Always keep slots 0 (mean) and 1 (prev_best) if feasible
            for must in (0, 1):
                if must < N1 and ok1[must] and must not in surv:
                    surv[-1 - must] = must

            Rv2 = np.empty(len(surv), dtype=np.float64)
            Rr2 = np.empty(len(surv), dtype=np.float64)
            ok2 = np.empty(len(surv), dtype=np.int32)
            self.lib.engine_eval_stage2(
                self.ptr, float(s0_c[0]), U_c.ctypes.data_as(c_dp),
                mid_state.ctypes.data_as(c_dp), mid_acc.ctypes.data_as(c_dp),
                surv.ctypes.data_as(c_ip), len(surv), H, H1, int(k_vx),
                float(term_eff), float(max_jv), float(pen_thresh), float(pen_weight),
                Rv2.ctypes.data_as(c_dp), Rr2.ctypes.data_as(c_dp), ok2.ctypes.data_as(c_ip),
            )
        else:
            # Near episode end (H < 12): evaluate all directly via stage1
            mid_state = np.empty((N1, STATE_DIM), dtype=np.float64)
            mid_acc = np.empty((N1, 4), dtype=np.float64)
            Rv2 = np.empty(N1, dtype=np.float64)
            ok2 = np.empty(N1, dtype=np.int32)
            self.lib.engine_eval_stage1(
                self.ptr, s0_c.ctypes.data_as(c_dp), w0_c.ctypes.data_as(c_dp), U_c.ctypes.data_as(c_dp),
                N1, H, H, int(k_vx), float(term_eff), float(max_jv), float(pen_thresh), float(pen_weight),
                mid_state.ctypes.data_as(c_dp), mid_acc.ctypes.data_as(c_dp),
                Rv2.ctypes.data_as(c_dp), ok2.ctypes.data_as(c_ip),
            )
            surv = np.arange(N1, dtype=np.int32)

        feas2 = np.flatnonzero(ok2)
        if len(feas2) == 0:
            return U_c[:0], np.empty(0), np.empty(0, dtype=bool)
        if len(feas2) <= K_fine:
            top_local = feas2
        else:
            part = np.argpartition(-Rv2[feas2], K_fine - 1)[:K_fine]
            top_local = feas2[part]

        top_idx = surv[top_local]
        U_top = np.ascontiguousarray(U_c[top_idx], dtype=np.float64)
        Rv_f = np.empty(len(top_idx), dtype=np.float64)
        Rr_f = np.empty(len(top_idx), dtype=np.float64)
        ok_f = np.empty(len(top_idx), dtype=np.int32)
        self.lib.engine_eval_fine(
            self.ptr, s0_c.ctypes.data_as(c_dp), w0_c.ctypes.data_as(c_dp), U_top.ctypes.data_as(c_dp),
            len(top_idx), H, int(k_vx), float(term_eff), float(max_jv), float(pen_thresh), float(pen_weight),
            Rv_f.ctypes.data_as(c_dp), Rr_f.ctypes.data_as(c_dp), ok_f.ctypes.data_as(c_ip),
        )
        good = ok_f.astype(bool)
        rob = np.where(good, np.minimum(Rv2[top_local], Rv_f), -np.inf)
        return U_top, rob, good

    def close(self):
        if self.ptr:
            self.lib.engine_destroy(self.ptr)
            self.ptr = None


def run_mppi_v6(eng, H, N1, N2, K_fine, iters, temp, sigma, term_steps, k_vx,
                max_jv, pen_thresh, pen_weight, exec_steps, seed, tb_dir, first_iters=20):
    env = gym.make("HalfCheetah-v4")
    env.reset(seed=1)
    rng = np.random.default_rng(seed)
    writer = SummaryWriter(tb_dir)

    mean = np.zeros((H, NU), dtype=np.float64)
    prev_best = np.zeros((H, NU), dtype=np.float64)
    acts, rews, t0 = [], [], time.time()
    fallbacks = 0
    t = 0
    next_log = 100

    while t < 1000:
        s0, w0 = env_state(env)
        H_eff = min(H, 1000 - t)
        term_eff = min(term_steps, max(0, 1000 - t - H_eff))
        mean_t = mean[:H_eff].copy()
        pbest_t = prev_best[:H_eff].copy()

        best_score = -np.inf
        best_U = None
        n_iters = first_iters if t == 0 else iters

        for it in range(n_iters):
            n_samp = N1 - 2
            n_corr = int(0.3 * n_samp)
            n_white = n_samp - n_corr
            noise = np.concatenate([
                rng.standard_normal((n_white, H_eff, NU)),
                sample_colored_noise(rng, n_corr, H_eff, NU, 0.8),
            ], axis=0) * sigma

            # Dual-center: half around mean_t, half around prev_best (sharp elite)
            half = n_samp // 2
            U_a = np.clip(mean_t[None] + noise[:half], -1.0, 1.0)
            U_b = np.clip(pbest_t[None] + noise[half:], -1.0, 1.0)
            U = np.concatenate([mean_t[None], pbest_t[None], U_a, U_b], axis=0)

            U_top, rob, good = eng.eval_halving(
                s0, w0, U, N2, K_fine, k_vx, term_eff, max_jv, pen_thresh, pen_weight
            )
            if not good.any():
                fallbacks += 1
                continue

            r = rob[good]
            Ug = U_top[good]
            idx_best = int(np.argmax(r))
            if r[idx_best] > best_score:
                best_score = float(r[idx_best])
                best_U = Ug[idx_best].copy()
                pbest_t = best_U.copy()

            w = np.exp((r - r.max()) / (temp * r.std() + 1e-8))
            mean_t = np.einsum("n,nhu->hu", w / w.sum(), Ug)

        if best_U is None:
            best_U = pbest_t.copy()
            fallbacks += 1

        step_k = min(exec_steps, H_eff)
        for j in range(step_k):
            a = np.clip(best_U[j], -1.0, 1.0)
            _, rwd, _, _, info = env.step(a)
            acts.append(a.copy())
            rews.append(float(rwd))
            d = env.unwrapped.data
            writer.add_scalar("planner/cumulative_return", sum(rews), t + j)
            writer.add_scalar("planner/step_reward", float(rwd), t + j)
            writer.add_scalar("planner/x_velocity", float(info["x_velocity"]), t + j)
            writer.add_scalar("planner/pitch_rad", float(d.qpos[2]), t + j)
            writer.add_scalar("planner/pitch_rate", float(d.qvel[2]), t + j)
        t += step_k

        if t % 50 == 0:
            writer.flush()

        if H_eff > step_k:
            tail_b = np.repeat(0.5 * best_U[-1:], step_k, axis=0)
            tail_m = np.repeat(0.5 * mean_t[-1:], step_k, axis=0)
            prev_best = np.concatenate([best_U[step_k:], tail_b], axis=0)
            mean = np.concatenate([mean_t[step_k:], tail_m], axis=0)
        else:
            prev_best = best_U
            mean = mean_t

        if t >= next_log:
            print(
                f"  H={H} N={N1}->{N2} I={iters} ex={exec_steps} t={t:4d} ret={sum(rews):8.1f} "
                f"vx100={sum(rews[-100:])/100:5.2f} x={env.unwrapped.data.qpos[0]:6.1f} "
                f"fb={fallbacks} {time.time()-t0:5.1f}s",
                flush=True,
            )
            next_log += 100

    writer.flush()
    writer.close()
    env.close()
    return np.asarray(acts, dtype=np.float64), float(sum(rews)), fallbacks, time.time() - t0


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tag", default="v6")
    p.add_argument("--H", type=int, default=40)
    p.add_argument("--N1", type=int, default=2048)
    p.add_argument("--N2", type=int, default=512)
    p.add_argument("--K-fine", type=int, default=64)
    p.add_argument("--iters", type=int, default=3)
    p.add_argument("--first-iters", type=int, default=20)
    p.add_argument("--temp", type=float, default=0.25)
    p.add_argument("--sigma", type=float, default=0.65)
    p.add_argument("--term-steps", type=float, default=15.0)
    p.add_argument("--k-vx", type=int, default=6)
    p.add_argument("--max-jv", type=float, default=50.0)
    p.add_argument("--pen-thresh", type=float, default=0.045)
    p.add_argument("--pen-weight", type=float, default=2000.0)
    p.add_argument("--exec-steps", type=int, default=2)
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default=HERE)
    a = p.parse_args()

    xml = _xml_path()
    name = f"{a.tag}_H{a.H}_N{a.N1}to{a.N2}_I{a.iters}_ex{a.exec_steps}_T{int(a.term_steps)}"
    tb_dir = os.path.join("runs", f"HalfCheetah-v4__hc_ceiling_{name}__1__{int(time.time())}")
    print(f"TensorBoard dir: {tb_dir}", flush=True)

    eng = HalvingCEngine(xml, a.threads)
    try:
        acts, ret, nfb, secs = run_mppi_v6(
            eng, a.H, a.N1, a.N2, a.K_fine, a.iters, a.temp, a.sigma,
            a.term_steps, a.k_vx, a.max_jv, a.pen_thresh, a.pen_weight,
            a.exec_steps, a.seed, tb_dir, a.first_iters,
        )
    finally:
        eng.close()

    np.save(os.path.join(a.out, f"actions_{name}.npy"), acts)
    val = validate(acts, xml)
    res = {
        "name": name, "tb_dir": tb_dir, "H": a.H, "N1": a.N1, "N2": a.N2,
        "K_fine": a.K_fine, "iters": a.iters, "exec_steps": a.exec_steps,
        "term_steps": a.term_steps, "threads": a.threads,
        "exec_return": ret, "fallbacks": nfb, "seconds": round(secs, 2), **val,
    }
    with open(os.path.join(a.out, f"results_{name}.json"), "w") as f:
        json.dump(res, f, indent=1)
    print(json.dumps(res, indent=1), flush=True)


if __name__ == "__main__":
    main()

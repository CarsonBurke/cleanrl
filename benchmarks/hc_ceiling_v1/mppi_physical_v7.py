"""HalfCheetah-v4 PHYSICAL ceiling: Hybrid C+OpenMP Box-iLQR + Successive-Halving MPPI (v7).

Combines global contact-mode discovery (Successive-Halving MPPI with periodic tail tiling)
with exact second-order local optimization (8-thread parallel Proximal Box-iLQR, Tassa 2014)
using macro-step FD Jacobians and dt-robust min(R_c, R_f) acceptance.
Logs live to TensorBoard using only the standard planner/* tags.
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
    c_src = os.path.join(HERE, "hc_ilqr_v7.c")
    so_path = os.path.join(HERE, "libhc_ilqr_v7.so")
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
    lib.engine_ilqr_polish.argtypes = [
        ctypes.c_void_p, c_dp, c_dp, c_dp,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
        c_dp, c_ip,
    ]
    return lib


class HybridCEngine:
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

    def ilqr_polish(self, s0, w0, U_batch, n_iters, k_vx, term_eff, max_jv, pen_thresh, pen_weight):
        M, H, _ = U_batch.shape
        U_c = np.ascontiguousarray(U_batch.copy(), dtype=np.float64)
        s0_c = np.ascontiguousarray(s0[:NQ + NV], dtype=np.float64)
        w0_c = np.ascontiguousarray(w0[:NV], dtype=np.float64)
        rob = np.empty(M, dtype=np.float64)
        ok = np.empty(M, dtype=np.int32)
        c_dp, c_ip = ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_int)
        self.lib.engine_ilqr_polish(
            self.ptr, s0_c.ctypes.data_as(c_dp), w0_c.ctypes.data_as(c_dp), U_c.ctypes.data_as(c_dp),
            M, H, int(n_iters), int(k_vx), float(term_eff), float(max_jv), float(pen_thresh), float(pen_weight),
            rob.ctypes.data_as(c_dp), ok.ctypes.data_as(c_ip),
        )
        return U_c, rob, ok.astype(bool)

    def close(self):
        if self.ptr:
            self.lib.engine_destroy(self.ptr)
            self.ptr = None


def build_tiled_candidates(prev_best, H_eff, step_k):
    """Generate periodic tail-tiled warm-start candidates from prev_best."""
    out = []
    base = prev_best[:H_eff]
    if H_eff <= 16:
        return out
    for P in (8, 10, 12, 14, 16):
        if H_eff > P + step_k:
            cand = base.copy()
            cand[-step_k:] = base[-P - step_k:-P]
            out.append(cand)
    return out


def select_diverse_top(Ug, r, M):
    """Pick up to M diverse high-scoring trajectories for parallel Box-iLQR polish."""
    order = np.argsort(-r)
    chosen = []
    for idx in order:
        if len(chosen) >= M:
            break
        u = Ug[idx]
        if not chosen or all(np.mean(np.abs(u - c)) > 0.15 for c in chosen):
            chosen.append(u)
    # Fill remaining slots if diversity filter was too strict
    for idx in order:
        if len(chosen) >= M:
            break
        u = Ug[idx]
        if all(np.mean(np.abs(u - c)) > 1e-6 for c in chosen):
            chosen.append(u)
    return np.asarray(chosen, dtype=np.float64)


def run_hybrid_v7(eng, H, N1, N2, K_fine, mppi_iters, ilqr_M, ilqr_iters,
                  temp, sigma, term_steps, k_vx, max_jv, pen_thresh, pen_weight,
                  exec_steps, seed, tb_dir, first_iters=20):
    env = gym.make("HalfCheetah-v4")
    env.reset(seed=1)
    rng = np.random.default_rng(seed)
    writer = SummaryWriter(tb_dir)

    mean = np.zeros((H, NU), dtype=np.float64)
    prev_best = np.zeros((H, NU), dtype=np.float64)
    acts, rews, t0 = [], [], time.time()
    fallbacks, ilqr_wins = 0, 0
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
        pool_U, pool_r = [], []
        n_iters = first_iters if t == 0 else mppi_iters

        for it in range(n_iters):
            tiled = build_tiled_candidates(pbest_t, H_eff, exec_steps) if it == 0 and t > 0 else []
            fixed = [mean_t, pbest_t] + tiled
            n_samp = max(0, N1 - len(fixed))
            n_corr = int(0.3 * n_samp)
            n_white = n_samp - n_corr
            noise = np.concatenate([
                rng.standard_normal((n_white, H_eff, NU)),
                sample_colored_noise(rng, n_corr, H_eff, NU, 0.8),
            ], axis=0) * sigma
            half = n_samp // 2
            U_a = np.clip(mean_t[None] + noise[:half], -1.0, 1.0)
            U_b = np.clip(pbest_t[None] + noise[half:], -1.0, 1.0)
            U = np.concatenate([np.asarray(fixed, dtype=np.float64), U_a, U_b], axis=0)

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
            pool_U.append(Ug)
            pool_r.append(r)

        # Parallel Box-iLQR polish on top M diverse elites from MPPI
        if ilqr_M > 0 and ilqr_iters > 0 and pool_U and H_eff >= 6:
            all_U = np.concatenate(pool_U, axis=0)
            all_r = np.concatenate(pool_r, axis=0)
            seeds_U = select_diverse_top(all_U, all_r, ilqr_M)
            n_ilqr = ilqr_iters * 2 if t == 0 else ilqr_iters
            pol_U, pol_r, pol_ok = eng.ilqr_polish(
                s0, w0, seeds_U, n_ilqr, k_vx, term_eff, max_jv, pen_thresh, pen_weight
            )
            if pol_ok.any():
                j_best = int(np.argmax(np.where(pol_ok, pol_r, -np.inf)))
                if pol_r[j_best] > best_score:
                    best_score = float(pol_r[j_best])
                    best_U = pol_U[j_best].copy()
                    mean_t = 0.5 * mean_t + 0.5 * best_U
                    ilqr_wins += 1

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
                f"  H={H} N={N1}->{N2} I={mppi_iters} iLQR={ilqr_M}x{ilqr_iters} ex={exec_steps} "
                f"t={t:4d} ret={sum(rews):8.1f} vx100={sum(rews[-100:])/100:5.2f} "
                f"x={env.unwrapped.data.qpos[0]:6.1f} ilqr_w={ilqr_wins} fb={fallbacks} {time.time()-t0:5.1f}s",
                flush=True,
            )
            next_log += 100

    writer.flush()
    writer.close()
    env.close()
    return np.asarray(acts, dtype=np.float64), float(sum(rews)), ilqr_wins, fallbacks, time.time() - t0


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tag", default="v7")
    p.add_argument("--H", type=int, default=40)
    p.add_argument("--N1", type=int, default=1536)
    p.add_argument("--N2", type=int, default=384)
    p.add_argument("--K-fine", type=int, default=64)
    p.add_argument("--iters", type=int, default=2)
    p.add_argument("--first-iters", type=int, default=20)
    p.add_argument("--ilqr-M", type=int, default=8)
    p.add_argument("--ilqr-iters", type=int, default=4)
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
    name = f"{a.tag}_H{a.H}_N{a.N1}_Q{a.ilqr_M}x{a.ilqr_iters}_ex{a.exec_steps}_T{int(a.term_steps)}"
    tb_dir = os.path.join("runs", f"HalfCheetah-v4__hc_ceiling_{name}__1__{int(time.time())}")
    print(f"TensorBoard dir: {tb_dir}", flush=True)

    eng = HybridCEngine(xml, a.threads)
    try:
        acts, ret, ilqr_w, nfb, secs = run_hybrid_v7(
            eng, a.H, a.N1, a.N2, a.K_fine, a.iters, a.ilqr_M, a.ilqr_iters,
            a.temp, a.sigma, a.term_steps, a.k_vx, a.max_jv, a.pen_thresh, a.pen_weight,
            a.exec_steps, a.seed, tb_dir, a.first_iters,
        )
    finally:
        eng.close()

    np.save(os.path.join(a.out, f"actions_{name}.npy"), acts)
    val = validate(acts, xml)
    res = {
        "name": name, "tb_dir": tb_dir, "H": a.H, "N1": a.N1, "N2": a.N2,
        "ilqr_M": a.ilqr_M, "ilqr_iters": a.ilqr_iters, "ilqr_wins": ilqr_w,
        "exec_steps": a.exec_steps, "term_steps": a.term_steps, "threads": a.threads,
        "exec_return": ret, "fallbacks": nfb, "seconds": round(secs, 2), **val,
    }
    with open(os.path.join(a.out, f"results_{name}.json"), "w") as f:
        json.dump(res, f, indent=1)
    print(json.dumps(res, indent=1), flush=True)


if __name__ == "__main__":
    main()

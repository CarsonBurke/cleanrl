"""HalfCheetah-v4 PHYSICAL ceiling: C+OpenMP Expert Iteration + vx-Blind Closed-Loop Tail (v8).

Addresses every root bottleneck identified in v6A (22.7k, 40.1 m/s late, 13k+ lost in t=0..400):
  1. Pass 1 (~75s): Fast Successive-Halving MPPI with Stage-1 spin-diversity slots (20% of N2
     reserved for high forward-spin launch candidates) + soft joint-speed barrier above 42 rad/s
     (eliminates v6A's late max_jv=50 cliff). Collects (s, a) from high-spin/high-accel states
     plus k=0..5 elite rollout steps (~3-4k clean samples).
  2. Distill a vx-blind closed-loop MLP pi_theta(s) (17 -> 32 -> 6, NO vx input so the high-speed
     spinning kick reflex transfers immediately to low vx=5..20 m/s!) in ~0.8s on CPU PyTorch.
  3. Prefix Shootout (~45s): 3 short 250-step launches using pi_theta closed-loop proposals (25%
     of N1) + H_tail=30 closed-loop pi_theta rollout tail in C (zero OOD hallucination, effective
     horizon H=70 spanning full 41-step ballistic arcs!). Picks the fastest verified launch at t=250.
  4. Pass 2 Continuation (~130s): Continues the winning prefix from t=250..1000 with heavy MPPI
     + pi_theta proposals + H_tail=30 closed-loop tail.
  5. Logs the best verified trajectory to TensorBoard using only the standard planner/* tags.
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
import torch
import torch.nn as nn
from torch.utils.tensorboard import SummaryWriter

from benchmarks.hc_ceiling_v1.mppi_physical_v4 import (
    _xml_path, env_state, sample_colored_noise, validate,
)
from benchmarks.hc_ceiling_v1.mppi_physical_v5 import log_trajectory_tb

NQ, NV, NU, OBS_DIM, H1_MLP, STATE_DIM = 9, 9, 6, 17, 32, 27
HERE = os.path.dirname(os.path.abspath(__file__))


def _load_c_lib():
    c_src = os.path.join(HERE, "hc_exit_v8.c")
    so_path = os.path.join(HERE, "libhc_exit_v8.so")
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

    lib.engine_gen_policy_proposals.argtypes = [
        ctypes.c_void_p, c_dp, c_dp, c_dp, c_dp, ctypes.c_int, ctypes.c_int, c_dp,
    ]
    lib.engine_eval_stage1.argtypes = [
        ctypes.c_void_p, c_dp, c_dp, c_dp,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
        ctypes.c_double, ctypes.c_double,
        c_dp, c_dp, c_dp, c_dp, c_ip,
    ]
    lib.engine_eval_stage2.argtypes = [
        ctypes.c_void_p, ctypes.c_double, c_dp, c_dp, c_dp, c_ip,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
        ctypes.c_double, ctypes.c_double,
        c_dp, c_dp, c_dp, c_ip,
    ]
    lib.engine_eval_tail.argtypes = [
        ctypes.c_void_p, c_dp, c_dp, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
        ctypes.c_double, ctypes.c_double, c_dp, c_ip,
    ]
    lib.engine_eval_fine.argtypes = [
        ctypes.c_void_p, c_dp, c_dp, c_dp, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
        ctypes.c_double, ctypes.c_double, c_dp, c_dp, c_ip,
    ]
    return lib


class ExitCEngine:
    def __init__(self, xml_path, nthreads):
        self.lib = _load_c_lib()
        self.ptr = self.lib.engine_create(xml_path.encode(), int(nthreads))
        if not self.ptr:
            raise RuntimeError("engine_create failed")

    def gen_policy_proposals(self, s0, w0, theta, eps):
        N_pi, H, _ = eps.shape
        s0_c = np.ascontiguousarray(s0[:NQ + NV], dtype=np.float64)
        w0_c = np.ascontiguousarray(w0[:NV], dtype=np.float64)
        th_c = np.ascontiguousarray(theta, dtype=np.float64)
        ep_c = np.ascontiguousarray(eps, dtype=np.float64)
        U_out = np.empty((N_pi, H, NU), dtype=np.float64)
        c_dp = ctypes.POINTER(ctypes.c_double)
        self.lib.engine_gen_policy_proposals(
            self.ptr, s0_c.ctypes.data_as(c_dp), w0_c.ctypes.data_as(c_dp),
            th_c.ctypes.data_as(c_dp), ep_c.ctypes.data_as(c_dp),
            N_pi, H, U_out.ctypes.data_as(c_dp),
        )
        return U_out

    def eval_halving(self, s0, w0, U, N2, K_fine, k_vx, term_eff, max_jv, jv_soft, jv_weight,
                     pen_thresh, pen_weight, spin_div_frac=0.2, theta=None, H_tail=0, term_tail=0.0):
        N1, H, _ = U.shape
        U_c = np.ascontiguousarray(U, dtype=np.float64)
        s0_c = np.ascontiguousarray(s0[:NQ + NV], dtype=np.float64)
        w0_c = np.ascontiguousarray(w0[:NV], dtype=np.float64)
        c_dp, c_ip = ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_int)

        if H >= 12 and N2 < N1:
            H1 = H // 2
            mid_state = np.empty((N1, STATE_DIM), dtype=np.float64)
            mid_acc = np.empty((N1, 5), dtype=np.float64)
            score_mid = np.empty(N1, dtype=np.float64)
            wy_mid = np.empty(N1, dtype=np.float64)
            ok1 = np.empty(N1, dtype=np.int32)
            term_mid = max(12.0, term_eff)
            self.lib.engine_eval_stage1(
                self.ptr, s0_c.ctypes.data_as(c_dp), w0_c.ctypes.data_as(c_dp), U_c.ctypes.data_as(c_dp),
                N1, H, H1, min(5, H1), float(term_mid), float(max_jv), float(jv_soft), float(jv_weight),
                float(pen_thresh), float(pen_weight),
                mid_state.ctypes.data_as(c_dp), mid_acc.ctypes.data_as(c_dp),
                score_mid.ctypes.data_as(c_dp), wy_mid.ctypes.data_as(c_dp), ok1.ctypes.data_as(c_ip),
            )
            feas1 = np.flatnonzero(ok1)
            if len(feas1) == 0:
                surv = np.arange(min(N2, N1), dtype=np.int32)
            elif len(feas1) <= N2:
                surv = feas1.astype(np.int32)
            else:
                # 80% top score_mid + 20% spin-diverse (score_mid + 8*max(0, wy_mid))
                n_div = int(N2 * spin_div_frac)
                n_main = N2 - n_div
                p_main = feas1[np.argpartition(-score_mid[feas1], n_main - 1)[:n_main]]
                if n_div > 0:
                    spin_sc = score_mid[feas1] + 8.0 * np.maximum(0.0, wy_mid[feas1])
                    p_div = feas1[np.argpartition(-spin_sc, min(N2, len(feas1)) - 1)[:min(N2, len(feas1))]]
                    surv_set = list(p_main)
                    seen = set(surv_set)
                    for idx in p_div:
                        if len(surv_set) >= N2:
                            break
                        if idx not in seen:
                            surv_set.append(int(idx))
                            seen.add(int(idx))
                    surv = np.asarray(surv_set, dtype=np.int32)
                else:
                    surv = p_main.astype(np.int32)
            for must in (0, 1):
                if must < N1 and ok1[must] and must not in surv:
                    surv[-1 - must] = must

            end_states = np.empty((len(surv), STATE_DIM), dtype=np.float64)
            Rv2 = np.empty(len(surv), dtype=np.float64)
            Rr2 = np.empty(len(surv), dtype=np.float64)
            ok2 = np.empty(len(surv), dtype=np.int32)
            self.lib.engine_eval_stage2(
                self.ptr, float(s0_c[0]), U_c.ctypes.data_as(c_dp),
                mid_state.ctypes.data_as(c_dp), mid_acc.ctypes.data_as(c_dp),
                surv.ctypes.data_as(c_ip), len(surv), H, H1, int(k_vx),
                float(term_eff), float(max_jv), float(jv_soft), float(jv_weight),
                float(pen_thresh), float(pen_weight),
                end_states.ctypes.data_as(c_dp), Rv2.ctypes.data_as(c_dp),
                Rr2.ctypes.data_as(c_dp), ok2.ctypes.data_as(c_ip),
            )
        else:
            end_states = np.empty((N1, STATE_DIM), dtype=np.float64)
            mid_acc = np.empty((N1, 5), dtype=np.float64)
            Rv2 = np.empty(N1, dtype=np.float64)
            wy_mid = np.empty(N1, dtype=np.float64)
            ok2 = np.empty(N1, dtype=np.int32)
            self.lib.engine_eval_stage1(
                self.ptr, s0_c.ctypes.data_as(c_dp), w0_c.ctypes.data_as(c_dp), U_c.ctypes.data_as(c_dp),
                N1, H, H, int(k_vx), float(term_eff), float(max_jv), float(jv_soft), float(jv_weight),
                float(pen_thresh), float(pen_weight),
                end_states.ctypes.data_as(c_dp), mid_acc.ctypes.data_as(c_dp),
                Rv2.ctypes.data_as(c_dp), wy_mid.ctypes.data_as(c_dp), ok2.ctypes.data_as(c_ip),
            )
            surv = np.arange(N1, dtype=np.int32)

        feas2 = np.flatnonzero(ok2)
        if len(feas2) == 0:
            return U_c[:0], np.empty(0), np.empty(0, dtype=bool)

        # Optional closed-loop pi_theta tail extension on top K_tail survivors
        rank_score = Rv2.copy()
        tail_bonus_full = np.zeros(len(surv), dtype=np.float64)
        if theta is not None and H_tail > 0:
            K_tail = min(max(K_fine * 2, 128), len(feas2))
            if len(feas2) <= K_tail:
                t_loc = feas2
            else:
                t_loc = feas2[np.argpartition(-Rv2[feas2], K_tail - 1)[:K_tail]]
            es_top = np.ascontiguousarray(end_states[t_loc], dtype=np.float64)
            th_c = np.ascontiguousarray(theta, dtype=np.float64)
            tv = np.empty(len(t_loc), dtype=np.float64)
            ok_t = np.empty(len(t_loc), dtype=np.int32)
            self.lib.engine_eval_tail(
                self.ptr, es_top.ctypes.data_as(c_dp), th_c.ctypes.data_as(c_dp),
                len(t_loc), int(H_tail), min(8, H_tail), float(term_tail),
                float(max_jv), float(jv_soft), float(jv_weight),
                float(pen_thresh), float(pen_weight), tv.ctypes.data_as(c_dp), ok_t.ctypes.data_as(c_ip),
            )
            # Add tail return (clipped to avoid bad-policy crash distorting base score)
            ok_tb = ok_t.astype(bool)
            tail_bonus_full[t_loc] = np.where(ok_tb, tv, -50.0)
            rank_score[t_loc] = Rv2[t_loc] + tail_bonus_full[t_loc]
            # Restrict fine check to the tail-evaluated set
            feas_for_fine = t_loc
        else:
            feas_for_fine = feas2

        if len(feas_for_fine) <= K_fine:
            top_local = feas_for_fine
        else:
            top_local = feas_for_fine[np.argpartition(-rank_score[feas_for_fine], K_fine - 1)[:K_fine]]

        top_idx = surv[top_local]
        U_top = np.ascontiguousarray(U_c[top_idx], dtype=np.float64)
        Rv_f = np.empty(len(top_idx), dtype=np.float64)
        Rr_f = np.empty(len(top_idx), dtype=np.float64)
        ok_f = np.empty(len(top_idx), dtype=np.int32)
        self.lib.engine_eval_fine(
            self.ptr, s0_c.ctypes.data_as(c_dp), w0_c.ctypes.data_as(c_dp), U_top.ctypes.data_as(c_dp),
            len(top_idx), H, int(k_vx), float(term_eff), float(max_jv), float(jv_soft), float(jv_weight),
            float(pen_thresh), float(pen_weight),
            Rv_f.ctypes.data_as(c_dp), Rr_f.ctypes.data_as(c_dp), ok_f.ctypes.data_as(c_ip),
        )
        good = ok_f.astype(bool)
        rob = np.where(good, np.minimum(Rv2[top_local], Rv_f) + tail_bonus_full[top_local], -np.inf)
        return U_top, rob, good

    def close(self):
        if self.ptr:
            self.lib.engine_destroy(self.ptr)
            self.ptr = None


def obs_vxblind_np(qpos, qvel):
    o = np.empty(OBS_DIM, dtype=np.float64)
    o[0] = np.clip(qpos[1] * 2.0, -5.0, 5.0)
    o[1] = np.sin(qpos[2])
    o[2] = np.cos(qpos[2])
    o[3:9] = np.clip(qpos[3:9] * 1.25, -5.0, 5.0)
    o[9] = np.clip(qvel[1] * 0.20, -5.0, 5.0)
    o[10] = np.clip(qvel[2] / 15.0, -5.0, 5.0)
    o[11:17] = np.clip(qvel[3:9] * 0.05, -5.0, 5.0)
    return o


def distill_vxblind_policy(obs_list, act_list, weight_list, seed=1):
    """Distill 17 -> 32 -> 6 tanh MLP on CPU PyTorch in <1s; return flat float64 weights."""
    torch.manual_seed(seed)
    torch.set_num_threads(4)
    X = torch.tensor(np.asarray(obs_list, dtype=np.float32))
    Y = torch.tensor(np.asarray(act_list, dtype=np.float32))
    W = torch.tensor(np.asarray(weight_list, dtype=np.float32)).unsqueeze(1)
    W = W / (W.mean() + 1e-8)

    net = nn.Sequential(
        nn.Linear(OBS_DIM, H1_MLP),
        nn.Tanh(),
        nn.Linear(H1_MLP, NU),
        nn.Tanh(),
    )
    opt = torch.optim.Adam(net.parameters(), lr=5e-3, weight_decay=1e-4)
    for _ in range(250):
        pred = net(X)
        loss = (W * (pred - Y) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()

    with torch.no_grad():
        W1 = net[0].weight.numpy().astype(np.float64).ravel()
        b1 = net[0].bias.numpy().astype(np.float64).ravel()
        W2 = net[2].weight.numpy().astype(np.float64).ravel()
        b2 = net[2].bias.numpy().astype(np.float64).ravel()
    return np.concatenate([W1, b1, W2, b2]), float(loss.item())


def run_segment(eng, H, N1, N2, K_fine, iters_fn, temp, sigma, term_steps, k_vx,
                max_jv, jv_soft, jv_weight, pen_thresh, pen_weight, exec_steps,
                seed, total_steps=1000, init_acts=None, theta=None, H_tail=0,
                pi_prop_frac=0.25, collect_data=False, label="run"):
    env = gym.make("HalfCheetah-v4")
    env.reset(seed=1)
    rng = np.random.default_rng(seed)

    acts, rews = [], []
    obs_buf, act_buf, w_buf = [], [], []
    if init_acts is not None:
        for a in init_acts:
            _, rwd, _, _, _ = env.step(a)
            acts.append(a.copy())
            rews.append(float(rwd))

    t = len(acts)
    mean = np.zeros((H, NU), dtype=np.float64)
    prev_best = np.zeros((H, NU), dtype=np.float64)
    fallbacks, t0 = 0, time.time()
    next_log = ((t // 100) + 1) * 100

    # Scratch model for collecting k=0..5 elite rollout observations
    m_chk = env.unwrapped.model if collect_data else None
    d_chk = mujoco.MjData(m_chk) if collect_data else None

    while t < total_steps:
        s0, w0 = env_state(env)
        H_eff = min(H, 1000 - t)
        rem_after_H = max(0, 1000 - t - H_eff)
        H_tail_eff = min(H_tail, rem_after_H) if (theta is not None and H_tail > 0) else 0
        rem_after_tail = max(0, rem_after_H - H_tail_eff)
        term_eff = 0.0 if H_tail_eff > 0 else min(term_steps, rem_after_H)
        term_tail = min(term_steps, rem_after_tail)

        mean_t = mean[:H_eff].copy()
        pbest_t = prev_best[:H_eff].copy()
        best_score = -np.inf
        best_U = None
        n_iters = iters_fn(t)

        for it in range(n_iters):
            fixed = [mean_t, pbest_t]
            # Periodic tail tiling on iter 0
            if it == 0 and t > 0 and H_eff > 16:
                for P in (10, 12, 14):
                    if H_eff > P + exec_steps:
                        cand = pbest_t.copy()
                        cand[-exec_steps:] = pbest_t[-P - exec_steps:-P]
                        fixed.append(cand)

            n_rem = max(0, N1 - len(fixed))
            parts = [np.asarray(fixed, dtype=np.float64)]

            if theta is not None and pi_prop_frac > 0 and n_rem >= 16:
                n_pi = int(n_rem * pi_prop_frac)
                n_rem -= n_pi
                eps = rng.standard_normal((n_pi, H_eff, NU))
                eps[0] = 0.0
                eps[1:n_pi // 2] *= 0.35 * sigma
                eps[n_pi // 2:] *= 0.70 * sigma
                parts.append(eng.gen_policy_proposals(s0, w0, theta, eps))

            if n_rem > 0:
                n_corr = int(0.3 * n_rem)
                n_white = n_rem - n_corr
                noise = np.concatenate([
                    rng.standard_normal((n_white, H_eff, NU)),
                    sample_colored_noise(rng, n_corr, H_eff, NU, 0.8),
                ], axis=0) * sigma
                half = n_rem // 2
                parts.append(np.clip(mean_t[None] + noise[:half], -1.0, 1.0))
                parts.append(np.clip(pbest_t[None] + noise[half:], -1.0, 1.0))

            U = np.concatenate(parts, axis=0)
            U_top, rob, good = eng.eval_halving(
                s0, w0, U, N2, K_fine, k_vx, term_eff, max_jv, jv_soft, jv_weight,
                pen_thresh, pen_weight, spin_div_frac=0.20,
                theta=theta, H_tail=H_tail_eff, term_tail=term_tail,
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

        # Augment distillation data with k=0..5 elite steps (weighted by spin + speed)
        if collect_data:
            d_chk.qpos[:], d_chk.qvel[:], d_chk.qacc_warmstart[:] = s0[:NQ], s0[NQ:], w0
            d_chk.time = 0.0
            for k_s in range(min(6, H_eff)):
                wy = float(d_chk.qvel[2])
                vx = float(d_chk.qvel[0])
                if wy > 5.0 or vx > 12.0:
                    decay = 1.0 if k_s < exec_steps else 0.35
                    weight = decay * (1.0 + 0.1 * max(0.0, vx) + 0.15 * max(0.0, wy))
                    obs_buf.append(obs_vxblind_np(d_chk.qpos, d_chk.qvel))
                    act_buf.append(best_U[k_s].copy())
                    w_buf.append(weight)
                d_chk.ctrl[:] = best_U[k_s]
                mujoco.mj_step(m_chk, d_chk, 5)

        step_k = min(exec_steps, H_eff, total_steps - t)
        for j in range(step_k):
            a = np.clip(best_U[j], -1.0, 1.0)
            _, rwd, _, _, _ = env.step(a)
            acts.append(a.copy())
            rews.append(float(rwd))
        t += step_k

        if H_eff > step_k:
            tail_b = np.repeat(0.5 * best_U[-1:], step_k, axis=0)
            tail_m = np.repeat(0.5 * mean_t[-1:], step_k, axis=0)
            prev_best = np.concatenate([best_U[step_k:], tail_b], axis=0)
            mean = np.concatenate([mean_t[step_k:], tail_m], axis=0)
        else:
            prev_best = best_U
            mean = mean_t

        if t >= next_log or t >= total_steps:
            vx_cur = float(env.unwrapped.data.qvel[0])
            wy_cur = float(env.unwrapped.data.qvel[2])
            print(
                f"  [{label}] t={t:4d} ret={sum(rews):8.1f} vx100={sum(rews[-100:])/min(100,len(rews)):5.2f} "
                f"vx={vx_cur:5.1f} wy={wy_cur:5.1f} fb={fallbacks} {time.time()-t0:5.1f}s",
                flush=True,
            )
            next_log += 100

    vx_end = float(env.unwrapped.data.qvel[0])
    wy_end = float(env.unwrapped.data.qvel[2])
    env.close()
    return (
        np.asarray(acts, dtype=np.float64),
        float(sum(rews)),
        vx_end,
        wy_end,
        fallbacks,
        time.time() - t0,
        (obs_buf, act_buf, w_buf),
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tag", default="v8")
    p.add_argument("--H", type=int, default=40)
    p.add_argument("--H-tail", type=int, default=25)
    p.add_argument("--prefix-steps", type=int, default=250)
    p.add_argument("--n-prefixes", type=int, default=2)
    p.add_argument("--term-p1", type=float, default=20.0)
    p.add_argument("--term-p2", type=float, default=25.0)
    p.add_argument("--max-jv", type=float, default=50.0)
    p.add_argument("--jv-soft", type=float, default=42.0)
    p.add_argument("--jv-weight", type=float, default=0.5)
    p.add_argument("--pen-thresh", type=float, default=0.045)
    p.add_argument("--pen-weight", type=float, default=2000.0)
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default=HERE)
    a = p.parse_args()

    t_all = time.time()
    xml = _xml_path()
    name = f"{a.tag}_exit_H{a.H}_Ttail{a.H_tail}_s{a.seed}"
    tb_dir = os.path.join("runs", f"HalfCheetah-v4__hc_ceiling_{name}__1__{int(time.time())}")

    eng = ExitCEngine(xml, a.threads)
    try:
        # Pass 1: Fast discovery (~75s)
        print("=== Pass 1: Discovery ===", flush=True)
        acts1, ret1, _, _, fb1, s1, (ob1, ac1, w1) = run_segment(
            eng, H=a.H, N1=1280, N2=320, K_fine=48,
            iters_fn=lambda t: 12 if t == 0 else 2,
            temp=0.25, sigma=0.65, term_steps=a.term_p1, k_vx=6,
            max_jv=a.max_jv, jv_soft=a.jv_soft, jv_weight=a.jv_weight,
            pen_thresh=a.pen_thresh, pen_weight=a.pen_weight, exec_steps=2,
            seed=a.seed * 10 + 1, total_steps=1000, collect_data=True, label="pass1",
        )
        print(f"Pass 1 done: ret={ret1:.1f} samples={len(ob1)} ({s1:.1f}s)", flush=True)

        theta = None
        if len(ob1) >= 200:
            t_d = time.time()
            theta, loss_d = distill_vxblind_policy(ob1, ac1, w1, seed=a.seed + 1)
            print(f"Distilled vx-blind pi_theta on {len(ob1)} samples: mse={loss_d:.4f} ({time.time()-t_d:.2f}s)", flush=True)

        # Prefix Shootout: 2 launches of 250 steps (~55s total)
        print("=== Prefix Shootout (t=0..250) ===", flush=True)
        prefix_cfgs = [
            (25.0, 0.70, a.seed * 10 + 2),
            (40.0, 0.75, a.seed * 10 + 3),
            (55.0, 0.75, a.seed * 10 + 4),
        ][:a.n_prefixes]
        best_pref_acts = acts1[:a.prefix_steps]
        env_tmp = gym.make("HalfCheetah-v4"); env_tmp.reset(seed=1)
        r_p1 = sum(env_tmp.step(u)[1] for u in acts1[:a.prefix_steps])
        vx_p1 = float(env_tmp.unwrapped.data.qvel[0])
        env_tmp.close()
        best_pref_score = r_p1 + 40.0 * vx_p1
        print(f"  [pass1_prefix] ret250={r_p1:.1f} vx250={vx_p1:.1f} score={best_pref_score:.1f}", flush=True)

        for idx_p, (ts_p, sig_p, sd_p) in enumerate(prefix_cfgs):
            pa, pr, pvx, pwy, _, ps, _ = run_segment(
                eng, H=a.H, N1=1280, N2=320, K_fine=48,
                iters_fn=lambda t: 12 if t == 0 else 2,
                temp=0.25, sigma=sig_p, term_steps=ts_p, k_vx=8,
                max_jv=a.max_jv, jv_soft=a.jv_soft, jv_weight=a.jv_weight,
                pen_thresh=a.pen_thresh, pen_weight=a.pen_weight, exec_steps=2,
                seed=sd_p, total_steps=a.prefix_steps, theta=theta, H_tail=a.H_tail,
                pi_prop_frac=0.25, label=f"pref{idx_p}",
            )
            psc = pr + 40.0 * pvx
            print(f"  -> pref{idx_p} score={psc:.1f} (ret={pr:.1f}, vx={pvx:.1f}, wy={pwy:.1f}, {ps:.1f}s)", flush=True)
            if psc > best_pref_score:
                best_pref_score = psc
                best_pref_acts = pa

        # Pass 2 Continuation: t=250..1000 (~115s)
        print("=== Pass 2: Heavy Continuation (t=250..1000) ===", flush=True)
        acts2, ret2, _, _, fb2, s2, _ = run_segment(
            eng, H=a.H, N1=1792, N2=448, K_fine=64,
            iters_fn=lambda t: 2,
            temp=0.25, sigma=0.65, term_steps=a.term_p2, k_vx=8,
            max_jv=a.max_jv, jv_soft=a.jv_soft, jv_weight=a.jv_weight,
            pen_thresh=a.pen_thresh, pen_weight=a.pen_weight, exec_steps=2,
            seed=a.seed * 10 + 9, total_steps=1000, init_acts=best_pref_acts,
            theta=theta, H_tail=a.H_tail, pi_prop_frac=0.25, label="pass2",
        )
    finally:
        eng.close()

    val1 = validate(acts1, xml)
    val2 = validate(acts2, xml)
    print(f"Pass 1 validated: gym={val1['gym_return']:.1f} h2={val1['windowed40_h2']:.1f} h4={val1['windowed40_h4']:.1f}", flush=True)
    print(f"Pass 2 validated: gym={val2['gym_return']:.1f} h2={val2['windowed40_h2']:.1f} h4={val2['windowed40_h4']:.1f}", flush=True)

    if val2["gym_return"] >= val1["gym_return"]:
        best_acts, best_val, winner = acts2, val2, "pass2"
    else:
        best_acts, best_val, winner = acts1, val1, "pass1"

    writer = SummaryWriter(tb_dir)
    log_trajectory_tb(writer, best_acts)
    writer.close()
    print(f"TensorBoard dir: {tb_dir}", flush=True)

    np.save(os.path.join(a.out, f"actions_{name}.npy"), best_acts)
    res = {
        "name": name, "tb_dir": tb_dir, "winner": winner,
        "pass1_return": val1["gym_return"], "pass2_return": val2["gym_return"],
        "H": a.H, "H_tail": a.H_tail, "threads": a.threads,
        "total_seconds": round(time.time() - t_all, 2), **best_val,
    }
    with open(os.path.join(a.out, f"results_{name}.json"), "w") as f:
        json.dump(res, f, indent=1)
    print(json.dumps(res, indent=1), flush=True)


if __name__ == "__main__":
    main()

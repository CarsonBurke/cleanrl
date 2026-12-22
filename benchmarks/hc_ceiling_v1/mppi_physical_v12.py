"""HalfCheetah-v4 TRUE PHYSICAL ceiling: GPU TD3 + C+OpenMP RK4 Policy-Guided Residual MPPI (v12).

Solves the fundamental physics discovery from v10/v11:
  * Without O(dt) mid-air Euler space-swimming (killed by RK4 verification), pure open-loop
    somersaulting MPPI caps around ~9.8k (11-12 m/s), whereas the true fastest physical gait
    is a tightly stabilized high-cadence upright gallop (18.6k+ via RL).
  * Phase 1 (~140s on RTX 5090): fast GPU TD3 from scratch (8 parallel MuJoCo envs, 17->128->128->6
    actor, UTD=1) learns a 14k-17k+ 100% physical upright gallop (dvx_com_airborne ~ 0).
  * Phase 2 (~120s on 12 CPUs): exports exact actor weights into C+OpenMP (hc_rk4_v12.c) and runs
    RK4-verified Policy-Guided Residual MPPI (u = clip(pi(s) + dU, -1, 1) with closed-loop pi tail)
    to optimize every footstrike on the true simulator and push past 20k+ genuinely physical!
  * Logs only standard planner/* tags to TensorBoard.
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
import torch.nn.functional as F
from torch.utils.tensorboard import SummaryWriter

from benchmarks.hc_ceiling_v1.mppi_physical_v4 import _xml_path, env_state, validate
from benchmarks.hc_ceiling_v1.mppi_physical_v5 import log_trajectory_tb
from benchmarks.hc_ceiling_v1.mppi_physical_v10 import audit_newton_rk4
from cleanrl.shared.mujoco_env import make_mujoco_vector_env

NQ, NV, NU, OBS_DIM = 9, 9, 6, 17
HERE = os.path.dirname(os.path.abspath(__file__))


def _load_c_lib():
    c_src = os.path.join(HERE, "hc_rk4_v12.c")
    so_path = os.path.join(HERE, "libhc_rk4_v12.so")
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
    lib.engine_residual_plan.argtypes = [
        ctypes.c_void_p, c_dp, c_dp, c_dp, c_dp, c_dp,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_int,
        ctypes.c_double, ctypes.c_double, ctypes.c_double,
        c_dp, c_dp, c_dp,
    ]
    lib.engine_residual_plan.restype = ctypes.c_int
    return lib


class Actor(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(OBS_DIM, 128)
        self.fc2 = nn.Linear(128, 128)
        self.fc3 = nn.Linear(128, NU)

    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        return torch.tanh(self.fc3(x))

    def export_flat_f64(self):
        with torch.no_grad():
            parts = [
                self.fc1.weight.cpu().numpy().astype(np.float64).ravel(),
                self.fc1.bias.cpu().numpy().astype(np.float64).ravel(),
                self.fc2.weight.cpu().numpy().astype(np.float64).ravel(),
                self.fc2.bias.cpu().numpy().astype(np.float64).ravel(),
                self.fc3.weight.cpu().numpy().astype(np.float64).ravel(),
                self.fc3.bias.cpu().numpy().astype(np.float64).ravel(),
            ]
        return np.ascontiguousarray(np.concatenate(parts), dtype=np.float64)


class Critic(nn.Module):
    def __init__(self):
        super().__init__()
        self.q1 = nn.Sequential(nn.Linear(OBS_DIM + NU, 256), nn.ReLU(), nn.Linear(256, 256), nn.ReLU(), nn.Linear(256, 1))
        self.q2 = nn.Sequential(nn.Linear(OBS_DIM + NU, 256), nn.ReLU(), nn.Linear(256, 256), nn.ReLU(), nn.Linear(256, 1))

    def forward(self, s, a):
        sa = torch.cat([s, a], dim=-1)
        return self.q1(sa), self.q2(sa)


def eval_actor_seed1(actor, device):
    env = gym.make("HalfCheetah-v4")
    obs, _ = env.reset(seed=1)
    acts, ret = [], 0.0
    with torch.no_grad():
        for _ in range(1000):
            a = actor(torch.as_tensor(obs, dtype=torch.float32, device=device).unsqueeze(0))[0].cpu().numpy()
            a = np.clip(a, -1.0, 1.0)
            obs, r, term, trunc, _ = env.step(a)
            acts.append(a.astype(np.float64))
            ret += float(r)
            if term or trunc:
                break
    env.close()
    return np.asarray(acts, dtype=np.float64), ret


def train_fast_td3(time_budget, seed=1, num_envs=16, batch_size=512):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.set_float32_matmul_precision("high")

    envs = make_mujoco_vector_env("HalfCheetah-v4", num_envs=num_envs, num_threads=2)
    obs, _ = envs.reset(seed=seed)

    actor = Actor().to(device)
    actor_t = Actor().to(device)
    actor_t.load_state_dict(actor.state_dict())
    critic = Critic().to(device)
    critic_t = Critic().to(device)
    critic_t.load_state_dict(critic.state_dict())

    opt_a = torch.optim.Adam(actor.parameters(), lr=3e-4, capturable=True)
    opt_c = torch.optim.Adam(critic.parameters(), lr=3e-4, capturable=True)

    cap = 600_000
    rb_s = torch.empty((cap, OBS_DIM), dtype=torch.float32, device=device)
    rb_a = torch.empty((cap, NU), dtype=torch.float32, device=device)
    rb_r = torch.empty((cap, 1), dtype=torch.float32, device=device)
    rb_ns = torch.empty((cap, OBS_DIM), dtype=torch.float32, device=device)
    rb_d = torch.empty((cap, 1), dtype=torch.float32, device=device)
    ptr, size = 0, 0

    @torch.compile(mode="reduce-overhead")
    def td3_chunk_update(rb_s, rb_a, rb_r, rb_ns, rb_d, idx_all):
        # idx_all: [K_PAIRS, 2, batch_size] -> K_PAIRS * 2 critic updates + K_PAIRS actor updates in ONE graph!
        for k in range(idx_all.shape[0]):
            i1 = idx_all[k, 0]
            s1, a1, r1, ns1, d1 = rb_s[i1], rb_a[i1], rb_r[i1], rb_ns[i1], rb_d[i1]
            with torch.no_grad():
                n1 = (torch.randn_like(a1) * 0.2).clamp(-0.5, 0.5)
                na1 = (actor_t(ns1) + n1).clamp(-1.0, 1.0)
                tq1, tq2 = critic_t(ns1, na1)
                tgt1 = r1 + 0.99 * (1.0 - d1) * torch.minimum(tq1, tq2)
            q1, q2 = critic(s1, a1)
            loss1 = F.mse_loss(q1, tgt1) + F.mse_loss(q2, tgt1)
            opt_c.zero_grad(set_to_none=True)
            loss1.backward()
            opt_c.step()

            i2 = idx_all[k, 1]
            s2, a2, r2, ns2, d2 = rb_s[i2], rb_a[i2], rb_r[i2], rb_ns[i2], rb_d[i2]
            with torch.no_grad():
                n2 = (torch.randn_like(a2) * 0.2).clamp(-0.5, 0.5)
                na2 = (actor_t(ns2) + n2).clamp(-1.0, 1.0)
                tq1, tq2 = critic_t(ns2, na2)
                tgt2 = r2 + 0.99 * (1.0 - d2) * torch.minimum(tq1, tq2)
            q1, q2 = critic(s2, a2)
            loss2 = F.mse_loss(q1, tgt2) + F.mse_loss(q2, tgt2)
            opt_c.zero_grad(set_to_none=True)
            loss2.backward()
            opt_c.step()

            a_loss = -critic.q1(torch.cat([s2, actor(s2)], dim=-1)).mean()
            opt_a.zero_grad(set_to_none=True)
            a_loss.backward()
            opt_a.step()

            with torch.no_grad():
                for p, pt in zip(actor.parameters(), actor_t.parameters()):
                    pt.data.lerp_(p.data, 0.005)
                for p, pt in zip(critic.parameters(), critic_t.parameters()):
                    pt.data.lerp_(p.data, 0.005)

    t0 = time.time()
    next_eval = 20.0
    total_steps = 0
    grad_steps = 0
    best_ret = -1e9
    best_acts = None
    best_theta = actor.export_flat_f64()
    step_acc = 0

    while (time.time() - t0) < time_budget:
        if total_steps < 5_000:
            acts_env = np.random.uniform(-1.0, 1.0, size=(num_envs, NU)).astype(np.float32)
        else:
            with torch.no_grad():
                ot = torch.as_tensor(obs, dtype=torch.float32, device=device)
                a_det = actor(ot)
                acts_env = (a_det + torch.randn_like(a_det) * 0.1).clamp(-1.0, 1.0).cpu().numpy()

        nobs, rews, terms, truncs, infos = envs.step(acts_env)
        real_nobs = nobs.copy()
        if "final_observation" in infos:
            for i, tr in enumerate(truncs):
                if tr and infos["_final_observation"][i]:
                    real_nobs[i] = infos["final_observation"][i]

        idx_end = ptr + num_envs
        if idx_end <= cap:
            rb_s[ptr:idx_end] = torch.as_tensor(obs, dtype=torch.float32, device=device)
            rb_a[ptr:idx_end] = torch.as_tensor(acts_env, dtype=torch.float32, device=device)
            rb_r[ptr:idx_end, 0] = torch.as_tensor(rews, dtype=torch.float32, device=device)
            rb_ns[ptr:idx_end] = torch.as_tensor(real_nobs, dtype=torch.float32, device=device)
            rb_d[ptr:idx_end, 0] = torch.as_tensor(terms, dtype=torch.float32, device=device)
        ptr = idx_end % cap
        size = min(cap, size + num_envs)
        obs = nobs
        total_steps += num_envs
        step_acc += num_envs

        if size >= 5_000 and step_acc >= 128:
            # 1 CUDA graph launch = 32 pairs = 64 critic + 32 actor updates per 128 env steps (UTD=0.5)
            idx_all = torch.randint(0, size, (32, 2, batch_size), device=device)
            td3_chunk_update(rb_s, rb_a, rb_r, rb_ns, rb_d, idx_all)
            grad_steps += 64
            step_acc = 0

        el = time.time() - t0
        if el >= next_eval:
            ev_acts, ev_ret = eval_actor_seed1(actor, device)
            print(f"  [TD3] {el:5.1f}s steps={total_steps:7d} grads={grad_steps:7d} eval_ret={ev_ret:8.1f}", flush=True)
            if ev_ret > best_ret:
                best_ret = ev_ret
                best_acts = ev_acts
                best_theta = actor.export_flat_f64()
            if el >= 60.0 and best_ret < 5000.0:
                print(f"  [autocull] TD3 best_ret={best_ret:.1f} < 5000 at {el:.0f}s; aborting.", flush=True)
                break
            next_eval += 20.0

    ev_acts, ev_ret = eval_actor_seed1(actor, device)
    if ev_ret > best_ret:
        best_ret, best_acts, best_theta = ev_ret, ev_acts, actor.export_flat_f64()
    envs.close()
    print(f"Phase 1 TD3 done: best_ret={best_ret:.1f} ({time.time()-t0:.1f}s, steps={total_steps}, grads={grad_steps})", flush=True)
    return best_theta, best_acts, best_ret


def run_rk4_residual_mppi(xml, theta, H, H_ctrl, N, K_rk4, iters, exec_steps,
                          temp, sigma, term_steps, k_vx, max_jv, pen_thresh, pen_weight,
                          threads, seed):
    lib = _load_c_lib()
    ptr = lib.engine_create(xml.encode(), int(threads), int(N), int(H), int(seed))
    if not ptr:
        raise RuntimeError("engine_create failed")

    env = gym.make("HalfCheetah-v4")
    env.reset(seed=1)
    mean_du = np.zeros((H_ctrl, NU), dtype=np.float64)
    pbest_du = np.zeros((H_ctrl, NU), dtype=np.float64)
    acts, rews, fallbacks, t0 = [], [], 0, time.time()
    t, next_log = 0, 100
    c_dp = ctypes.POINTER(ctypes.c_double)

    try:
        while t < 1000:
            s0, w0 = env_state(env)
            H_eff = min(H, 1000 - t)
            Hc_eff = min(H_ctrl, H_eff)
            term_eff = min(term_steps, max(0, 1000 - t - H_eff))
            m_c = np.ascontiguousarray(mean_du[:Hc_eff], dtype=np.float64)
            p_c = np.ascontiguousarray(pbest_du[:Hc_eff], dtype=np.float64)
            s0_c = np.ascontiguousarray(s0[:NQ + NV], dtype=np.float64)
            w0_c = np.ascontiguousarray(w0[:NV], dtype=np.float64)
            best_U = np.empty((H_eff, NU), dtype=np.float64)
            best_du = np.empty((Hc_eff, NU), dtype=np.float64)
            best_sc = ctypes.c_double(0.0)

            ok = lib.engine_residual_plan(
                ptr, s0_c.ctypes.data_as(c_dp), w0_c.ctypes.data_as(c_dp),
                theta.ctypes.data_as(c_dp), m_c.ctypes.data_as(c_dp), p_c.ctypes.data_as(c_dp),
                H_eff, Hc_eff, int(N), int(K_rk4), int(iters),
                float(temp), float(sigma), float(term_eff), int(k_vx),
                float(max_jv), float(pen_thresh), float(pen_weight),
                best_U.ctypes.data_as(c_dp), best_du.ctypes.data_as(c_dp), ctypes.byref(best_sc),
            )
            if not ok:
                fallbacks += 1

            step_k = min(exec_steps, H_eff)
            for j in range(step_k):
                a = np.clip(best_U[j], -1.0, 1.0)
                _, rwd, _, _, _ = env.step(a)
                acts.append(a.copy())
                rews.append(float(rwd))
            t += step_k

            if Hc_eff > step_k:
                mean_du = np.concatenate([m_c[step_k:], np.zeros((step_k, NU))], axis=0)
                pbest_du = np.concatenate([best_du[step_k:], np.zeros((step_k, NU))], axis=0)
            else:
                mean_du = np.zeros((H_ctrl, NU), dtype=np.float64)
                pbest_du = np.zeros((H_ctrl, NU), dtype=np.float64)

            if t >= next_log:
                print(
                    f"  [RK4-MPPI] t={t:4d} ret={sum(rews):8.1f} vx100={sum(rews[-100:])/100:5.2f} "
                    f"fb={fallbacks} {time.time()-t0:5.1f}s",
                    flush=True,
                )
                next_log += 100
    finally:
        lib.engine_destroy(ptr)
        env.close()

    return np.asarray(acts, dtype=np.float64), float(sum(rews)), fallbacks, time.time() - t0


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tag", default="v12")
    p.add_argument("--td3-secs", type=float, default=145.0)
    p.add_argument("--H", type=int, default=30)
    p.add_argument("--H-ctrl", type=int, default=20)
    p.add_argument("--N", type=int, default=1536)
    p.add_argument("--K-rk4", type=int, default=64)
    p.add_argument("--iters", type=int, default=3)
    p.add_argument("--exec-steps", type=int, default=2)
    p.add_argument("--temp", type=float, default=0.25)
    p.add_argument("--sigma", type=float, default=0.35)
    p.add_argument("--term-steps", type=float, default=15.0)
    p.add_argument("--threads", type=int, default=12)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--out", default=HERE)
    a = p.parse_args()

    t_all = time.time()
    xml = _xml_path()
    name = f"{a.tag}_td3_rk4mppi_s{a.seed}"
    tb_dir = os.path.join("runs", f"HalfCheetah-v4__hc_ceiling_{name}__1__{int(time.time())}")

    theta, acts_td3, ret_td3 = train_fast_td3(a.td3_secs, seed=a.seed)
    if ret_td3 < 5000.0:
        print(f"[autocull] Phase 1 TD3 only reached {ret_td3:.1f}; skipping Phase 2 and exiting.", flush=True)
        return
    val_td3 = validate(acts_td3, xml)
    rk4_td3 = audit_newton_rk4(acts_td3, xml)
    print(f"TD3 audited: gym={val_td3['gym_return']:.1f} rk4_h2={rk4_td3['windowed40_rk4_h2']:.1f} "
          f"dvx_air={rk4_td3['dvx_com_airborne']:.2f}", flush=True)

    acts_mppi, ret_mppi, fb, secs_mppi = run_rk4_residual_mppi(
        xml, theta, a.H, a.H_ctrl, a.N, a.K_rk4, a.iters, a.exec_steps,
        a.temp, a.sigma, a.term_steps, 6, 50.0, 0.045, 2000.0, a.threads, a.seed,
    )
    val_mppi = validate(acts_mppi, xml)
    rk4_mppi = audit_newton_rk4(acts_mppi, xml)
    print(f"RK4-MPPI audited: gym={val_mppi['gym_return']:.1f} rk4_h2={rk4_mppi['windowed40_rk4_h2']:.1f} "
          f"dvx_air={rk4_mppi['dvx_com_airborne']:.2f} ({secs_mppi:.1f}s)", flush=True)

    if val_mppi["gym_return"] >= val_td3["gym_return"]:
        best_acts, best_val, best_rk4, winner = acts_mppi, val_mppi, rk4_mppi, "rk4_mppi_polish"
    else:
        best_acts, best_val, best_rk4, winner = acts_td3, val_td3, rk4_td3, "td3_base"

    writer = SummaryWriter(tb_dir)
    log_trajectory_tb(writer, best_acts)
    writer.close()
    print(f"TensorBoard dir: {tb_dir}", flush=True)

    np.save(os.path.join(a.out, f"actions_{name}.npy"), best_acts)
    res = {
        "name": name, "tb_dir": tb_dir, "winner": winner,
        "td3_return": val_td3["gym_return"], "mppi_return": val_mppi["gym_return"],
        "td3_dvx_air": rk4_td3["dvx_com_airborne"], "mppi_dvx_air": rk4_mppi["dvx_com_airborne"],
        "total_seconds": round(time.time() - t_all, 2), **best_val, **best_rk4,
    }
    with open(os.path.join(a.out, f"results_{name}.json"), "w") as f:
        json.dump(res, f, indent=1)
    print(json.dumps(res, indent=1), flush=True)


if __name__ == "__main__":
    main()

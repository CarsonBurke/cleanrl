"""HalfCheetah-v4 TRUE PHYSICAL ceiling: 40k-SPS CleanRL PPO + C+OpenMP RK4 Residual MPPI (v13).

Uses cleanrl's high-throughput vectorized PPO stack (16 MuJoCo envs, VectorObsNorm,
VectorRewardNorm, GAE, 17->64->64->6 tanh actor) for ~145s (~4M-6M steps on shared GPU)
to learn a 100% physical upright gallop (dvx_com_airborne ~ 0), then exports the exact
normalized actor weights into C+OpenMP (hc_rk4_v13.c) for ~105s of RK4-verified
Policy-Guided Residual MPPI footstrike optimization.
Logs only standard planner/* tags to TensorBoard.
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
from torch.distributions.normal import Normal
from torch.utils.tensorboard import SummaryWriter

from benchmarks.hc_ceiling_v1.mppi_physical_v4 import _xml_path, env_state, validate
from benchmarks.hc_ceiling_v1.mppi_physical_v5 import log_trajectory_tb
from benchmarks.hc_ceiling_v1.mppi_physical_v10 import audit_newton_rk4
from cleanrl.shared.mujoco_env import make_mujoco_vector_env
from cleanrl.shared.vector_norm import VectorObsNorm, VectorRewardNorm

NQ, NV, NU, OBS_DIM = 9, 9, 6, 17
HERE = os.path.dirname(os.path.abspath(__file__))


def _load_c_lib():
    c_src = os.path.join(HERE, "hc_rk4_v13.c")
    so_path = os.path.join(HERE, "libhc_rk4_v13.so")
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


def layer_init(layer, std=np.sqrt(2), bias_const=0.0):
    nn.init.orthogonal_(layer.weight, std)
    nn.init.constant_(layer.bias, bias_const)
    return layer


class PPOAgent(nn.Module):
    def __init__(self):
        super().__init__()
        self.critic = nn.Sequential(
            layer_init(nn.Linear(OBS_DIM, 64)), nn.Tanh(),
            layer_init(nn.Linear(64, 64)), nn.Tanh(),
            layer_init(nn.Linear(64, 1), std=1.0),
        )
        self.actor_mean = nn.Sequential(
            layer_init(nn.Linear(OBS_DIM, 64)), nn.Tanh(),
            layer_init(nn.Linear(64, 64)), nn.Tanh(),
            layer_init(nn.Linear(64, NU), std=0.01),
        )
        self.actor_logstd = nn.Parameter(torch.zeros(1, NU))

    def get_value(self, x):
        return self.critic(x)

    def get_action_and_value(self, x, action=None):
        mean = self.actor_mean(x)
        std = torch.exp(self.actor_logstd.expand_as(mean))
        dist = Normal(mean, std)
        if action is None:
            action = dist.sample()
        return action, dist.log_prob(action).sum(-1), dist.entropy().sum(-1), self.critic(x)

    def export_flat_f64(self, obs_norm):
        om = obs_norm.means.mean(0).astype(np.float64).ravel()
        ois = (1.0 / np.sqrt(obs_norm.variances.mean(0) + obs_norm.epsilon)).astype(np.float64).ravel()
        with torch.no_grad():
            parts = [
                om, ois,
                self.actor_mean[0].weight.cpu().numpy().astype(np.float64).ravel(),
                self.actor_mean[0].bias.cpu().numpy().astype(np.float64).ravel(),
                self.actor_mean[2].weight.cpu().numpy().astype(np.float64).ravel(),
                self.actor_mean[2].bias.cpu().numpy().astype(np.float64).ravel(),
                self.actor_mean[4].weight.cpu().numpy().astype(np.float64).ravel(),
                self.actor_mean[4].bias.cpu().numpy().astype(np.float64).ravel(),
            ]
        return np.ascontiguousarray(np.concatenate(parts), dtype=np.float64)


def eval_ppo_seed1(agent, obs_norm, device):
    env = gym.make("HalfCheetah-v4")
    obs, _ = env.reset(seed=1)
    om = obs_norm.means.mean(0)
    ois = 1.0 / np.sqrt(obs_norm.variances.mean(0) + obs_norm.epsilon)
    acts, ret = [], 0.0
    with torch.no_grad():
        for _ in range(1000):
            on = np.clip((obs - om) * ois, -10.0, 10.0).astype(np.float32)
            a = agent.actor_mean(torch.as_tensor(on, device=device).unsqueeze(0))[0].cpu().numpy()
            a = np.clip(a, -1.0, 1.0)
            obs, r, term, trunc, _ = env.step(a)
            acts.append(a.astype(np.float64))
            ret += float(r)
            if term or trunc:
                break
    env.close()
    return np.asarray(acts, dtype=np.float64), ret


def train_fast_ppo(time_budget, seed=1, num_envs=16, num_steps=128):
    # Pure CPU for tiny 64x64 MLP avoids 128/iter GPU-sync stalls on a busy GPU (>25k SPS!)
    device = torch.device("cpu")
    torch.set_num_threads(2)
    torch.manual_seed(seed)
    np.random.seed(seed)

    envs = make_mujoco_vector_env("HalfCheetah-v4", num_envs=num_envs, num_threads=2)
    obs_norm = VectorObsNorm(num_envs, (OBS_DIM,), clip=10.0)
    rew_norm = VectorRewardNorm(num_envs, gamma=0.99, clip=10.0)

    agent = PPOAgent().to(device)
    optimizer = torch.optim.Adam(agent.parameters(), lr=3e-4, eps=1e-5)

    obs_raw, _ = envs.reset(seed=seed)
    next_obs = torch.as_tensor(obs_norm.normalize(obs_raw), dtype=torch.float32, device=device)
    next_done = torch.zeros(num_envs, device=device)

    b_obs = torch.zeros((num_steps, num_envs, OBS_DIM), device=device)
    b_acts = torch.zeros((num_steps, num_envs, NU), device=device)
    b_logp = torch.zeros((num_steps, num_envs), device=device)
    b_rews = torch.zeros((num_steps, num_envs), device=device)
    b_dones = torch.zeros((num_steps, num_envs), device=device)
    b_vals = torch.zeros((num_steps, num_envs), device=device)

    t0 = time.time()
    next_eval = 25.0
    total_steps = 0
    best_ret = -1e9
    best_acts = None
    best_theta = agent.export_flat_f64(obs_norm)
    batch_size = num_envs * num_steps
    mb_size = 256

    while (time.time() - t0) < time_budget:
        frac = max(0.1, 1.0 - (time.time() - t0) / time_budget)
        optimizer.param_groups[0]["lr"] = 3e-4 * frac

        for step in range(num_steps):
            b_obs[step] = next_obs
            b_dones[step] = next_done
            with torch.no_grad():
                act, logp, _, val = agent.get_action_and_value(next_obs)
                b_vals[step] = val.flatten()
            b_acts[step] = act
            b_logp[step] = logp

            a_np = np.clip(act.cpu().numpy(), -1.0, 1.0)
            obs_raw, rew_raw, terms, truncs, infos = envs.step(a_np)
            dones_np = np.logical_or(terms, truncs)
            rew_n = rew_norm.normalize(rew_raw, dones_np)
            next_obs_np, _ = obs_norm.normalize_step(obs_raw, terms, truncs, infos)
            b_rews[step] = torch.as_tensor(rew_n, dtype=torch.float32, device=device)
            next_obs = torch.as_tensor(next_obs_np, dtype=torch.float32, device=device)
            next_done = torch.as_tensor(dones_np, dtype=torch.float32, device=device)
            total_steps += num_envs

        with torch.no_grad():
            next_val = agent.get_value(next_obs).reshape(1, -1)
            adv = torch.zeros_like(b_rews)
            lastgaelam = 0
            for t in reversed(range(num_steps)):
                if t == num_steps - 1:
                    nextnonterm = 1.0 - next_done
                    nextvalues = next_val
                else:
                    nextnonterm = 1.0 - b_dones[t + 1]
                    nextvalues = b_vals[t + 1]
                delta = b_rews[t] + 0.99 * nextvalues * nextnonterm - b_vals[t]
                adv[t] = lastgaelam = delta + 0.99 * 0.95 * nextnonterm * lastgaelam
            rets = adv + b_vals

        f_obs = b_obs.reshape(-1, OBS_DIM)
        f_acts = b_acts.reshape(-1, NU)
        f_logp = b_logp.reshape(-1)
        f_adv = adv.reshape(-1)
        f_rets = rets.reshape(-1)

        for _ in range(10):
            perm = torch.randperm(batch_size, device=device)
            for start in range(0, batch_size, mb_size):
                mb = perm[start:start + mb_size]
                _, newlogp, ent, newval = agent.get_action_and_value(f_obs[mb], f_acts[mb])
                ratio = (newlogp - f_logp[mb]).exp()
                mb_adv = (f_adv[mb] - f_adv[mb].mean()) / (f_adv[mb].std() + 1e-8)
                pg1 = -mb_adv * ratio
                pg2 = -mb_adv * torch.clamp(ratio, 0.8, 1.2)
                pg_loss = torch.max(pg1, pg2).mean()
                v_loss = 0.5 * ((newval.view(-1) - f_rets[mb]) ** 2).mean()
                loss = pg_loss + 0.5 * v_loss
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(agent.parameters(), 0.5)
                optimizer.step()

        el = time.time() - t0
        if el >= next_eval:
            ev_acts, ev_ret = eval_ppo_seed1(agent, obs_norm, device)
            sps = total_steps / max(el, 1e-6)
            print(f"  [PPO] {el:5.1f}s steps={total_steps:7d} sps={sps:6.0f} eval_ret={ev_ret:8.1f}", flush=True)
            if ev_ret > best_ret:
                best_ret, best_acts, best_theta = ev_ret, ev_acts, agent.export_flat_f64(obs_norm)
            if el >= 60.0 and best_ret < 3000.0:
                print(f"  [autocull] PPO best_ret={best_ret:.1f} < 3000 at {el:.0f}s; aborting.", flush=True)
                break
            next_eval += 25.0

    ev_acts, ev_ret = eval_ppo_seed1(agent, obs_norm, device)
    if ev_ret > best_ret:
        best_ret, best_acts, best_theta = ev_ret, ev_acts, agent.export_flat_f64(obs_norm)
    envs.close()
    print(f"Phase 1 PPO done: best_ret={best_ret:.1f} ({time.time()-t0:.1f}s, steps={total_steps})", flush=True)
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
    p.add_argument("--tag", default="v13")
    p.add_argument("--ppo-secs", type=float, default=150.0)
    p.add_argument("--H", type=int, default=30)
    p.add_argument("--H-ctrl", type=int, default=20)
    p.add_argument("--N", type=int, default=1536)
    p.add_argument("--K-rk4", type=int, default=64)
    p.add_argument("--iters", type=int, default=2)
    p.add_argument("--exec-steps", type=int, default=2)
    p.add_argument("--temp", type=float, default=0.25)
    p.add_argument("--sigma", type=float, default=0.35)
    p.add_argument("--term-steps", type=float, default=15.0)
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--out", default=HERE)
    a = p.parse_args()

    t_all = time.time()
    xml = _xml_path()
    name = f"{a.tag}_ppo_rk4mppi_s{a.seed}"
    tb_dir = os.path.join("runs", f"HalfCheetah-v4__hc_ceiling_{name}__1__{int(time.time())}")

    theta, acts_ppo, ret_ppo = train_fast_ppo(a.ppo_secs, seed=a.seed)
    if ret_ppo < 3000.0:
        print(f"[autocull] Phase 1 PPO only reached {ret_ppo:.1f}; skipping Phase 2.", flush=True)
        return

    val_ppo = validate(acts_ppo, xml)
    rk4_ppo = audit_newton_rk4(acts_ppo, xml)
    print(f"PPO audited: gym={val_ppo['gym_return']:.1f} rk4_h2={rk4_ppo['windowed40_rk4_h2']:.1f} "
          f"dvx_air={rk4_ppo['dvx_com_airborne']:.2f}", flush=True)

    acts_mppi, ret_mppi, fb, secs_mppi = run_rk4_residual_mppi(
        xml, theta, a.H, a.H_ctrl, a.N, a.K_rk4, a.iters, a.exec_steps,
        a.temp, a.sigma, a.term_steps, 6, 50.0, 0.045, 2000.0, a.threads, a.seed,
    )
    val_mppi = validate(acts_mppi, xml)
    rk4_mppi = audit_newton_rk4(acts_mppi, xml)
    print(f"RK4-MPPI audited: gym={val_mppi['gym_return']:.1f} rk4_h2={rk4_mppi['windowed40_rk4_h2']:.1f} "
          f"dvx_air={rk4_mppi['dvx_com_airborne']:.2f} ({secs_mppi:.1f}s)", flush=True)

    if val_mppi["gym_return"] >= val_ppo["gym_return"]:
        best_acts, best_val, best_rk4, winner = acts_mppi, val_mppi, rk4_mppi, "rk4_mppi_polish"
    else:
        best_acts, best_val, best_rk4, winner = acts_ppo, val_ppo, rk4_ppo, "ppo_base"

    writer = SummaryWriter(tb_dir)
    log_trajectory_tb(writer, best_acts)
    writer.close()
    print(f"TensorBoard dir: {tb_dir}", flush=True)

    np.save(os.path.join(a.out, f"actions_{name}.npy"), best_acts)
    res = {
        "name": name, "tb_dir": tb_dir, "winner": winner,
        "ppo_return": val_ppo["gym_return"], "mppi_return": val_mppi["gym_return"],
        "ppo_dvx_air": rk4_ppo["dvx_com_airborne"], "mppi_dvx_air": rk4_mppi["dvx_com_airborne"],
        "total_seconds": round(time.time() - t_all, 2), **best_val, **best_rk4,
    }
    with open(os.path.join(a.out, f"results_{name}.json"), "w") as f:
        json.dump(res, f, indent=1)
    print(json.dumps(res, indent=1), flush=True)


if __name__ == "__main__":
    main()

"""Diagnostic 3: Real-simulator state sensitivity (1e-6 perturbation) & limit-cycle test (Lead 2bd0c678).

Measurement only (real MuJoCo HalfCheetah-v4 physics; never used inside an agent).
Evaluates three policy tiers under BOTH act luck sigma = 0.0 (deterministic) and sigma = 0.1 (CRN paired):
  1. ep024:    ckpt_ep024 (act_P_eps[25], s_norms_eps[24]) across all 8 saved lives of job 50216
  2. ep099:    ckpt_ep099 (act_P_eps[100], s_norms_eps[99]) across all 8 saved lives of job 50216
  3. best_td7: best unmodified 17D HalfCheetah-v4 checkpoint saved in runs/
               (td7_latentq_delight_reference_v10_modal_mean, ~18,017 return)

All policy networks run in float64 on CUDA so 1e-6 perturbations in qvel (~15 m/s) are never quantized
by float32 rounding (1 ULP at 16.0 is 1.9e-6 in fp32!). MuJoCo physics is native float64.

Measurements per (policy_tier, sigma):
  A. Walk & limit-cycle test: 16 independent 1,000-turn episodes per life (128 for ep024/ep099, 16 for best_td7).
     In the late window t in [500, 999], compute translation-invariant 17D return distance
       d(p) = median_{t in [600, 999-p]} ||s_{t+p} - s_t||_2  for periods p = 1..120,
     best period p*, raw d_min = d(p*), normalized d_norm = d_min / rms_s, and fraction settling to a cycle
     (d_norm < 1e-3 strict; < 1e-2 tight).
  B. Unrenormalized twin-copy gap over K = 100 turns:
     32 starts/life (128 for best_td7) sampled at mixed ages t in [150, 850] along the real walk.
     Twin B starts at s_A + 1e-6 * u (isotropic unit vector in 17D (qpos[1:], qvel); identical qpos[0]
     and identical qacc_warmstart), stepped with identical act noise z_t (CRN) for 100 turns.
     Records 17D state gap g_k = ||s_B(k) - s_A(k)||_2 and reward gap |r_B(k) - r_A(k)| for k = 0..100,
     raw implied growth (g_k / 1e-6)^(1/k), and pre-saturation growth rate.
  C. Benettin-renormalized maximal Lyapunov factor L_Ben over 100 turns:
     Rescales the 17D gap s_B - s_A back to eps_0 = 1e-6 every turn (aligning qpos[0] and qacc_warmstart)
     so saturation at the attractor diameter (~10) never caps L_Ben. Reports
       L_Ben(k1..k2) = exp(mean_{t=k1+1..k2} log(||s_B(t) - s_A(t)||_2 / eps_0))
     over t in [10, 100] (after 10-turn alignment onto the leading tangent vector).

Unit tests (asserted before main measurements):
  UT1: eps = 0 twin copies match bit-for-bit (max |s_B - s_A| == 0.0) over 100 steps for sigma = 0 and 0.1.
  UT2: Linearity of 1e-6 vs 1e-7 perturbations over k = 1..5 in float64 (relative diff < 1%).
  UT3: best_td7 unmodified HalfCheetah-v4 deterministic 1,000-turn return > 15,000.

Pre-registered rival guesses (FIXED BEFORE RUNNING):
  Lead (2bd0c678):
    - early 0.1-luck growth/turn >= 1.4
    - ep099: 1.2 - 1.4
    - best policy: 1.0 - 1.15
  Neon (fixed before running; primary unsaturated metric L_Ben(10..100) median across lives):
    N1 (ep024):
      - sigma=0.1: L_Ben in [1.25, 1.55]; unrenormalized 1e-6 gap saturates > 1.0 by turn 40-60.
      - sigma=0.0: lower than sigma=0.1, L_Ben in [1.05, 1.35]; <= 3/8 lives settle on strict cycle (d_norm < 1e-3).
    N2 (ep099):
      - sigma=0.1: L_Ben in [1.10, 1.35] (below ep024, still > 1.05).
      - sigma=0.0: L_Ben in [0.98, 1.15] on healthy lives; >= 4/8 lives settle onto tight cycle (d_norm < 1e-2, p* in [4, 15]).
    N3 (best_td7, ~18k return):
      - sigma=0.0: locks onto strict periodic stride cycle (p* in [4, 12], d_norm < 1e-3), L_Ben in [0.95, 1.05],
                   unrenormalized gap stays < 1e-4 at turn 100.
      - sigma=0.1: L_Ben in [1.05, 1.25] (noticeable jump above sigma=0.0 because 0.1 act luck knocks the
                   high-speed sprint across contact surfaces).
"""
import argparse
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.tensorboard import SummaryWriter

sys.path[:0] = [os.getcwd(), os.path.dirname(os.path.abspath(__file__))]
from cleanrl.one_life_sobolev_v2 import FlatLayout, mlp_fwd_only  # noqa: E402
from cleanrl.shared.mujoco_env import make_mujoco_vector_env  # noqa: E402
from cleanrl.shared.runtime import configure_runtime  # noqa: E402
from cleanrl.shared.timing import PhaseTimer  # noqa: E402

DEFAULT_RUN_DIR = "/var/tmp/oab/neon/one_life_shared_q_v2/one_life_shared_q_v2_b256"
BEST_TD7_CKPT = (
    "runs/HalfCheetah-v4__td7_latentq_delight_reference_v10_modal_mean__1__1791932751/checkpoint.pt"
)
O = 17
A = 6
T_EP = 1000
K_HORIZON = 100
EPS0 = 1e-6


# ---------------------------------------------------------------------------
# Best TD7 (v10_modal_mean) policy wrapper in float64
# ---------------------------------------------------------------------------
def avg_l1_norm(x: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    return x / x.abs().mean(-1, keepdim=True).clamp(min=eps)


class TD7Actor(nn.Module):
    def __init__(self, state_dim=17, action_dim=6, zs_dim=256, hdim=256):
        super().__init__()
        self.l0 = nn.Linear(state_dim, hdim)
        self.l1 = nn.Linear(zs_dim + hdim, hdim)
        self.l2 = nn.Linear(hdim, hdim)
        self.l3 = nn.Linear(hdim, action_dim)
        self.l3_logstd = nn.Linear(hdim, action_dim)

    def forward(self, state: torch.Tensor, zs: torch.Tensor) -> torch.Tensor:
        a = avg_l1_norm(self.l0(state))
        a = torch.cat([a, zs], dim=-1)
        a = F.relu(self.l1(a))
        a = F.relu(self.l2(a))
        return torch.tanh(self.l3(a))


class TD7Encoder(nn.Module):
    def __init__(self, state_dim=17, action_dim=6, zs_dim=256, hdim=256):
        super().__init__()
        self.zs1 = nn.Linear(state_dim, hdim)
        self.zs2 = nn.Linear(hdim, hdim)
        self.zs3 = nn.Linear(hdim, zs_dim)
        self.zsa1 = nn.Linear(zs_dim + action_dim, hdim)
        self.zsa2 = nn.Linear(hdim, hdim)
        self.zsa3 = nn.Linear(hdim, zs_dim)

    def zs(self, state: torch.Tensor) -> torch.Tensor:
        z = F.elu(self.zs1(state))
        z = F.elu(self.zs2(z))
        return avg_l1_norm(self.zs3(z))


def load_td7_policy_fn(ckpt_path: str, dev: torch.device):
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    models = ck["agent"]["models"]
    enc = TD7Encoder().to(dev, dtype=torch.float64)
    act = TD7Actor().to(dev, dtype=torch.float64)
    enc.load_state_dict({k: v.to(torch.float64) for k, v in models["fixed_encoder"].items()})
    act.load_state_dict({k: v.to(torch.float64) for k, v in models["actor"].items()})
    enc.eval()
    act.eval()

    @torch.no_grad()
    def policy_mean(obs_np: np.ndarray) -> np.ndarray:
        # obs_np: [N, 17] float64
        x = torch.as_tensor(obs_np, device=dev, dtype=torch.float64)
        zs = enc.zs(x)
        m = act(x, zs)
        return m.cpu().numpy()

    return policy_mean


def load_lives_policy_fn(tr: dict, ep_idx: int, dev: torch.device):
    """Return a batched float64 policy_mean(obs_np [L, B, 17]) -> [L, B, 6] for all L=8 lives."""
    lay = FlatLayout(O, (128, 128), A)
    act_P = tr["act_P_eps"][ep_idx].to(dev, dtype=torch.float64)  # [L, P]
    pol = lay.unpack(act_P)
    nm = torch.as_tensor(tr["s_norms_eps"][ep_idx - 1], device=dev, dtype=torch.float64)  # [L, 34]
    mu = nm[:, None, :O]
    sd = nm[:, None, O:]

    @torch.no_grad()
    def policy_mean(obs_np: np.ndarray) -> np.ndarray:
        # obs_np: [L, B, 17] float64
        x = torch.as_tensor(obs_np, device=dev, dtype=torch.float64)
        xn = ((x - mu) / sd).clamp(-10.0, 10.0)
        m = mlp_fwd_only(*pol, xn).clamp(-1.0, 1.0)
        return m.cpu().numpy()

    return policy_mean


# ---------------------------------------------------------------------------
# MuJoCo state helpers (exact float64 qpos/qvel + warmstart sync)
# ---------------------------------------------------------------------------
def get_states(envs) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n = envs.num_envs
    qpos = np.empty((n, 9), dtype=np.float64)
    qvel = np.empty((n, 9), dtype=np.float64)
    warm = np.empty((n, 9), dtype=np.float64)
    for i, b in enumerate(envs._bases):
        qpos[i] = b.data.qpos
        qvel[i] = b.data.qvel
        warm[i] = b.data.qacc_warmstart
    return qpos, qvel, warm


def set_states(envs, qpos: np.ndarray, qvel: np.ndarray, warm: np.ndarray | None = None):
    for i, b in enumerate(envs._bases):
        if warm is not None:
            b.data.qacc_warmstart[:] = warm[i]
        else:
            b.data.qacc_warmstart[:] = 0.0
        b.set_state(qpos[i], qvel[i])
    envs._episode_lengths[:] = 0
    envs._episode_returns[:] = 0.0
    envs._ready = True


def obs_from_qv(qpos: np.ndarray, qvel: np.ndarray) -> np.ndarray:
    return np.concatenate([qpos[..., 1:], qvel], axis=-1)


def make_perturbed_qv(qpos_a: np.ndarray, qvel_a: np.ndarray, unit_dir: np.ndarray, eps: float):
    qpos_b = qpos_a.copy()
    qvel_b = qvel_a.copy()
    qpos_b[..., 1:] += eps * unit_dir[..., :8]
    qvel_b += eps * unit_dir[..., 8:]
    return qpos_b, qvel_b


# ---------------------------------------------------------------------------
# Unit tests UT1, UT2, UT3
# ---------------------------------------------------------------------------
def run_unit_tests(policy_lives_fn, policy_td7_fn, num_threads: int):
    print("Running unit tests UT1-UT3 ...", flush=True)
    # UT1: bit-exact twin identity at eps = 0 over 100 steps for sigma = 0 and 0.1
    envs = make_mujoco_vector_env("HalfCheetah-v4", 16, num_threads=min(4, num_threads))
    try:
        obs, _ = envs.reset(seed=101)
        qpos, qvel, warm = get_states(envs)
        # Copy first 8 onto second 8 with zero warmstart
        qpos[8:] = qpos[:8]
        qvel[8:] = qvel[:8]
        warm[:] = 0.0
        set_states(envs, qpos, qvel, warm)
        rng = np.random.default_rng(777)
        for sigma in (0.0, 0.1):
            set_states(envs, qpos, qvel, warm)
            cur_obs = obs_from_qv(qpos, qvel)
            max_diff = 0.0
            for _ in range(100):
                # Shape [8, 2, 17] where idx 0 is A and idx 1 is B
                obs_2 = np.stack([cur_obs[:8], cur_obs[8:]], axis=1)
                m = policy_lives_fn(obs_2)  # [8, 2, 6]
                if sigma > 0.0:
                    z = rng.standard_normal((8, 1, A))
                    act_2 = np.clip(m + sigma * z, -1.0, 1.0)
                else:
                    act_2 = m
                act = np.concatenate([act_2[:, 0], act_2[:, 1]], axis=0)
                cur_obs, _, _, _, _ = envs.step(act)
                max_diff = max(max_diff, float(np.max(np.abs(cur_obs[:8] - cur_obs[8:]))))
            assert max_diff == 0.0, f"UT1 FAILED at sigma={sigma}: max_diff={max_diff}"
        print("  UT1 PASS: eps=0 twin copies are bit-exact (max_diff=0.0) over 100 steps (sigma=0, 0.1).", flush=True)

        # UT2: Linearity of 1e-6 vs 1e-7 over k=1..5 (in float64, away from birth via 50-step warmup)
        envs.reset(seed=202)
        cur_obs = obs_from_qv(*get_states(envs)[:2])
        for _ in range(50):
            m = policy_lives_fn(cur_obs.reshape(8, 2, O)).reshape(16, A)
            cur_obs, _, _, _, _ = envs.step(m)
        qp0, qv0, wm0 = get_states(envs)
        rng2 = np.random.default_rng(888)
        u = rng2.standard_normal((8, O))
        u /= np.linalg.norm(u, axis=-1, keepdims=True)
        ratios = {}
        for eps in (1e-6, 1e-7):
            qp = np.concatenate([qp0[:8], qp0[:8]], axis=0)
            qv = np.concatenate([qv0[:8], qv0[:8]], axis=0)
            wm = np.concatenate([wm0[:8], wm0[:8]], axis=0)
            qp[8:], qv[8:] = make_perturbed_qv(qp0[:8], qv0[:8], u, eps)
            set_states(envs, qp, qv, wm)
            cur_obs = obs_from_qv(qp, qv)
            gs = []
            for _ in range(5):
                obs_2 = np.stack([cur_obs[:8], cur_obs[8:]], axis=1)
                act_2 = policy_lives_fn(obs_2)
                act = np.concatenate([act_2[:, 0], act_2[:, 1]], axis=0)
                cur_obs, _, _, _, _ = envs.step(act)
                gs.append(np.linalg.norm(cur_obs[8:] - cur_obs[:8], axis=-1) / eps)
            ratios[eps] = np.stack(gs, axis=0)  # [5, 8]
        rel_err = np.median(np.abs(ratios[1e-6] - ratios[1e-7]) / np.maximum(ratios[1e-7], 1e-12))
        assert rel_err < 0.01, f"UT2 FAILED: median rel_err(1e-6 vs 1e-7) = {rel_err:.4f}"
        print(f"  UT2 PASS: 1e-6 vs 1e-7 linear scaling median rel_err = {rel_err:.2e} over k=1..5.", flush=True)
    finally:
        envs.close()

    # UT3: Verify best_td7 return > 15,000 on unmodified HalfCheetah-v4
    envs_td = make_mujoco_vector_env("HalfCheetah-v4", 4, num_threads=min(4, num_threads))
    try:
        obs, _ = envs_td.reset(seed=303)
        rets = np.zeros(4, dtype=np.float64)
        for _ in range(T_EP):
            act = policy_td7_fn(obs.astype(np.float64))
            obs, rew, _, _, _ = envs_td.step(act)
            rets += rew
        mean_ret = float(rets.mean())
        assert mean_ret > 15000.0, f"UT3 FAILED: best_td7 deterministic return = {mean_ret:.1f} <= 15000"
        print(f"  UT3 PASS: best_td7 deterministic 1000-turn return = {mean_ret:.1f} (4 eps).", flush=True)
    finally:
        envs_td.close()


# ---------------------------------------------------------------------------
# Cycle analysis on a 1,000-turn trajectory [N_ep, T, 17]
# ---------------------------------------------------------------------------
def analyze_cycles(traj_s: np.ndarray, max_period: int = 120):
    """traj_s: [L, N_ep, T, 17] -> per-life cycle metrics on late window t in [500, 999]."""
    L, N_ep, T, _ = traj_s.shape
    late = traj_s[:, :, 500:, :]  # [L, N_ep, 500, 17]
    # State RMS per episode
    rms_s = np.sqrt(np.mean(np.sum((late - late.mean(axis=2, keepdims=True)) ** 2, axis=-1), axis=-1))  # [L, N_ep]
    # Candidate periods p = 1..max_period on t in [100, 500-p) of late (i.e. ep steps 600..999-p)
    best_p = np.zeros((L, N_ep), dtype=np.int32)
    best_d = np.full((L, N_ep), np.inf, dtype=np.float64)
    for p in range(1, max_period + 1):
        diff = np.linalg.norm(late[:, :, 100 + p : 500, :] - late[:, :, 100 : 500 - p, :], axis=-1)  # [L, N_ep, 400-p]
        med_d = np.median(diff, axis=-1)  # [L, N_ep]
        better = med_d < best_d
        best_d = np.where(better, med_d, best_d)
        best_p = np.where(better, p, best_p)
    d_norm = best_d / np.maximum(rms_s, 1e-8)
    return {
        "best_p": best_p,       # [L, N_ep]
        "best_d": best_d,       # [L, N_ep]
        "rms_s": rms_s,         # [L, N_ep]
        "d_norm": d_norm,       # [L, N_ep]
    }


# ---------------------------------------------------------------------------
# Run full measurement suite for one tier (L lives, policy_mean([L, B, 17]) -> [L, B, 6])
# ---------------------------------------------------------------------------
def measure_tier(
    name: str,
    L: int,
    policy_mean_fn,
    n_ep: int,
    n_starts: int,
    num_threads: int,
    seed: int,
    timer: PhaseTimer,
):
    results = {}
    for s_idx, sigma in enumerate((0.0, 0.1)):
        rng = np.random.default_rng(seed + 1000 * s_idx)

        # --- Measurement A: Full 1,000-turn walks ---
        n_walk = L * n_ep
        envs_w = make_mujoco_vector_env("HalfCheetah-v4", n_walk, num_threads=num_threads)
        try:
            obs, _ = envs_w.reset(seed=seed + 100 * s_idx)
            traj_s = np.empty((L, n_ep, T_EP, O), dtype=np.float64)
            traj_qp = np.empty((L, n_ep, T_EP, 9), dtype=np.float64)
            traj_qv = np.empty((L, n_ep, T_EP, 9), dtype=np.float64)
            traj_wm = np.empty((L, n_ep, T_EP, 9), dtype=np.float64)
            ep_rets = np.zeros((L, n_ep), dtype=np.float64)
            ep_late_r = np.zeros((L, n_ep), dtype=np.float64)
            for t in range(T_EP):
                qp, qv, wm = get_states(envs_w)
                cur_s = obs_from_qv(qp, qv).reshape(L, n_ep, O)
                traj_s[:, :, t] = cur_s
                traj_qp[:, :, t] = qp.reshape(L, n_ep, 9)
                traj_qv[:, :, t] = qv.reshape(L, n_ep, 9)
                traj_wm[:, :, t] = wm.reshape(L, n_ep, 9)
                with timer.span("rollout"):
                    m = policy_mean_fn(cur_s)  # [L, n_ep, 6]
                    if sigma > 0.0:
                        act = np.clip(m + sigma * rng.standard_normal((L, n_ep, A)), -1.0, 1.0)
                    else:
                        act = m
                with timer.span("env", use_cuda=False):
                    _, rew, _, _, _ = envs_w.step(act.reshape(n_walk, A))
                rew_2 = rew.reshape(L, n_ep)
                ep_rets += rew_2
                if t >= 500:
                    ep_late_r += rew_2 / 500.0
        finally:
            envs_w.close()

        cyc = analyze_cycles(traj_s, max_period=120)

        # Sample n_starts distinct start states per life from mixed ages t in [150, 850]
        start_qp = np.empty((L, n_starts, 9), dtype=np.float64)
        start_qv = np.empty((L, n_starts, 9), dtype=np.float64)
        start_wm = np.empty((L, n_starts, 9), dtype=np.float64)
        for l in range(L):
            ep_ids = np.arange(n_starts) % n_ep
            ages = rng.integers(150, 851, size=n_starts)
            for i in range(n_starts):
                start_qp[l, i] = traj_qp[l, ep_ids[i], ages[i]]
                start_qv[l, i] = traj_qv[l, ep_ids[i], ages[i]]
                start_wm[l, i] = traj_wm[l, ep_ids[i], ages[i]]
        del traj_qp, traj_qv, traj_wm, traj_s

        # Isotropic unit perturbation directions in 17D (qpos[1:], qvel)
        u_dir = rng.standard_normal((L, n_starts, O))
        u_dir /= np.linalg.norm(u_dir, axis=-1, keepdims=True)
        # Pre-generate CRN noise stream for both Pass B and Pass C [K_HORIZON, L, n_starts, A]
        z_stream = rng.standard_normal((K_HORIZON, L, n_starts, A)) if sigma > 0.0 else None

        n_pairs = L * n_starts
        envs_t = make_mujoco_vector_env("HalfCheetah-v4", 2 * n_pairs, num_threads=num_threads)
        try:
            envs_t.reset(seed=seed + 500 + s_idx)

            # --- Measurement B: Unrenormalized twin-copy gap over K = 100 turns ---
            qp_a = start_qp.reshape(n_pairs, 9)
            qv_a = start_qv.reshape(n_pairs, 9)
            wm_a = start_wm.reshape(n_pairs, 9)
            qp_b, qv_b = make_perturbed_qv(qp_a, qv_a, u_dir.reshape(n_pairs, O), EPS0)
            set_states(
                envs_t,
                np.concatenate([qp_a, qp_b], axis=0),
                np.concatenate([qv_a, qv_b], axis=0),
                np.concatenate([wm_a, wm_a], axis=0),
            )
            cur_s_all = obs_from_qv(
                np.concatenate([qp_a, qp_b], axis=0), np.concatenate([qv_a, qv_b], axis=0)
            )
            gap_unren = np.empty((K_HORIZON + 1, L, n_starts), dtype=np.float64)
            rgap_unren = np.empty((K_HORIZON, L, n_starts), dtype=np.float64)
            gap_unren[0] = np.linalg.norm(
                (cur_s_all[n_pairs:] - cur_s_all[:n_pairs]).reshape(L, n_starts, O), axis=-1
            )
            for k in range(K_HORIZON):
                s_a = cur_s_all[:n_pairs].reshape(L, n_starts, O)
                s_b = cur_s_all[n_pairs:].reshape(L, n_starts, O)
                with timer.span("rollout"):
                    m_both = policy_mean_fn(np.concatenate([s_a, s_b], axis=1))  # [L, 2*n_starts, 6]
                    m_a = m_both[:, :n_starts]
                    m_b = m_both[:, n_starts:]
                    if sigma > 0.0:
                        zk = z_stream[k]
                        act_a = np.clip(m_a + sigma * zk, -1.0, 1.0)
                        act_b = np.clip(m_b + sigma * zk, -1.0, 1.0)
                    else:
                        act_a, act_b = m_a, m_b
                    act_all = np.concatenate([act_a.reshape(n_pairs, A), act_b.reshape(n_pairs, A)], axis=0)
                with timer.span("env", use_cuda=False):
                    cur_s_all, rew_all, _, _, _ = envs_t.step(act_all)
                cur_s_all = cur_s_all.astype(np.float64, copy=False)
                gap_unren[k + 1] = np.linalg.norm(
                    (cur_s_all[n_pairs:] - cur_s_all[:n_pairs]).reshape(L, n_starts, O), axis=-1
                )
                rgap_unren[k] = np.abs((rew_all[n_pairs:] - rew_all[:n_pairs]).reshape(L, n_starts))

            # --- Measurement C: Benettin-renormalized maximal Lyapunov factor over K = 100 turns ---
            set_states(
                envs_t,
                np.concatenate([qp_a, qp_b], axis=0),
                np.concatenate([qv_a, qv_b], axis=0),
                np.concatenate([wm_a, wm_a], axis=0),
            )
            cur_s_all = obs_from_qv(
                np.concatenate([qp_a, qp_b], axis=0), np.concatenate([qv_a, qv_b], axis=0)
            )
            ben_ratios = np.empty((K_HORIZON, L, n_starts), dtype=np.float64)
            for k in range(K_HORIZON):
                s_a = cur_s_all[:n_pairs].reshape(L, n_starts, O)
                s_b = cur_s_all[n_pairs:].reshape(L, n_starts, O)
                with timer.span("rollout"):
                    m_both = policy_mean_fn(np.concatenate([s_a, s_b], axis=1))
                    m_a = m_both[:, :n_starts]
                    m_b = m_both[:, n_starts:]
                    if sigma > 0.0:
                        zk = z_stream[k]
                        act_a = np.clip(m_a + sigma * zk, -1.0, 1.0)
                        act_b = np.clip(m_b + sigma * zk, -1.0, 1.0)
                    else:
                        act_a, act_b = m_a, m_b
                    act_all = np.concatenate([act_a.reshape(n_pairs, A), act_b.reshape(n_pairs, A)], axis=0)
                with timer.span("env", use_cuda=False):
                    _, _, _, _, _ = envs_t.step(act_all)
                    qp_now, qv_now, wm_now = get_states(envs_t)
                s_a_now = obs_from_qv(qp_now[:n_pairs], qv_now[:n_pairs])
                s_b_now = obs_from_qv(qp_now[n_pairs:], qv_now[n_pairs:])
                diff = s_b_now - s_a_now  # [n_pairs, 17]
                norms = np.linalg.norm(diff, axis=-1)  # [n_pairs]
                ben_ratios[k] = (norms / EPS0).reshape(L, n_starts)
                # Renormalize twin B back to eps_0 along diff (if norm vanishes, keep random unit dir)
                safe_n = np.where(norms > 1e-15, norms, 1.0)
                u_next = diff / safe_n[:, None]
                zero_mask = norms <= 1e-15
                if np.any(zero_mask):
                    u_rand = rng.standard_normal((int(zero_mask.sum()), O))
                    u_rand /= np.linalg.norm(u_rand, axis=-1, keepdims=True)
                    u_next[zero_mask] = u_rand
                qp_b_new, qv_b_new = make_perturbed_qv(qp_now[:n_pairs], qv_now[:n_pairs], u_next, EPS0)
                # Only update twin B states (twin A stays completely untouched!)
                with timer.span("env", use_cuda=False):
                    for j in range(n_pairs):
                        b = envs_t._bases[n_pairs + j]
                        b.data.qacc_warmstart[:] = wm_now[j]
                        b.set_state(qp_b_new[j], qv_b_new[j])
                    envs_t._episode_lengths[:] = 0
                cur_s_all = np.concatenate([s_a_now, obs_from_qv(qp_b_new, qv_b_new)], axis=0)
        finally:
            envs_t.close()

        results[sigma] = {
            "ep_rets": ep_rets,           # [L, n_ep]
            "ep_late_r": ep_late_r,       # [L, n_ep]
            "cyc": cyc,
            "gap_unren": gap_unren,       # [K+1, L, n_starts]
            "rgap_unren": rgap_unren,     # [K, L, n_starts]
            "ben_ratios": ben_ratios,     # [K, L, n_starts]
        }
    return results


def summarize_tier(name: str, res: dict, sw: SummaryWriter):
    print(f"\n==================== {name} ====================", flush=True)
    for sigma in (0.0, 0.1):
        d = res[sigma]
        ep_rets = d["ep_rets"]         # [L, n_ep]
        cyc = d["cyc"]
        gap = d["gap_unren"]           # [K+1, L, n_starts]
        rgap = d["rgap_unren"]         # [K, L, n_starts]
        ben = d["ben_ratios"]          # [K, L, n_starts]
        L = ep_rets.shape[0]

        # Per-life unsaturated Benettin Lyapunov growth factor per turn (turns 10..100, and 1..100)
        log_ben = np.log(np.maximum(ben, 1e-15))
        L_ben_10_100 = np.exp(log_ben[10:].mean(axis=(0, 2)))     # [L]
        L_ben_0_100 = np.exp(log_ben.mean(axis=(0, 2)))           # [L]
        L_ben_10_30 = np.exp(log_ben[10:30].mean(axis=(0, 2)))    # [L]
        L_ben_turn = np.exp(log_ben.mean(axis=(1, 2)))            # [K]

        # Unrenormalized geometric mean gap per turn [K+1, L]
        g_geo_life = np.exp(np.log(np.maximum(gap, 1e-15)).mean(axis=2))   # [K+1, L]
        g_med_life = np.median(gap, axis=2)                                # [K+1, L]
        # Implied raw per-turn factor (g_k / 1e-6)^(1/k)
        ks_show = (1, 2, 4, 8, 16, 30, 50, 100)
        g_geo_all = np.exp(np.log(np.maximum(gap, 1e-15)).mean(axis=(1, 2)))  # [K+1]
        r_med_all = np.median(rgap, axis=(1, 2))                              # [K]

        # Log curves to TensorBoard
        tag_s = f"{name}/sig{int(round(sigma * 10))}"
        for k in range(1, K_HORIZON + 1):
            sw.add_scalar(f"{tag_s}/log10_gap_geo", math.log10(max(g_geo_all[k], 1e-15)), k)
            sw.add_scalar(f"{tag_s}/implied_growth_per_turn", (g_geo_all[k] / EPS0) ** (1.0 / k), k)
            sw.add_scalar(f"{tag_s}/benettin_step_factor", float(L_ben_turn[k - 1]), k)
            sw.add_scalar(f"{tag_s}/benettin_cum_factor", float(np.exp(log_ben[:k].mean())), k)
            sw.add_scalar(f"{tag_s}/reward_gap_med", float(r_med_all[k - 1]), k)

        ret_life = ep_rets.mean(axis=1)
        d_norm_life = np.median(cyc["d_norm"], axis=1)
        p_med_life = np.median(cyc["best_p"], axis=1)
        strict_cyc_ep = (cyc["d_norm"] < 1e-3).mean()
        tight_cyc_ep = (cyc["d_norm"] < 1e-2).mean()
        strict_cyc_lives = int((d_norm_life < 1e-3).sum())
        tight_cyc_lives = int((d_norm_life < 1e-2).sum())

        print(
            f"  [sigma={sigma:.1f}] ret: med={np.median(ret_life):7.1f} mean={ret_life.mean():7.1f} | "
            f"L_Ben(10..100): med={np.median(L_ben_10_100):.4f} mean={L_ben_10_100.mean():.4f} "
            f"range=[{L_ben_10_100.min():.4f}, {L_ben_10_100.max():.4f}] | "
            f"L_Ben(10..30)={np.median(L_ben_10_30):.4f}",
            flush=True,
        )
        print(
            f"    Unrenorm geo gap g_k: "
            + " ".join(f"k{k}={g_geo_all[k]:.2e}" for k in ks_show),
            flush=True,
        )
        print(
            f"    Implied (g_k/1e-6)^(1/k): "
            + " ".join(f"k{k}={(g_geo_all[k]/EPS0)**(1.0/k):.3f}" for k in (1, 4, 10, 20, 30, 50, 100)),
            flush=True,
        )
        print(
            f"    Cycle (late 500..999): d_norm med={np.median(d_norm_life):.2e} | "
            f"strict(<1e-3): {strict_cyc_lives}/{L} lives ({100*strict_cyc_ep:.1f}% eps) | "
            f"tight(<1e-2): {tight_cyc_lives}/{L} lives ({100*tight_cyc_ep:.1f}% eps)",
            flush=True,
        )
        if L > 1:
            print("    Per-life: life |   ret   | L_Ben(10-100) | g_k=30    | g_k=100   |  p*  | d_norm", flush=True)
            for l in range(L):
                print(
                    f"              L{l:d}   | {ret_life[l]:7.1f} |    {L_ben_10_100[l]:7.4f}    | "
                    f"{g_geo_life[30, l]:9.2e} | {g_geo_life[100, l]:9.2e} | {p_med_life[l]:4.0f} | {d_norm_life[l]:.2e}",
                    flush=True,
                )
        else:
            # Show distribution across the 16 episodes for best_td7
            p_vals, p_cnts = np.unique(cyc["best_p"][0], return_counts=True)
            top_p = sorted(zip(p_cnts, p_vals), reverse=True)[:4]
            print(
                f"    best_td7 16-ep cycle periods (count, p*): {[(int(c), int(p)) for c, p in top_p]} | "
                f"d_norm min/med/max = {cyc['d_norm'][0].min():.2e} / {np.median(cyc['d_norm'][0]):.2e} / {cyc['d_norm'][0].max():.2e} | "
                f"late_r std across eps = {d['ep_late_r'][0].std():.4f}",
                flush=True,
            )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp-name", default="sensitivity_diag_v1")
    ap.add_argument("--run-dir", default=DEFAULT_RUN_DIR)
    ap.add_argument("--best-ckpt", default=BEST_TD7_CKPT)
    ap.add_argument("--env-threads", type=int, default=8)
    ap.add_argument("--n-ep", type=int, default=16)
    ap.add_argument("--n-starts", type=int, default=32)
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args()

    configure_runtime(matmul_precision="highest", allow_tf32=False)
    dev = torch.device("cuda")
    t0 = time.time()
    timer = PhaseTimer()

    tr = torch.load(f"{args.run_dir}/traj_life.pt", map_location="cpu", weights_only=False)
    pol_ep24 = load_lives_policy_fn(tr, ep_idx=25, dev=dev)
    pol_ep99 = load_lives_policy_fn(tr, ep_idx=100, dev=dev)
    pol_best_raw = load_td7_policy_fn(args.best_ckpt, dev=dev)

    def pol_best_batched(obs_np: np.ndarray) -> np.ndarray:
        # [1, B, 17] -> [1, B, 6]
        return pol_best_raw(obs_np[0])[None, :, :]

    run_unit_tests(pol_ep24, pol_best_raw, num_threads=args.env_threads)

    tag = int(time.time())
    sw = SummaryWriter(f"runs/HalfCheetah-v4__{args.exp_name}__{args.seed}__{tag}")
    all_res = {}
    try:
        all_res["ep024"] = measure_tier(
            "ep024", 8, pol_ep24, args.n_ep, args.n_starts, args.env_threads, args.seed + 10, timer
        )
        summarize_tier("ep024", all_res["ep024"], sw)

        all_res["ep099"] = measure_tier(
            "ep099", 8, pol_ep99, args.n_ep, args.n_starts, args.env_threads, args.seed + 20, timer
        )
        summarize_tier("ep099", all_res["ep099"], sw)

        all_res["best_td7"] = measure_tier(
            "best_td7", 1, pol_best_batched, args.n_ep, 128, args.env_threads, args.seed + 30, timer
        )
        summarize_tier("best_td7", all_res["best_td7"], sw)
    finally:
        sw.close()

    out_path = f"{args.run_dir}/{args.exp_name}.pt"
    torch.save(all_res, out_path)
    wall = time.time() - t0
    stats = timer.summary()
    vram_gb = torch.cuda.max_memory_allocated() / (2**30)
    print(
        f"\nSaved {out_path} | wall={wall:.1f}s | phases env={stats.get('env', {}).get('total_s', 0):.1f}s "
        f"rollout={stats.get('rollout', {}).get('total_s', 0):.1f}s | peak_vram_alloc={vram_gb:.2f}G",
        flush=True,
    )


if __name__ == "__main__":
    main()

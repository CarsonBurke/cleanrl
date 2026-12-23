# TD7 SELVES v7 (Adaptive): Basis-Invariant Rising-Bandit & Signed-Cone Tabu Selves.
#
# Key ideas (zero privileged info, exact O(d) invariance, Hopper/Walker2d/HalfCheetah transfer):
#   1. Basis-invariant feature space: OnlineSPDWhitener (trust-region geodesic M_2^{-1/2}, frozen mu_0)
#      + exact dual-space Matrix PopArt (contravariant psi_z, z_bar_pay, archive b_j; covariant u_r, w_m)
#      + survival feature H_k in phi_full = [r, 1.0, z(s')] so pay-centered intrinsic rewards prevent
#      suicide bias on terminating envs. Reward-orthogonalized subspace P_perp = I - u_r u_r^T eliminates
#      v3's -vx collapse without naming sensors.
#   2. Full-rank controllable-persistence spectral basis Sigma_ctrl_H (episode-truncation-normalized
#      medium-horizon discounted averages, state-residualized) + Signed-Cone Tabu Archive B (signed half-
#      space suppression so a failed -w never suppresses +w).
#   3. Modular K = 1 + M decoupled heads (EnsembleActor / EnsembleCritic) sharing one SALE Encoder with
#      3-snapshot ObsEncoder alignment. Every slot receives 100% off-policy gradient updates per step;
#      only env rollouts (whole episodes, zero mid-episode switching) are allocated via an exact conjugate
#      NIG Student-t Bayesian Rising Bandit on deterministic evals (J_target = J_pay + 0.05*S, plus clone
#      rejection). Wirehead-proof empirical margin_m drives Lagrangian continuation alpha_m in [5, 85] deg.
#   4. Strictly on-policy Bellman targets for all K slots (zero V_GPI/become bias, clamped H_k, per-slot
#      Q_pay bounds, O(d)-invariant RadialTargetBounds on psi_z). Verified Tier 2 Ground-Truth Head
#      Promotion transfers superior basins to slot 0 (pay) cleanly upon 5-episode confirmation.
#
# charts/episodic_return is always the single deterministic pay policy pi_0 (slot 0).
from __future__ import annotations

import json
import math
import os
import random
import time
from dataclasses import dataclass
from typing import Optional, Sequence

import gymnasium as gym
import mujoco
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import tyro
from scipy.stats import t as student_t
from torch.utils.tensorboard import SummaryWriter

from cleanrl.shared.runtime import configure_runtime
from cleanrl.shared.timing import PhaseTimer
from cleanrl.td7.selves.selves_core import (
    OBS_MODES,
    Encoder,
    EnsembleActor,
    EnsembleCritic,
    EnsembleLinear,
    HierarchicalLAPBuffer,
    HostEnsemblePolicy,
    HostWhitener,
    MultiStepGraphRunner,
    ObsEncoder,
    OnlineDriftDetector,
    OnlineSPDWhitener,
    PerComponentTargetBounds,
    RadialTargetBounds,
    apply_matrix_popart_,
    lap_huber,
    make_orthogonal_matrix,
)


@dataclass
class Args:
    exp_name: str = os.path.basename(__file__)[: -len(".py")]
    """the name of this experiment"""
    seed: int = 1
    """seed of the experiment"""
    save_model: bool = True
    """whether to save model checkpoints into `runs/{run_name}`"""
    checkpoint_steps: str = "400000,800000"
    """comma-separated env steps at which to save intermediate checkpoints"""
    compile: bool = True
    """compile loss functions with Inductor before capturing CUDA graphs"""

    # Observation encoding & rotational invariance
    obs_mode: str = "zca_fourier"
    """observation lift: raw | sincos_pitch | perdim_fourier | rotinv_fourier | zca | zca_fourier"""
    obs_rotation_seed: int = -1
    """if >= 0, apply a fixed Haar-random orthogonal matrix Q to raw obs before the agent sees it"""
    isotropic_init: bool = True
    """use isotropic Gaussian N(0, 1/fan_in) + zero bias on layer-0 of Encoder/Actor/Critic"""
    lin_dim: int = 64
    """linear-branch width for rotinv_fourier"""
    n_fourier: int = 64
    """number of learned Fourier frequencies (produces 2*n_fourier sin/cos dims)"""
    learnable_fourier: bool = True
    """whether W_f, b_f in rotinv_fourier / zca_fourier are updated by critic gradients"""
    fourier_lr: float = 5e-5
    """low learning rate for obs_encoder.fourier_proj"""
    obs_grad_clip: float = 1.0
    """max L2 grad norm for obs_encoder parameters (0 disables)"""
    zca_delta_max: float = 0.05
    """trust-region log-eigenvalue clamp per flush for obs_encoder OnlineSPDWhitener"""
    zca_tau_log: float = 0.10
    """log-Euclidean EMA rate for obs_encoder OnlineSPDWhitener"""

    # Feature-space PopArt & controllable-persistence basis
    feat_delta_max: float = 0.08
    """trust-region log-eigenvalue clamp (<= 0.10) for feature-space OnlineSPDWhitener"""
    feat_tau_log: float = 0.10
    """log-Euclidean EMA rate for feature-space OnlineSPDWhitener"""
    feat_update_batch: int = 8192
    """replay sample size used to estimate M_2 for feature-space OnlineSPDWhitener"""
    persist_horizon: int = 20
    """multi-step horizon H for controllable-persistence basis Sigma_ctrl_H"""
    persist_gamma: float = 0.90
    """discount factor gamma_f inside Sigma_ctrl_H"""
    persist_ridge: float = 1e-2
    """isotropic ridge regularization for state-residualized Sigma_ctrl_H"""

    # Adaptive explorer slots, Lagrangian continuation & Bayesian Rising Bandit
    num_explorers: int = 4
    """number of active explorer slots M (total slots K = 1 + M)"""
    distinct_delta: float = 1.0
    """target sustained behavioral distinctness margin in whitened std units"""
    dual_lr: float = 0.05
    """dual ascent step size for Lagrangian continuation angle alpha_m"""
    alpha_min_deg: float = 5.0
    """minimum continuation angle (deg) for explorer slots"""
    alpha_max_deg: float = 85.0
    """maximum continuation angle (deg) for explorer slots"""
    slot_eval_freq: int = 5000
    """slot rollout steps between deterministic bandit evaluations"""
    slot_eval_eps: int = 2
    """batched deterministic eval episodes per bandit checkpoint"""
    bandit_horizon: int = 40000
    """rising-bandit lookahead horizon H_look in slot rollout steps"""
    bandit_gamma_w: float = 0.90
    """exponential recency decay weight for local-linear trend regression"""
    bandit_p_retire: float = 0.02
    """Bayesian rejection threshold P(J_future > J_target) for slot retirement"""
    bandit_target_margin: float = 0.05
    """target margin fraction: J_target = J_pay + bandit_target_margin * S"""
    bandit_eps_floor: float = 0.20
    """uniform exploration floor across active explorer slots"""
    promote_ratio: float = 1.03
    """Tier 2 promotion threshold: confirmed J_m > promote_ratio * J_0"""

    # Standard TD7 hyperparameters
    env_id: str = "HalfCheetah-v4"
    """the id of the environment"""
    total_timesteps: int = 2000000
    """total timesteps of the experiment"""
    learning_starts: int = 25000
    """timesteps of uniform-random actions before training starts"""
    eval_freq: int = 10000
    """evaluate deterministic pay policy pi_0 every N env steps"""
    eval_eps: int = 5
    """number of evaluation episodes for pay_self and promotion confirmation"""
    sweep_freq: int = 100000
    """log full per-slot sweep to selves.jsonl every N env steps"""
    buffer_size: int = 1000000
    """replay memory buffer size"""
    lap_block_size: int = 1024
    """block size for O(sqrt(N)) hierarchical LAP buffer"""
    graph_block_steps: int = 10
    """steps unrolled per multi-step CUDA graph replay (multiple of policy_freq)"""
    batch_size: int = 256
    """minibatch size sampled from replay"""
    gamma: float = 0.99
    """discount factor gamma"""
    target_update_rate: int = 250
    """hard-update cadence for target networks and fixed encoders"""
    exploration_noise: float = 0.1
    """fixed action noise std (used only when sd_noise=False)"""
    sd_noise: bool = True
    """use SAC-style state-dependent Gaussian noise with per-slot log_alpha autotuning"""
    target_sigma: float = 0.1
    """target per-dim exploration std for alpha autotuning"""
    alpha_lr: float = 1e-3
    """learning rate of per-slot log_alpha"""
    target_policy_noise: float = 0.2
    """scale of target policy smoothing noise"""
    noise_clip: float = 0.5
    """clip parameter for target policy smoothing"""
    policy_freq: int = 2
    """delayed actor update frequency"""
    lap_alpha: float = 0.4
    """LAP prioritization exponent"""
    min_priority: float = 1.0
    """LAP minimum priority and Huber threshold"""
    zs_dim: int = 256
    """dimensionality of SALE embeddings"""
    hidden_dim: int = 256
    """hidden layer width of all networks"""
    encoder_lr: float = 3e-4
    """learning rate of SALE encoder"""
    critic_lr: float = 3e-4
    """learning rate of EnsembleCritic (and non-Fourier obs_encoder params)"""
    actor_lr: float = 3e-4
    """learning rate of EnsembleActor"""


# ---------------------------------------------------------------------------
# Helpers: unit normalization, MuJoCo diagnostic readers, controllable basis
# ---------------------------------------------------------------------------
def _normalize_np(v: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    arr = np.asarray(v, dtype=np.float64)
    n = float(np.linalg.norm(arr))
    if n <= eps:
        return np.zeros_like(arr)
    return arr / n


def _project_perp_np(v: np.ndarray, u_r: np.ndarray) -> np.ndarray:
    return v - float(np.dot(v, u_r)) * u_r


def _pitch_qpos_index(env: gym.Env) -> Optional[int]:
    u = env.unwrapped
    if not hasattr(u, "model"):
        return None
    jid = mujoco.mj_name2id(u.model, mujoco.mjtObj.mjOBJ_JOINT, "rooty")
    return int(u.model.jnt_qposadr[jid]) if jid >= 0 else None


def _joint_qvel_slice(env: gym.Env) -> slice:
    u = env.unwrapped
    if not hasattr(u, "model"):
        return slice(0, None)
    m = u.model
    names = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, i) or "" for i in range(m.njnt)]
    if m.nv > 3 and len(names) >= 3 and all(n.startswith("root") for n in names[:3]):
        return slice(3, None)
    return slice(0, None)


def compute_reward_direction(z_next: np.ndarray, rewards: np.ndarray, ridge: float = 1e-6) -> np.ndarray:
    """Exact O(d)-equivariant unit reward direction u_r = normalize(Cov(z, r_tilde))."""
    z = np.asarray(z_next, dtype=np.float64)
    r = np.asarray(rewards, dtype=np.float64).reshape(-1)
    zc = z - z.mean(axis=0, keepdims=True)
    rc = r - r.mean()
    r_std = float(np.sqrt(np.mean(rc * rc) + ridge))
    g = (zc.T @ (rc / r_std)) / max(len(r), 1)
    u = _normalize_np(g)
    if np.linalg.norm(u) < 0.5:
        u = np.zeros(z.shape[1], dtype=np.float64)
        u[0] = 1.0
    return u


def compute_controllable_persistence_basis(
    episodes_z: Sequence[tuple[np.ndarray, np.ndarray]],
    u_r: np.ndarray,
    *,
    horizon: int = 20,
    gamma_f: float = 0.90,
    ridge: float = 1e-2,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute exact O(d)-equivariant full-rank controllable-persistence eigenbasis in u_r^perp.

    Args:
        episodes_z: sequence of `(z_s, z_next)` float arrays of shape `(T_e, d)` per episode.
        u_r: unit reward direction `(d,)` in z-space.
        horizon: multi-step persistence window H.
        gamma_f: discount factor inside the H-step average.
        ridge: isotropic ridge parameter for state-residualized regression.

    Returns:
        evecs: `(d - 1, d)` float64 orthonormal eigenvectors in `u_r^perp`, sorted descending by eigenvalue.
        evals: `(d - 1,)` float64 non-negative eigenvalues.
        sigma_perp: `(d, d)` float64 symmetric matrix `P_perp @ Sigma_ctrl_H @ P_perp`.
    """
    u_r64 = _normalize_np(u_r)
    d = int(u_r64.shape[0])
    p_perp = np.eye(d, dtype=np.float64) - np.outer(u_r64, u_r64)

    xs_list: list[np.ndarray] = []
    gs_list: list[np.ndarray] = []
    weights_full = gamma_f ** np.arange(horizon, dtype=np.float64)

    for z_s, z_next in episodes_z:
        zs = np.asarray(z_s, dtype=np.float64)
        zn = np.asarray(z_next, dtype=np.float64)
        t_len = zs.shape[0]
        if t_len == 0:
            continue
        phi_perp = zn @ p_perp
        min_rem = min(5, max(1, t_len // 2))
        max_t = t_len - min_rem + 1
        if max_t <= 0:
            continue
        g_ep = np.empty((max_t, d), dtype=np.float64)
        for t in range(max_t):
            l_rem = min(horizon, t_len - t)
            w = weights_full[:l_rem]
            z_norm = (1.0 - (gamma_f**l_rem)) / (1.0 - gamma_f) if abs(1.0 - gamma_f) > 1e-12 else float(l_rem)
            g_ep[t] = (w @ phi_perp[t : t + l_rem]) / z_norm
        xs_list.append(zs[:max_t])
        gs_list.append(g_ep)

    if not xs_list:
        raise ValueError("compute_controllable_persistence_basis received no valid episodes")

    x_all = np.concatenate(xs_list, axis=0)
    g_all = np.concatenate(gs_list, axis=0)
    n = x_all.shape[0]

    xc = x_all - x_all.mean(axis=0, keepdims=True)
    gc = g_all - g_all.mean(axis=0, keepdims=True)
    # Exact O(d)-equivariant isotropic ridge regression of G_perp(t) on z(s_t).
    xtx = xc.T @ xc + (ridge * max(n, 1)) * np.eye(d, dtype=np.float64)
    a_ridge = np.linalg.solve(xtx, xc.T @ gc)
    resid = gc - xc @ a_ridge
    sigma_ctrl = (resid.T @ resid) / max(n - 1, 1)

    sigma_perp = p_perp @ (0.5 * (sigma_ctrl + sigma_ctrl.T)) @ p_perp
    sigma_perp = 0.5 * (sigma_perp + sigma_perp.T)

    raw_evals, raw_evecs = np.linalg.eigh(sigma_perp)
    # Remove the single null eigenvector aligned with u_r.
    null_idx = int(np.argmax(np.abs(raw_evecs.T @ u_r64)))
    keep = [i for i in range(d) if i != null_idx]
    evals = np.maximum(raw_evals[keep], 0.0)
    evecs = raw_evecs[:, keep].T  # (d - 1, d)
    # Re-project & re-orthonormalize strictly against u_r in float64.
    order = np.argsort(-evals)
    evals = evals[order]
    evecs = evecs[order]
    for i in range(evecs.shape[0]):
        v = _project_perp_np(evecs[i], u_r64)
        evecs[i] = _normalize_np(v)
    return evecs, evals, sigma_perp


# ---------------------------------------------------------------------------
# Signed-Cone Tabu Pool (dual-space covariant wants, contravariant archive)
# ---------------------------------------------------------------------------
class SignedConeTabuPool:
    """Manages the full-rank signed spectral pool + Signed-Cone Behavioral Tabu Archive B."""

    def __init__(self, dim: int, seed: int = 1):
        self.dim = int(dim)
        self.rng = np.random.default_rng(int(seed))
        self.u_r = np.zeros(self.dim, dtype=np.float64)
        self.u_r[0] = 1.0
        self.pool_dirs: list[np.ndarray] = []
        self.pool_scores: list[float] = []
        self.archive_b: list[np.ndarray] = []

    def p_perp(self) -> np.ndarray:
        return np.eye(self.dim, dtype=np.float64) - np.outer(self.u_r, self.u_r)

    def init_from_basis(self, u_r: np.ndarray, evecs: np.ndarray, evals: np.ndarray) -> None:
        self.u_r = _normalize_np(u_r)
        total = float(np.sum(np.maximum(evals, 0.0)))
        self.pool_dirs.clear()
        self.pool_scores.clear()
        for vec, lam in zip(evecs, evals):
            v = _normalize_np(_project_perp_np(vec, self.u_r))
            score = float(max(lam, 0.0) / total) if total > 1e-12 else 1.0 / max(len(evals), 1)
            for sign in (1.0, -1.0):
                self.pool_dirs.append(sign * v)
                self.pool_scores.append(score)

    def apply_popart_transform(self, t_mat: np.ndarray, t_inv_t: np.ndarray) -> None:
        """Dual-space update: archive b_j contravariant (T), u_r & pool w covariant (T^{-T})."""
        t64 = np.asarray(t_mat, dtype=np.float64)
        tit64 = np.asarray(t_inv_t, dtype=np.float64)
        # Contravariant archive vectors b_j <- normalize(T @ b_j)
        self.archive_b = [_normalize_np(t64 @ b) for b in self.archive_b]
        # Covariant reward functional u_r <- normalize(T^{-T} @ u_r)
        self.u_r = _normalize_np(tit64 @ self.u_r)
        pp = self.p_perp()
        # Covariant pool wants w <- normalize(P_perp_new @ (T^{-T} @ w))
        new_pool: list[np.ndarray] = []
        for w in self.pool_dirs:
            wn = _normalize_np(pp @ (tit64 @ w))
            if np.linalg.norm(wn) > 0.5:
                new_pool.append(wn)
            else:
                new_pool.append(self._sample_random_perp())
        self.pool_dirs = new_pool

    def update_reward_direction(self, u_r_new: np.ndarray) -> None:
        self.u_r = _normalize_np(u_r_new)
        pp = self.p_perp()
        new_pool: list[np.ndarray] = []
        for w in self.pool_dirs:
            wn = _normalize_np(pp @ w)
            new_pool.append(wn if np.linalg.norm(wn) > 0.5 else self._sample_random_perp())
        self.pool_dirs = new_pool

    def add_archive(self, disp_vec: Optional[np.ndarray], min_norm: float = 1e-3) -> bool:
        if disp_vec is None:
            return False
        v = np.asarray(disp_vec, dtype=np.float64)
        if float(np.linalg.norm(v)) < min_norm:
            return False
        self.archive_b.append(_normalize_np(v))
        return True

    def _sample_random_perp(self) -> np.ndarray:
        pp = self.p_perp()
        for _ in range(32):
            v = pp @ self.rng.standard_normal(self.dim)
            if float(np.linalg.norm(v)) > 1e-6:
                return _normalize_np(v)
        raise RuntimeError("Failed to sample vector orthogonal to u_r")

    def _cone_factor(self, w: np.ndarray, refs: Sequence[np.ndarray]) -> float:
        if not refs:
            return 1.0
        max_pos_cos = max(0.0, max(float(np.dot(w, b)) for b in refs))
        return max(0.0, 1.0 - max_pos_cos * max_pos_cos)

    def select_next(self, active_wants: Sequence[np.ndarray]) -> np.ndarray:
        """Select highest-priority unexplored signed direction, repelled only from positive cones."""
        refs = list(self.archive_b) + [
            _normalize_np(w) for w in active_wants if float(np.linalg.norm(w)) > 1e-6
        ]
        if self.pool_dirs:
            floor_s = 1.0 / max(self.dim - 1, 1)
            best_idx = 0
            best_prio = -1.0
            for idx, (w, s_w) in enumerate(zip(self.pool_dirs, self.pool_scores)):
                prio = (s_w + floor_s) * self._cone_factor(w, refs)
                if prio > best_prio + 1e-12:
                    best_prio = prio
                    best_idx = idx
            w_chosen = self.pool_dirs.pop(best_idx)
            self.pool_scores.pop(best_idx)
            return _normalize_np(_project_perp_np(w_chosen, self.u_r))

        # Pool exhausted: spherical farthest-point sampling on S^{d-2} in u_r^perp.
        best_w = self._sample_random_perp()
        best_score = self._cone_factor(best_w, refs)
        for _ in range(255):
            cand = self._sample_random_perp()
            sc = self._cone_factor(cand, refs)
            if sc > best_score:
                best_score = sc
                best_w = cand
        return best_w


# ---------------------------------------------------------------------------
# Conjugate NIG Student-t Bayesian Rising Bandit
# ---------------------------------------------------------------------------
class BayesianRisingBandit:
    """Exact 2x2 Normal-Inverse-Gamma Student-t Rising Bandit for M active explorer slots."""

    def __init__(
        self,
        num_explorers: int,
        *,
        horizon: int = 40000,
        gamma_w: float = 0.90,
        p_retire: float = 0.02,
        target_margin: float = 0.05,
        eps_floor: float = 0.20,
        nu0: float = 2.0,
        sig_prior_frac: float = 0.025,
        sig_init_frac: float = 0.08,
        sig_min_frac: float = 0.005,
        min_retire_evals: int = 4,
    ):
        self.num_explorers = int(num_explorers)
        self.horizon = float(horizon)
        self.gamma_w = float(gamma_w)
        self.p_retire = float(p_retire)
        self.target_margin = float(target_margin)
        self.eps_floor = float(eps_floor)
        self.nu0 = float(nu0)
        self.sig_prior_frac = float(sig_prior_frac)
        self.sig_init_frac = float(sig_init_frac)
        self.sig_min_frac = float(sig_min_frac)
        self.min_retire_evals = int(min_retire_evals)

        # Indexed by explorer slot m in 1..M (0 unused).
        self.eval_steps: dict[int, list[int]] = {m: [] for m in range(1, self.num_explorers + 1)}
        self.eval_pays: dict[int, list[float]] = {m: [] for m in range(1, self.num_explorers + 1)}
        self.rollout_steps: dict[int, int] = {m: 0 for m in range(1, self.num_explorers + 1)}
        self.next_eval_at: dict[int, int] = {m: 0 for m in range(1, self.num_explorers + 1)}

    def reset_slot(self, m: int, first_eval_at: int) -> None:
        self.eval_steps[m] = []
        self.eval_pays[m] = []
        self.rollout_steps[m] = 0
        self.next_eval_at[m] = int(first_eval_at)

    def record_eval(self, m: int, slot_steps: int, pay_return: float) -> None:
        self.eval_steps[m].append(int(slot_steps))
        self.eval_pays[m].append(float(pay_return))

    def posterior(self, m: int, j_pay: float, scale_s: float) -> tuple[float, float, float, float]:
        """Return `(mean_proj, std_proj, df_post, p_beat)` for explorer slot `m`."""
        s = max(float(scale_s), 1.0)
        j_target = float(j_pay) + self.target_margin * s
        ys = self.eval_pays[m]
        ns = self.eval_steps[m]
        k = len(ys)

        if k == 0:
            mean_proj = 0.0
            std_proj = math.sqrt(2.0) * s
            df_post = self.nu0
            p_beat = float(student_t.sf((j_target - mean_proj) / std_proj, df=df_post))
            return mean_proj, std_proj, df_post, p_beat

        y = np.asarray(ys, dtype=np.float64)
        n_arr = np.asarray(ns, dtype=np.float64)
        ts = (n_arr - n_arr[-1]) / self.horizon
        ws = self.gamma_w ** np.arange(k - 1, -1, -1, dtype=np.float64)
        x_mat = np.stack([np.ones(k, dtype=np.float64), ts], axis=1)
        xtw = x_mat.T * ws[None, :]
        xtwx = xtw @ x_mat

        lam0 = np.diag([1.0 / (s * s), 1.0 / (s * s)])
        eff_n = float(ws.sum())
        if k >= 3:
            beta_ols = np.linalg.solve(xtwx + 1e-9 * np.eye(2, dtype=np.float64), xtw @ y)
            resid = y - x_mat @ beta_ols
            df_emp = max(eff_n - 2.0, 0.0)
            df_post = self.nu0 + df_emp
            sig_prior = self.sig_prior_frac * s
            sig_min = self.sig_min_frac * s
            sig2 = (self.nu0 * sig_prior * sig_prior + float(np.sum(ws * resid * resid))) / df_post
            sig2 = max(sig2, sig_min * sig_min)
        else:
            df_post = self.nu0
            sig2 = (self.sig_init_frac * s) ** 2

        lam = lam0 + xtwx / sig2
        cov = np.linalg.inv(lam)
        mu = cov @ ((xtw @ y) / sig2)  # neutral zero prior mean mu_0 = [0, 0]

        x_star = np.array([1.0, 1.0], dtype=np.float64)
        mean_proj = float(mu[0] + max(0.0, mu[1]))
        std_proj = math.sqrt(max(float(x_star @ cov @ x_star), 1e-12))
        p_beat = float(student_t.sf((j_target - mean_proj) / std_proj, df=df_post))
        return mean_proj, std_proj, df_post, p_beat

    def sample_explorer(self, rng: np.random.Generator, j_pay: float, scale_s: float) -> int:
        """Thompson Sampling over exact Student-t posterior predictive, with uniform safety floor."""
        if rng.random() < self.eps_floor:
            return int(rng.integers(1, self.num_explorers + 1))
        best_m = 1
        best_draw = -float("inf")
        for m in range(1, self.num_explorers + 1):
            mean_proj, std_proj, df_post, _ = self.posterior(m, j_pay, scale_s)
            t_draw = float(np.clip(rng.standard_t(df_post), -6.0, 6.0))
            draw = mean_proj + std_proj * t_draw
            if draw > best_draw:
                best_draw = draw
                best_m = m
        return best_m

    def should_retire(
        self,
        m: int,
        j_pay: float,
        scale_s: float,
        *,
        margin_m: float,
        alpha_m_rad: float,
        delta: float,
    ) -> tuple[bool, str, float]:
        """Return `(retire, reason, p_beat)`."""
        _, _, _, p_beat = self.posterior(m, j_pay, scale_s)
        k = len(self.eval_pays[m])
        if k >= self.min_retire_evals:
            if p_beat < self.p_retire:
                return True, "bayesian_reject", p_beat
            if margin_m < 0.5 * delta or (alpha_m_rad >= math.radians(80.0) and margin_m < 0.75 * delta):
                return True, "clone_reject", p_beat
        return False, "", p_beat


# ---------------------------------------------------------------------------
# Helper: in-place parameter & Adam slice utilities for modular K-slot reset/promotion
# ---------------------------------------------------------------------------
@torch.no_grad()
def _reinit_ensemble_slice_(layer: EnsembleLinear, indices: Sequence[int], *, isotropic_init: bool = False) -> None:
    bound = layer.in_features**-0.5
    for idx in indices:
        if isotropic_init:
            layer.weight.data[idx].normal_(0.0, bound)
            layer.bias.data[idx].zero_()
        else:
            layer.weight.data[idx].uniform_(-bound, bound)
            layer.bias.data[idx].uniform_(-bound, bound)


@torch.no_grad()
def _copy_ensemble_slice_(mod: nn.Module, src_indices: Sequence[int], dst_indices: Sequence[int]) -> None:
    for layer in mod.modules():
        if isinstance(layer, EnsembleLinear):
            for s_i, d_i in zip(src_indices, dst_indices):
                layer.weight.data[d_i].copy_(layer.weight.data[s_i])
                layer.bias.data[d_i].copy_(layer.bias.data[s_i])


@torch.no_grad()
def _zero_adam_slices_(optimizer: torch.optim.Optimizer, params: Sequence[nn.Parameter], indices: Sequence[int]) -> None:
    for p in params:
        st = optimizer.state.get(p)
        if not st:
            continue
        for key in ("exp_avg", "exp_avg_sq"):
            buf = st.get(key)
            if isinstance(buf, torch.Tensor) and buf.ndim >= 1:
                for idx in indices:
                    buf[idx].zero_()


# ---------------------------------------------------------------------------
# Main Agent: AdaptiveSelvesAgent
# ---------------------------------------------------------------------------
class AdaptiveSelvesAgent:
    """Modular K = 1 + M decoupled TD7-Selves agent with PopArt, Rising Bandit & Signed-Cone Tabu."""

    def __init__(
        self,
        obs_dim: int,
        action_dim: int,
        max_episode_steps: int,
        args: Args,
        device: torch.device,
        writer: Optional[SummaryWriter] = None,
        obs_rotation: Optional[np.ndarray] = None,
    ):
        if args.obs_mode not in OBS_MODES:
            raise ValueError(f"Unknown obs_mode {args.obs_mode!r}; expected {OBS_MODES}")
        if args.obs_mode == "sincos_pitch" and (obs_rotation is not None or args.obs_rotation_seed >= 0):
            raise ValueError("obs_rotation_seed is incompatible with legacy obs_mode='sincos_pitch'")
        if args.feat_delta_max > 0.10 + 1e-9:
            raise ValueError(f"feat_delta_max must be <= 0.10 for SPD PopArt stability, got {args.feat_delta_max}")
        if args.num_explorers < 1:
            raise ValueError(f"num_explorers must be >= 1, got {args.num_explorers}")

        self.args = args
        self.device = device
        self.writer = writer
        self.obs_dim = int(obs_dim)
        self.action_dim = int(action_dim)
        self.num_explorers = int(args.num_explorers)
        self.num_selves = 1 + self.num_explorers  # K = 1 + M (slot 0 = pay)
        self.psi_dim = 2 + self.obs_dim  # [r, 1.0, z(s')]
        self.h_max = 1.0 / (1.0 - float(args.gamma))
        self.obs_rotation = None if obs_rotation is None else np.ascontiguousarray(obs_rotation, dtype=np.float64)

        def _make_obs_enc() -> ObsEncoder:
            return ObsEncoder(
                obs_dim,
                mode=args.obs_mode,
                lin_dim=args.lin_dim,
                n_fourier=args.n_fourier,
                learnable_fourier=args.learnable_fourier,
                init_seed=args.seed + 777,
            ).to(device)

        # Live obs_encoder + exact 3-snapshot shift register (identical to v4_repr_check):
        #   obs_snap1 <- obs_encoder (critic_target & online encoder)
        #   obs_snap2 <- obs_snap1   (fixed_encoder, online actor, HostEnsemblePolicy, checkpoints)
        #   obs_snap3 <- obs_snap2   (fixed_encoder_target & actor_target)
        self.obs_encoder = _make_obs_enc()
        self.obs_snap1 = _make_obs_enc()
        self.obs_snap2 = _make_obs_enc()
        self.obs_snap3 = _make_obs_enc()
        self.state_dim = self.obs_encoder.out_dim

        self.drift_detector: Optional[OnlineDriftDetector] = (
            OnlineDriftDetector(obs_dim) if self.obs_encoder.uses_drift else None
        )
        self.obs_whitener: Optional[OnlineSPDWhitener] = (
            OnlineSPDWhitener(
                obs_dim,
                device=device,
                delta_max=args.zca_delta_max,
                tau_log=args.zca_tau_log,
                reg=1e-4,
                center=True,
            )
            if self.obs_encoder.uses_zca
            else None
        )

        # Feature-space SPD whitener (frozen mu_0 after warmup -> d_shift == 0, exact z_new = T @ z_old!).
        self.feat_whitener = OnlineSPDWhitener(
            obs_dim,
            device=device,
            delta_max=args.feat_delta_max,
            tau_log=args.feat_tau_log,
            reg=1e-4,
            center=True,
            mu_tau=0.0,
        )
        self.host_feat_whitener = HostWhitener(self.feat_whitener)

        iso = bool(args.isotropic_init)
        k = self.num_selves
        self.encoder = Encoder(self.state_dim, action_dim, args.zs_dim, args.hidden_dim, isotropic_init=iso).to(device)
        self.fixed_encoder = Encoder(self.state_dim, action_dim, args.zs_dim, args.hidden_dim, isotropic_init=iso).to(
            device
        )
        self.fixed_encoder_target = Encoder(
            self.state_dim, action_dim, args.zs_dim, args.hidden_dim, isotropic_init=iso
        ).to(device)

        self.actor = EnsembleActor(
            k, self.state_dim, action_dim, want_dim=0, zs_dim=args.zs_dim, hdim=args.hidden_dim,
            state_dependent=args.sd_noise, isotropic_init=iso,
        ).to(device)
        self.actor_target = EnsembleActor(
            k, self.state_dim, action_dim, want_dim=0, zs_dim=args.zs_dim, hdim=args.hidden_dim,
            state_dependent=args.sd_noise, isotropic_init=iso,
        ).to(device)
        self.critic = EnsembleCritic(
            k, self.state_dim, action_dim, out_dim=self.psi_dim, want_dim=0,
            zs_dim=args.zs_dim, hdim=args.hidden_dim, num_critics=2, isotropic_init=iso,
        ).to(device)
        self.critic_target = EnsembleCritic(
            k, self.state_dim, action_dim, out_dim=self.psi_dim, want_dim=0,
            zs_dim=args.zs_dim, hdim=args.hidden_dim, num_critics=2, isotropic_init=iso,
        ).to(device)

        for target, source in (
            (self.actor_target, self.actor),
            (self.critic_target, self.critic),
            (self.fixed_encoder, self.encoder),
            (self.fixed_encoder_target, self.encoder),
            (self.obs_snap1, self.obs_encoder),
            (self.obs_snap2, self.obs_encoder),
            (self.obs_snap3, self.obs_encoder),
        ):
            target.load_state_dict(source.state_dict())
            target.requires_grad_(False)
        self.fixed_encoder.refresh_fast_cache_()
        self.fixed_encoder_target.refresh_fast_cache_()

        # 3 fused Adam optimizers; fourier_proj gets its own low-LR group + obs grad clip.
        self.enc_optimizer = torch.optim.Adam(self.encoder.parameters(), lr=args.encoder_lr, fused=True)
        crit_groups = [{"params": list(self.critic.parameters()), "lr": args.critic_lr}]
        obs_non_f = self.obs_encoder.non_fourier_parameters()
        obs_f = self.obs_encoder.fourier_parameters()
        if obs_non_f:
            crit_groups.append({"params": obs_non_f, "lr": args.critic_lr})
        if obs_f:
            crit_groups.append({"params": obs_f, "lr": args.fourier_lr})
        self._obs_grad_params = obs_non_f + obs_f
        self.crit_optimizer = torch.optim.Adam(crit_groups, fused=True)

        aa_groups = [{"params": list(self.actor.parameters()), "lr": args.actor_lr}]
        self._actor_grad_params = list(self.actor.parameters())
        if args.sd_noise:
            self.target_entropy = action_dim * float(np.log(args.target_sigma))
            self.log_alpha = torch.zeros(k, device=device, requires_grad=True)
            aa_groups.append({"params": [self.log_alpha], "lr": args.alpha_lr})
            self._actor_grad_params.append(self.log_alpha)
        else:
            self.log_alpha = None
        self.aa_optimizer = torch.optim.Adam(aa_groups, fused=True)

        # Hard-update copy list in exact TD7 + 3-snapshot shift-register order (oldest first!).
        self._hard_updates = [
            (list(self.actor_target.parameters()), list(self.actor.parameters())),
            (list(self.critic_target.parameters()), list(self.critic.parameters())),
            (list(self.fixed_encoder_target.parameters()), list(self.fixed_encoder.parameters())),
            (list(self.fixed_encoder.parameters()), list(self.encoder.parameters())),
        ]
        target_modules: list[nn.Module] = [
            self.actor_target,
            self.critic_target,
            self.fixed_encoder,
            self.fixed_encoder_target,
        ]
        if self.obs_encoder.has_state:
            self._hard_updates.extend(
                [
                    (self.obs_snap3.state_tensors_for_sync(), self.obs_snap2.state_tensors_for_sync()),
                    (self.obs_snap2.state_tensors_for_sync(), self.obs_snap1.state_tensors_for_sync()),
                    (self.obs_snap1.state_tensors_for_sync(), self.obs_encoder.state_tensors_for_sync()),
                ]
            )
            target_modules.extend([self.obs_snap1, self.obs_snap2, self.obs_snap3])

        row_dim = 2 * self.obs_dim + self.action_dim + 2
        self.buffer = HierarchicalLAPBuffer(
            args.buffer_size,
            row_dim,
            max_episode_steps,
            device=device,
            block_size=args.lap_block_size,
            min_priority=args.min_priority,
            lap_alpha=args.lap_alpha,
        )

        # Persistent GPU buffers (mutated strictly in-place so CUDA graphs remain valid!).
        self.slot_wants = torch.zeros(k, obs_dim, dtype=torch.float32, device=device)
        init_alpha_rad = math.radians(60.0)
        self.slot_alpha = torch.full((k,), init_alpha_rad, dtype=torch.float32, device=device)
        self.slot_alpha[0] = 0.0
        self.z_bar_pay = torch.zeros(obs_dim, dtype=torch.float32, device=device)
        # Live replay reward scale (NEVER frozen at 25k random std!): divides Q_pay ONLY in explorer actor loss.
        self.live_r_scale = torch.ones((), dtype=torch.float32, device=device)

        self.pay_bounds = PerComponentTargetBounds((k,), device=device)
        self.radial_bounds = RadialTargetBounds(
            num_selves=k, device=device, init_bound=10.0 * math.sqrt(obs_dim)
        )

        self.metric_names = [
            "encoder_loss",
            "critic_loss",
            "pay_loss",
            "aux_loss",
            "q_pay_0",
            "actor_loss_0",
            "sigma_mean_0",
            "sigma_min_0",
            "sigma_max_0",
        ]
        self.metrics = torch.zeros(len(self.metric_names), dtype=torch.float32, device=device)

        # Host-side allocation, Lagrangian duals, empirical displacements, and tabu archive.
        self.tabu_pool = SignedConeTabuPool(obs_dim, seed=args.seed + 1337)
        self.bandit = BayesianRisingBandit(
            self.num_explorers,
            horizon=args.bandit_horizon,
            gamma_w=args.bandit_gamma_w,
            p_retire=args.bandit_p_retire,
            target_margin=args.bandit_target_margin,
            eps_floor=args.bandit_eps_floor,
        )
        self.slot_wants_np = np.zeros((k, obs_dim), dtype=np.float64)
        self.z_bar_pay_np = np.zeros(obs_dim, dtype=np.float64)
        self.log_lambda_min = math.log(math.tan(math.radians(args.alpha_min_deg)))
        self.log_lambda_max = math.log(math.tan(math.radians(args.alpha_max_deg)))
        init_log_lam = math.log(math.tan(init_alpha_rad))
        self.log_lambda = {m: init_log_lam for m in range(1, k)}
        self.margin_ema: dict[int, float] = {m: 0.0 for m in range(1, k)}
        self.margin_has_obs: dict[int, bool] = {m: False for m in range(1, k)}
        self.disp_ema: dict[int, Optional[np.ndarray]] = {m: None for m in range(1, k)}

        self.j_random: float = 0.0
        self.j_pay: float = 0.0
        self.live_r_scale_float: float = 1.0
        self.initialized_basis: bool = False
        self.retired_count: int = 0
        self.promoted_count: int = 0
        self.last_popart_scales: dict[int, float] = {}
        self.last_popart_cond: float = 0.0
        self._warmup_episodes: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []

        # Compile losses & build 3-stream multi-step CUDA graph runner (RTX 5090 CUDA).
        maybe_compile = (
            (lambda fn: torch.compile(fn, fullgraph=True, dynamic=False, options={"triton.cudagraphs": False}))
            if args.compile
            else (lambda fn: fn)
        )
        self._enc_loss = maybe_compile(self._enc_loss_fn)
        self._fixed_zsa_fn = maybe_compile(self._fixed_zsa_raw_fn)
        self._crit_target = maybe_compile(self._crit_target_fn)
        self._crit_online = maybe_compile(self._crit_online_fn)
        self._aa_loss = maybe_compile(self._aa_loss_fn)

        self._s_enc = torch.cuda.Stream(device=device)
        self._s_fxs = torch.cuda.Stream(device=device)
        self._ev_fork = torch.cuda.Event()
        self._ev_fxs_done = torch.cuda.Event()
        self._ev_crit_done = torch.cuda.Event()
        self._ev_post_done = torch.cuda.Event()
        self._ev_enc_done = torch.cuda.Event()

        state_tensors = [
            *self.buffer.state_tensors(),
            *self.pay_bounds.state_tensors(),
            *self.radial_bounds.state_tensors(),
            self.metrics,
        ]
        self.runner = MultiStepGraphRunner(
            self._make_step(update_actor=False),
            self._make_step(update_actor=True),
            self._hard_update_device,
            optimizers=[self.enc_optimizer, self.crit_optimizer, self.aa_optimizer],
            state_tensors=state_tensors,
            target_modules=target_modules,
            policy_freq=args.policy_freq,
            target_update_rate=args.target_update_rate,
            block_steps=args.graph_block_steps,
        )

        # HostEnsemblePolicy mirrors obs_snap2 + fixed_encoder + EnsembleActor!
        self.policy = HostEnsemblePolicy(self.fixed_encoder, self.actor, obs_encoder=self.obs_snap2)
        self.policy.refresh()

    @property
    def training_steps(self) -> int:
        return self.runner.training_steps

    @property
    def return_scale(self) -> float:
        return max(self.j_pay - self.j_random, 100.0 * self.live_r_scale_float, 1.0)

    @property
    def effective_j_pay(self) -> float:
        return max(self.j_pay, self.j_random + 50.0 * self.live_r_scale_float)

    @torch.no_grad()
    def update_live_r_scale(self) -> float:
        """Update live reward scale = max(std_replay(r), 0.3 * rms_replay(r), 1e-3) in-place on GPU."""
        if self.buffer.size < 2:
            return self.live_r_scale_float
        n_samp = min(self.buffer.size, self.args.feat_update_batch)
        if n_samp == self.buffer.size:
            r_samp = self.buffer.storage[: self.buffer.size, -2]
        else:
            idx = torch.randint(0, self.buffer.size, (n_samp,), device=self.device)
            r_samp = self.buffer.storage.index_select(0, idx)[:, -2]
        r_std = float(r_samp.std(unbiased=True).item())
        r_rms = float(torch.sqrt((r_samp * r_samp).mean()).item())
        self.live_r_scale_float = max(r_std, 0.3 * r_rms, 1e-3)
        self.live_r_scale.fill_(self.live_r_scale_float)
        return self.live_r_scale_float

    # ---- replay staging & warmup basis initialization -----------------------------------------
    def stage(self, obs: np.ndarray, action: np.ndarray, next_obs: np.ndarray, reward: float, done: float) -> None:
        self.buffer.stage(obs, action, next_obs, reward, done)

    def flush(self, *, record_warmup_episode: bool = False) -> torch.Tensor:
        n = self.buffer.staged
        if record_warmup_episode and n > 0 and not self.initialized_basis:
            s, a = self.obs_dim, self.action_dim
            ep_np = self.buffer.staging_np[:n]
            self._warmup_episodes.append(
                (
                    ep_np[:, :s].copy(),
                    ep_np[:, s + a : 2 * s + a].copy(),
                    ep_np[:, -2].copy(),
                )
            )
        uploaded = self.buffer.flush()
        if uploaded.shape[0] == 0:
            return uploaded

        s = self.obs_dim
        if self.drift_detector is not None:
            self.drift_detector.update_episode(uploaded[:, :s])
            self.obs_encoder.sync_drift_from_(self.drift_detector)

        # Maintain obs_encoder ZCA whitener if obs_mode uses ZCA.
        if self.obs_whitener is not None and self.obs_whitener.initialized:
            obs_ep = uploaded[:, :s]
            if self.drift_detector is not None:
                obs_ep = self.drift_detector.strip_drift(obs_ep)
            self.obs_whitener.update_from_samples(obs_ep, update_mu=False)
            self.obs_encoder.sync_zca_from_(self.obs_whitener)

        # Maintain feature-space SPD whitener + exact dual-space PopArt + live reward scale after basis init.
        if self.initialized_basis:
            self.update_live_r_scale()
            self.update_feature_whitener()

        return uploaded

    @torch.no_grad()
    def initialize_after_warmup(self) -> None:
        """Init live_r_scale, whiteners, controllable-persistence basis, and fill M explorer slots."""
        if self.initialized_basis:
            return
        if self.buffer.size < 2:
            raise RuntimeError("Need replay transitions before initialize_after_warmup")

        s, a = self.obs_dim, self.action_dim
        rows = self.buffer.storage[: self.buffer.size]
        s_all = rows[:, :s]
        s2_all = rows[:, s + a : 2 * s + a]
        r_all = rows[:, -2]

        # Initialize live replay reward scale (updated every flush; never frozen at 25k random std!).
        self.update_live_r_scale()

        if self._warmup_episodes:
            self.j_random = float(np.mean([ep_r.sum() for _, _, ep_r in self._warmup_episodes]))
        else:
            self.j_random = float(r_all.mean().item()) * self.h_max
        self.j_pay = self.j_random

        # Initialize obs_whitener (for zca / zca_fourier / drift_fourier obs modes) and sync all 4 snapshots.
        if self.obs_whitener is not None and not self.obs_whitener.initialized:
            obs_init = self.drift_detector.strip_drift(s_all) if self.drift_detector is not None else s_all
            self.obs_whitener.init_from_samples(obs_init)
            for mod in (self.obs_encoder, self.obs_snap1, self.obs_snap2, self.obs_snap3):
                mod.sync_zca_from_(self.obs_whitener)
                if self.drift_detector is not None:
                    mod.sync_drift_from_(self.drift_detector)

        # Initialize feature-space SPD whitener (frozen mu_0 from warmup).
        self.feat_whitener.init_from_samples(s2_all)
        self.host_feat_whitener.refresh()

        # Reward direction u_r in z-space.
        z2_all = self.feat_whitener.transform(s2_all).cpu().numpy().astype(np.float64)
        u_r = compute_reward_direction(z2_all, r_all.cpu().numpy())
        self.z_bar_pay_np = z2_all.mean(axis=0)
        self.z_bar_pay.copy_(torch.tensor(self.z_bar_pay_np, dtype=torch.float32, device=self.device))

        # Controllable-persistence basis Sigma_ctrl_H from warmup episodes.
        if self._warmup_episodes:
            episodes_z = [
                (self.host_feat_whitener(ep_s), self.host_feat_whitener(ep_s2))
                for ep_s, ep_s2, _ in self._warmup_episodes
            ]
        else:
            z1_all = self.feat_whitener.transform(s_all).cpu().numpy().astype(np.float64)
            episodes_z = [(z1_all, z2_all)]

        evecs, evals, _ = compute_controllable_persistence_basis(
            episodes_z,
            u_r,
            horizon=self.args.persist_horizon,
            gamma_f=self.args.persist_gamma,
            ridge=self.args.persist_ridge,
        )
        self.tabu_pool.init_from_basis(u_r, evecs, evals)

        # Populate M active explorer slots with mutually orthogonal top signed directions.
        active_assigned: list[np.ndarray] = []
        for m in range(1, self.num_selves):
            w_m = self.tabu_pool.select_next(active_assigned)
            active_assigned.append(w_m)
            self._set_slot_want_(m, w_m)
            self.bandit.reset_slot(m, first_eval_at=self.args.slot_eval_freq)

        self._warmup_episodes.clear()
        self.initialized_basis = True
        self.policy.refresh()

    # ---- exact dual-space Matrix PopArt & whitener update (Fix #1) ----------------------------
    @torch.no_grad()
    def update_feature_whitener(self, sigma_obs: Optional[torch.Tensor] = None) -> tuple[torch.Tensor, torch.Tensor]:
        """SPD trust-region update of feat_whitener + exact dual-space PopArt (all FP64 on CPU).

        Keeps all small d x d float64 linear algebra strictly on CPU so CUDA never loads
        cuBLAS-FP64 / cuSOLVER contexts (+363 MB RSS savings). Returns `(T_f64, T_inv_T_f64)` on CPU.
        """
        s, a = self.obs_dim, self.action_dim
        if sigma_obs is None:
            n_samp = min(self.buffer.size, self.args.feat_update_batch)
            if n_samp < 2:
                eye = torch.eye(s, dtype=torch.float64)
                return eye, eye
            idx = torch.randint(0, self.buffer.size, (n_samp,), device=self.device)
            # Move float32 slice to CPU BEFORE casting to float64 (zero CUDA FP64 compute!).
            s2_cpu = self.buffer.storage.index_select(0, idx)[:, s + a : 2 * s + a].cpu().to(torch.float64)
            mu_cpu = self.feat_whitener._mu64_m.detach().cpu()
            xc = s2_cpu - mu_cpu
            sigma_obs_cpu = (xc.T @ xc) / (n_samp - 1)
        else:
            sigma_obs_cpu = sigma_obs.detach().cpu().to(torch.float64)

        w_inv_old64 = self.feat_whitener._w_inv64_m.detach().cpu().clone()
        self.feat_whitener.update(sigma_obs_cpu, mu_obs=None)
        t64 = self.feat_whitener._w64_m.detach().cpu() @ w_inv_old64
        t_inv_t64 = torch.linalg.inv(t64).T
        t_f32_exact = t64.to(dtype=torch.float32).to(device=self.device)

        # 1. Exact Matrix PopArt on BOTH online critic and critic_target (unclipped z, d_shift == 0!).
        vec_slice = slice(2, 2 + s)
        apply_matrix_popart_(self.critic.q3, t_f32_exact, d_shift=None, vec_slice=vec_slice, h_idx=1)
        apply_matrix_popart_(self.critic_target.q3, t_f32_exact, d_shift=None, vec_slice=vec_slice, h_idx=1)

        # Transform Adam first-moment buffer for critic.q3[..., 2:] in-place to match PopArt weights.
        for param in (self.critic.q3.weight, self.critic.q3.bias):
            st = self.crit_optimizer.state.get(param)
            if st and isinstance(st.get("exp_avg"), torch.Tensor):
                exp_avg = st["exp_avg"]
                if exp_avg.ndim == 3:
                    exp_avg[:, :, vec_slice].copy_(torch.matmul(exp_avg[:, :, vec_slice], t_f32_exact.T))

        # 2. Contravariant updates: z_bar_pay <- T @ z_bar_pay; disp_ema[m] <- T @ disp_ema[m]; b_j <- norm(T @ b_j)
        t_np = t64.numpy()
        tit_np = t_inv_t64.numpy()

        self.z_bar_pay_np = t_np @ self.z_bar_pay_np
        self.z_bar_pay.copy_(torch.tensor(self.z_bar_pay_np, dtype=torch.float32, device=self.device))
        for m in range(1, self.num_selves):
            if self.disp_ema[m] is not None:
                self.disp_ema[m] = t_np @ self.disp_ema[m]

        # 3. Dual-space transform of Tabu archive (contravariant) + u_r & pool (covariant).
        self.tabu_pool.apply_popart_transform(t_np, tit_np)
        pp_new = self.tabu_pool.p_perp()

        # 4. Covariant updates of active explorer wants: w_m <- normalize(P_perp_new @ (T^{-T} @ w_m))
        self.last_popart_scales.clear()
        for m in range(1, self.num_selves):
            w_old = self.slot_wants_np[m]
            if float(np.linalg.norm(w_old)) < 1e-8:
                continue
            w_cov = tit_np @ w_old
            w_proj = pp_new @ w_cov
            scale = float(np.linalg.norm(w_proj))
            self.last_popart_scales[m] = scale
            w_new = w_proj / max(scale, 1e-12)
            self._set_slot_want_(m, w_new)

        # 5. Exact O(d)-invariant scaling of RadialTargetBounds by ||T||_2 = sigma_max(T) (CPU float64).
        s_max = float(torch.linalg.matrix_norm(t64, ord=2).item())
        self.radial_bounds.running_max_norm.mul_(s_max)
        self.radial_bounds.max_norm.mul_(s_max)
        self.last_popart_cond = float(
            torch.linalg.matrix_norm(t64 - torch.eye(s, dtype=torch.float64), ord="fro").item()
        )

        self.host_feat_whitener.refresh()
        return t64, t_inv_t64

    @torch.no_grad()
    def _set_slot_want_(self, m: int, w: np.ndarray) -> None:
        w64 = _normalize_np(_project_perp_np(np.asarray(w, dtype=np.float64), self.tabu_pool.u_r))
        self.slot_wants_np[m] = w64
        self.slot_wants[m].copy_(torch.tensor(w64, dtype=torch.float32, device=self.device))

    @torch.no_grad()
    def _set_slot_alpha_(self, m: int, log_lam: float) -> None:
        clamped = float(np.clip(log_lam, self.log_lambda_min, self.log_lambda_max))
        self.log_lambda[m] = clamped
        alpha_rad = math.atan(math.exp(clamped))
        self.slot_alpha[m].fill_(alpha_rad)

    # ---- empirical margin, Lagrangian dual ascent, slot reset, Tier 2 promotion ---------------
    def compute_empirical_displacement(self, next_obs_seq: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Compute discounted mean z and survival-weighted shift `(1-gamma) sum gamma^t (z_t - z_bar_pay)`."""
        z_seq = self.host_feat_whitener(next_obs_seq).astype(np.float64)
        t_len = z_seq.shape[0]
        if t_len == 0:
            zeros = np.zeros(self.obs_dim, dtype=np.float64)
            return zeros, zeros
        gam = float(self.args.gamma)
        weights = gam ** np.arange(t_len, dtype=np.float64)
        z_disc_sum = weights @ z_seq
        w_sum = float(weights.sum())
        z_mean = z_disc_sum / max(w_sum, 1e-12)
        disp = (1.0 - gam) * (z_disc_sum - w_sum * self.z_bar_pay_np)
        return z_mean, disp

    @torch.no_grad()
    def observe_pay_trajectory(self, next_obs_seq: np.ndarray, ema: float = 0.10) -> None:
        """Update z_bar_pay empirically from real pay (slot 0) trajectories."""
        if len(next_obs_seq) == 0 or not self.initialized_basis:
            return
        z_mean, _ = self.compute_empirical_displacement(next_obs_seq)
        self.z_bar_pay_np = (1.0 - ema) * self.z_bar_pay_np + ema * z_mean
        self.z_bar_pay.copy_(torch.tensor(self.z_bar_pay_np, dtype=torch.float32, device=self.device))

    @torch.no_grad()
    def observe_explorer_trajectory(self, m: int, next_obs_seq: np.ndarray, *, update_dual: bool = True) -> float:
        """Update wirehead-proof empirical margin_m, disp_ema[m], and Lagrangian alpha_m."""
        if len(next_obs_seq) == 0 or not self.initialized_basis:
            return self.margin_ema[m]
        _, disp = self.compute_empirical_displacement(next_obs_seq)
        margin_ep = float(np.dot(self.slot_wants_np[m], disp))

        if not self.margin_has_obs[m]:
            self.margin_ema[m] = margin_ep
            self.disp_ema[m] = disp.copy()
            self.margin_has_obs[m] = True
        else:
            self.margin_ema[m] = 0.7 * self.margin_ema[m] + 0.3 * margin_ep
            self.disp_ema[m] = 0.7 * self.disp_ema[m] + 0.3 * disp

        if update_dual:
            # Dual ascent on sustained distinctness: margin_m >= delta.
            new_log_lam = self.log_lambda[m] + self.args.dual_lr * (self.args.distinct_delta - margin_ep)
            self._set_slot_alpha_(m, new_log_lam)

        return margin_ep

    @torch.no_grad()
    def reset_explorer_slot(self, m: int, new_want: Optional[np.ndarray] = None, *, archive_current: bool = True) -> None:
        """In-place reset of explorer slot `m` (head weights, targets, Adam state, bounds, bandit)."""
        if not (1 <= m < self.num_selves):
            raise ValueError(f"Explorer slot index m must be in [1, {self.num_selves - 1}], got {m}")
        if archive_current:
            self.tabu_pool.add_archive(self.disp_ema[m])

        iso = bool(self.args.isotropic_init)
        # Re-initialize actor slice m and copy to actor_target.
        _reinit_ensemble_slice_(self.actor.l0, [m], isotropic_init=iso)
        for layer in (self.actor.l1, self.actor.l2, self.actor.l3):
            _reinit_ensemble_slice_(layer, [m], isotropic_init=False)
        for dst, src in zip(self.actor_target.parameters(), self.actor.parameters()):
            dst.data[m].copy_(src.data[m])

        # Re-initialize critic twin slices [2m, 2m+1] and copy to critic_target.
        c_slices = [2 * m, 2 * m + 1]
        _reinit_ensemble_slice_(self.critic.q0, c_slices, isotropic_init=iso)
        for layer in (self.critic.q1, self.critic.q2, self.critic.q3):
            _reinit_ensemble_slice_(layer, c_slices, isotropic_init=False)
        for dst, src in zip(self.critic_target.parameters(), self.critic.parameters()):
            for c_i in c_slices:
                dst.data[c_i].copy_(src.data[c_i])

        if self.log_alpha is not None:
            self.log_alpha.data[m].zero_()

        # Zero Adam momentum/variance slices in-place (preserves CUDA-graph pointers!).
        _zero_adam_slices_(self.aa_optimizer, list(self.actor.parameters()), [m])
        if self.log_alpha is not None:
            _zero_adam_slices_(self.aa_optimizer, [self.log_alpha], [m])
        _zero_adam_slices_(self.crit_optimizer, list(self.critic.parameters()), c_slices)

        # Reset per-slot target bounds safely (seeded from pay's current range so first 250 steps aren't [0,0]).
        self.pay_bounds.running_min[m].fill_(1e8)
        self.pay_bounds.running_max[m].fill_(-1e8)
        self.pay_bounds.min_target[m].copy_(torch.minimum(self.pay_bounds.min_target[0], torch.tensor(-10.0, device=self.device)))
        self.pay_bounds.max_target[m].copy_(torch.maximum(self.pay_bounds.max_target[0], torch.tensor(10.0, device=self.device)))
        self.radial_bounds.running_max_norm[m].fill_(self.radial_bounds.init_bound)
        self.radial_bounds.max_norm[m].copy_(
            torch.maximum(self.radial_bounds.max_norm[0], torch.tensor(self.radial_bounds.init_bound, device=self.device))
        )

        # Assign next unexplored signed direction.
        if new_want is None:
            other_wants = [self.slot_wants_np[j] for j in range(1, self.num_selves) if j != m]
            new_want = self.tabu_pool.select_next(other_wants)
        self._set_slot_want_(m, new_want)
        self._set_slot_alpha_(m, math.log(math.tan(math.radians(60.0))))
        self.margin_ema[m] = 0.0
        self.margin_has_obs[m] = False
        self.disp_ema[m] = None
        self.bandit.reset_slot(m, first_eval_at=self.args.slot_eval_freq)
        self.policy.refresh()

    @torch.no_grad()
    def promote_explorer_to_pay(
        self,
        m: int,
        confirmed_pay: float,
        confirmed_z_mean: Optional[np.ndarray] = None,
        confirmed_disp: Optional[np.ndarray] = None,
    ) -> None:
        """Tier 2 Verified Ground-Truth Head Promotion: clone slot `m` -> slot `0` (pay) in-place."""
        if not (1 <= m < self.num_selves):
            raise ValueError(f"Explorer slot index m must be in [1, {self.num_selves - 1}], got {m}")

        # Copy actor, actor_target, critic, critic_target, log_alpha, and target bounds m -> 0.
        for mod in (self.actor, self.actor_target):
            _copy_ensemble_slice_(mod, [m], [0])
        for mod in (self.critic, self.critic_target):
            _copy_ensemble_slice_(mod, [2 * m, 2 * m + 1], [0, 1])
        if self.log_alpha is not None:
            # Slot m optimizes unit-scale objective (Q_pay / live_r_scale); translate temperature to slot 0 raw scale.
            shifted_log_alpha = (self.log_alpha.data[m] + math.log(max(self.live_r_scale_float, 1e-3))).clamp(-5.0, 5.0)
            self.log_alpha.data[0].copy_(shifted_log_alpha)

        for t in (
            self.pay_bounds.running_min,
            self.pay_bounds.running_max,
            self.pay_bounds.min_target,
            self.pay_bounds.max_target,
            self.radial_bounds.running_max_norm,
            self.radial_bounds.max_norm,
        ):
            t[0].copy_(t[m])

        # Zero slot 0's Adam state strictly in-place.
        _zero_adam_slices_(self.aa_optimizer, list(self.actor.parameters()), [0])
        if self.log_alpha is not None:
            _zero_adam_slices_(self.aa_optimizer, [self.log_alpha], [0])
        _zero_adam_slices_(self.crit_optimizer, list(self.critic.parameters()), [0, 1])

        self.j_pay = float(confirmed_pay)
        if confirmed_z_mean is not None:
            self.z_bar_pay_np = np.asarray(confirmed_z_mean, dtype=np.float64).copy()
            self.z_bar_pay.copy_(torch.tensor(self.z_bar_pay_np, dtype=torch.float32, device=self.device))

        # Archive the conquered basin and refresh u_r on replay before recycling slot m.
        disp_to_archive = confirmed_disp if confirmed_disp is not None else self.disp_ema[m]
        self.tabu_pool.add_archive(disp_to_archive)

        s, a = self.obs_dim, self.action_dim
        if self.buffer.size >= 256:
            n_samp = min(self.buffer.size, self.args.feat_update_batch)
            idx = torch.randint(0, self.buffer.size, (n_samp,), device=self.device)
            rows = self.buffer.storage.index_select(0, idx)
            z2 = self.feat_whitener.transform(rows[:, s + a : 2 * s + a]).cpu().numpy().astype(np.float64)
            u_r_new = compute_reward_direction(z2, rows[:, -2].cpu().numpy())
            self.tabu_pool.update_reward_direction(u_r_new)
            for j in range(1, self.num_selves):
                if j != m:
                    self._set_slot_want_(j, self.slot_wants_np[j])

        self.promoted_count += 1
        self.reset_explorer_slot(m, archive_current=False)

    # ---- compiled step components (100% pure per-slot Bellman, zero V_GPI/become) -------------
    def _enc_loss_fn(self, raw_s: torch.Tensor, raw_s2: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            enc_s = self.obs_snap1(raw_s)
            enc_s2 = self.obs_snap1(raw_s2)
        zs_s, next_zs = self.encoder.zs_pair(enc_s, enc_s2)
        return F.mse_loss(self.encoder.zsa(zs_s, action), next_zs)

    def _fixed_zsa_raw_fn(self, fzs: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            return self.fixed_encoder.zsa(fzs, action)

    def _crit_target_fn(
        self,
        raw_s2: torch.Tensor,
        enc_s2_snap1: torch.Tensor,
        enc_s2_snap3: torch.Tensor,
        zs2: torch.Tensor,
        reward: torch.Tensor,
        not_done: torch.Tensor,
        noise: torch.Tensor,
    ):
        args = self.args
        k = self.num_selves
        b = raw_s2.shape[0]
        with torch.no_grad():
            n_clip = (noise * args.target_policy_noise).clamp(-args.noise_clip, args.noise_clip)
            next_mu, _ = self.actor_target(enc_s2_snap3, zs2)  # (K, B, A)
            next_action = (next_mu + n_clip.unsqueeze(0)).clamp(-1.0, 1.0)
            zs2_k = zs2.unsqueeze(0).expand(k, b, -1)
            zsa2 = self.fixed_encoder_target.zsa(
                zs2_k.reshape(k * b, -1), next_action.reshape(k * b, -1)
            ).view(k, b, -1)
            psi2 = self.critic_target(enc_s2_snap1, next_action, zsa2, zs2_k)  # (K, B, 2, 2 + d)

            # Component 0 (Q_pay): 100% strictly on-policy twin-min + per-slot bounds (NO V_GPI!).
            q_pay_next = psi2[:, :, :, 0].amin(dim=2)  # (K, B)
            q_pay_next_c = q_pay_next.clamp(
                min=self.pay_bounds.min_target.unsqueeze(1),
                max=self.pay_bounds.max_target.unsqueeze(1),
            )
            r_row = reward.squeeze(1).unsqueeze(0)  # (1, B)
            nd_row = not_done.squeeze(1).unsqueeze(0)  # (1, B)
            y_pay = r_row + args.gamma * nd_row * q_pay_next_c  # (K, B)

            # Select pessimistic twin per slot for [H_k, psi_z]:
            #   - slot 0: min over Q_pay
            #   - explorer slots 1..M: min over slot m's survival-centered intrinsic objective
            c_sel_0 = psi2[0:1, :, :, 0].argmin(dim=2)  # (1, B)
            w_exp = self.slot_wants[1:]  # (M, d)
            w_dot_zpay = (w_exp * self.z_bar_pay.unsqueeze(0)).sum(dim=-1)  # (M,)
            q_int_twins = (psi2[1:, :, :, 2:] * w_exp[:, None, None, :]).sum(dim=-1) - (
                w_dot_zpay[:, None, None] * psi2[1:, :, :, 1]
            )  # (M, B, 2)
            c_sel_exp = q_int_twins.argmin(dim=2)  # (M, B)
            c_sel = torch.cat([c_sel_0, c_sel_exp], dim=0)  # (K, B)

            gather_idx = c_sel.view(k, b, 1, 1).expand(k, b, 1, self.psi_dim - 1)
            aux_next = psi2[:, :, :, 1:].gather(2, gather_idx).squeeze(2)  # (K, B, 1 + d)

            # Component 1 (H_k): strictly clamped to [0, 1/(1-gamma)] (Fix #4).
            h_next_c = aux_next[:, :, 0].clamp(0.0, self.h_max)
            y_h = (1.0 + args.gamma * nd_row * h_next_c).clamp(0.0, self.h_max)  # (K, B)

            # Components 2..d+1 (psi_z): unclipped z(s') + O(d)-invariant RadialTargetBounds (Fixes #1 & #4).
            z_next = self.feat_whitener.transform(raw_s2)  # (B, d) UNCLIPPED!
            psi_z_next_c = self.radial_bounds.clamp(aux_next[:, :, 1:])  # (K, B, d)
            y_z = z_next.unsqueeze(0) + args.gamma * nd_row.unsqueeze(-1) * psi_z_next_c  # (K, B, d)

            return y_pay, y_h, y_z

    def _crit_online_fn(
        self,
        raw_s: torch.Tensor,
        action: torch.Tensor,
        fixed_zsa: torch.Tensor,
        fixed_zs: torch.Tensor,
        y_pay: torch.Tensor,
        y_h: torch.Tensor,
        y_z: torch.Tensor,
    ):
        args = self.args
        enc_s_live = self.obs_encoder(raw_s)
        psi = self.critic(enc_s_live, action, fixed_zsa, fixed_zs)  # (K, B, 2, 2 + d)

        td_pay = (psi[:, :, :, 0] - y_pay.unsqueeze(2)).abs()  # (K, B, 2)
        td_h = ((psi[:, :, :, 1] - y_h.unsqueeze(2)) * (1.0 - args.gamma)).abs()  # (K, B, 2)
        td_z = (psi[:, :, :, 2:] - y_z.unsqueeze(2)).abs()  # (K, B, 2, d)

        # Sum across K independent heads so every head gets exact full TD7 gradient magnitude.
        pay_elem = torch.where(td_pay < args.min_priority, 0.5 * td_pay.pow(2), args.min_priority * td_pay)
        pay_loss = pay_elem.sum(dim=2).mean(dim=1).sum()

        h_elem = torch.where(td_h < 1.0, 0.5 * td_h.pow(2), td_h - 0.5)
        z_elem = torch.where(td_z < 1.0, 0.5 * td_z.pow(2), td_z - 0.5)
        aux_loss = (h_elem.sum(dim=2).mean(dim=1) + z_elem.mean(dim=3).sum(dim=2).mean(dim=1)).sum()

        critic_loss = pay_loss + aux_loss
        # LAP priority anchored on pay slot 0 + gentle mean explorer surprise.
        td_p0 = td_pay[0].amax(dim=1)
        td_exp = td_pay[1:].mean(dim=0).amax(dim=1)
        prio = torch.maximum(td_p0, 0.5 * td_exp).detach().clamp(min=args.min_priority).pow(args.lap_alpha)
        q_pay_0_mean = psi[0, :, :, 0].detach().mean()
        return critic_loss, pay_loss.detach(), aux_loss.detach(), prio, q_pay_0_mean, enc_s_live.detach()

    def _aa_loss_fn(
        self,
        enc_s_snap2: torch.Tensor,
        enc_s_for_crit: torch.Tensor,
        fixed_zs: torch.Tensor,
        eps: torch.Tensor,
    ):
        args = self.args
        k = self.num_selves
        b = enc_s_snap2.shape[0]
        mu, log_std = self.actor(enc_s_snap2, fixed_zs)  # (K, B, A)
        action = mu + log_std.exp() * eps if args.sd_noise else mu
        zs_k = fixed_zs.unsqueeze(0).expand(k, b, -1)
        zsa = self.fixed_encoder.zsa(zs_k.reshape(k * b, -1), action.reshape(k * b, -1)).view(k, b, -1)
        psi = self.critic(enc_s_for_crit, action, zsa, zs_k)  # (K, B, 2, 2 + d)
        psi_mean = psi.mean(dim=2)  # (K, B, 2 + d)

        # Slot 0: pure real pay Q_pay (ZERO Tier 1 GPI!).
        q_obj_0 = psi_mean[0:1, :, 0]  # (1, B)

        # Explorer slots 1..M: exact 1:1 pay-vs-intrinsic scale parity via live replay reward scale!
        # Q_pay itself stays in raw unscaled reward (100% stationary Bellman target); only actor loss divides by live_r_scale.
        q_pay_exp = psi_mean[1:, :, 0] / self.live_r_scale  # (M, B)
        w_exp = self.slot_wants[1:]  # (M, d)
        w_dot_zpay = (w_exp * self.z_bar_pay.unsqueeze(0)).sum(dim=-1)  # (M,)
        q_int_exp = (psi_mean[1:, :, 2:] * w_exp[:, None, :]).sum(dim=-1) - w_dot_zpay[:, None] * psi_mean[1:, :, 1]
        cos_a = self.slot_alpha[1:].cos().unsqueeze(1)
        sin_a = self.slot_alpha[1:].sin().unsqueeze(1)
        q_obj_exp = cos_a * q_pay_exp + sin_a * q_int_exp  # (M, B)

        q_obj_all = torch.cat([q_obj_0, q_obj_exp], dim=0)  # (K, B)
        actor_losses = -q_obj_all.mean(dim=1)  # (K,)

        if args.sd_noise:
            alpha = self.log_alpha.detach().exp()  # (K,)
            ent = log_std.sum(dim=-1)  # (K, B)
            actor_losses = actor_losses - alpha * ent.mean(dim=1)
            alpha_losses = -(self.log_alpha.exp() * (self.target_entropy - ent.detach().mean(dim=1)))
            total_loss = actor_losses.sum() + alpha_losses.sum()
            sigma0 = log_std[0].detach().exp()
            sigma_stats = torch.stack([sigma0.mean(), sigma0.amin(), sigma0.amax()])
        else:
            total_loss = actor_losses.sum()
            sigma_stats = torch.zeros(3, device=self.device)
        return total_loss, actor_losses[0].detach(), sigma_stats

    def _hard_update_device(self) -> None:
        with torch.no_grad():
            for destination, source in self._hard_updates:
                torch._foreach_copy_(destination, source)
            self.fixed_encoder.refresh_fast_cache_()
            self.fixed_encoder_target.refresh_fast_cache_()
            self.buffer.refresh_max_priority()
            self.pay_bounds.sync()
            self.radial_bounds.sync()

    def _make_step(self, update_actor: bool):
        args, device = self.args, self.device
        s_dim, a_dim = self.obs_dim, self.action_dim
        k = self.num_selves
        has_state = self.obs_encoder.has_state
        clip_obs = bool(self._obs_grad_params) and args.obs_grad_clip > 0.0

        def step():
            s0 = torch.cuda.current_stream(device)
            batch, ind = self.buffer.sample(args.batch_size)
            raw_s = batch[:, :s_dim]
            action = batch[:, s_dim : s_dim + a_dim]
            raw_s2 = batch[:, s_dim + a_dim : 2 * s_dim + a_dim]
            reward = batch[:, -2:-1]
            not_done = batch[:, -1:]
            noise = torch.randn(args.batch_size, a_dim, device=device)

            self._ev_fork.record(s0)
            self._s_enc.wait_event(self._ev_fork)
            self._s_fxs.wait_event(self._ev_fork)

            # Stream 1 (s_enc): SALE encoder on obs_snap1.
            with torch.cuda.stream(self._s_enc):
                self.enc_optimizer.zero_grad(set_to_none=False)
                enc_loss = self._enc_loss(raw_s, raw_s2, action)
                enc_loss.backward()
                self.enc_optimizer.step()
                with torch.no_grad():
                    self.metrics[0].copy_(enc_loss.detach())
                self._ev_enc_done.record(self._s_enc)

            # Stream 2 (s_fxs): fixed_encoder on obs_snap2.
            with torch.cuda.stream(self._s_fxs):
                with torch.no_grad():
                    enc_s_snap2 = self.obs_snap2(raw_s)
                    fixed_zs = self.fixed_encoder.zs_fast(enc_s_snap2)
                fixed_zsa = self._fixed_zsa_fn(fixed_zs, action)
                self._ev_fxs_done.record(self._s_fxs)

            # Main stream (s0): target computation (obs_snap3 for actor_target/fixed_encoder_target,
            # obs_snap1 for critic_target).
            with torch.no_grad():
                enc_s2_snap3 = self.obs_snap3(raw_s2)
                enc_s2_snap1 = self.obs_snap1(raw_s2) if has_state else enc_s2_snap3
                zs2 = self.fixed_encoder_target.zs_fast(enc_s2_snap3)
            y_pay, y_h, y_z = self._crit_target(raw_s2, enc_s2_snap1, enc_s2_snap3, zs2, reward, not_done, noise)

            s0.wait_event(self._ev_fxs_done)
            self.crit_optimizer.zero_grad(set_to_none=False)
            crit_loss, pay_loss, aux_loss, prio, q_pay_0, enc_s_live = self._crit_online(
                raw_s, action, fixed_zsa, fixed_zs, y_pay, y_h, y_z
            )
            crit_loss.backward()
            if clip_obs:
                torch.nn.utils.clip_grad_norm_(self._obs_grad_params, args.obs_grad_clip)
            self.crit_optimizer.step()

            # Offload bounds + LAP priority + metrics onto s_fxs (overlaps with actor!).
            self._ev_crit_done.record(s0)
            self._s_fxs.wait_event(self._ev_crit_done)
            with torch.cuda.stream(self._s_fxs):
                with torch.no_grad():
                    self.pay_bounds.update(y_pay, reduce_dims=1)
                    self.radial_bounds.update(y_z)
                    self.buffer.update_priorities(ind, prio)
                    self.metrics[1].copy_(crit_loss.detach())
                    self.metrics[2].copy_(pay_loss)
                    self.metrics[3].copy_(aux_loss)
                    self.metrics[4].copy_(q_pay_0)
                self._ev_post_done.record(self._s_fxs)

            if update_actor:
                eps = torch.randn(k, args.batch_size, a_dim, device=device)
                enc_s_for_crit = self.obs_encoder(raw_s).detach() if self.obs_encoder.has_params else enc_s_live
                self.aa_optimizer.zero_grad(set_to_none=False)
                total_aa_loss, act_loss_0, sigma_stats = self._aa_loss(enc_s_snap2, enc_s_for_crit, fixed_zs, eps)
                total_aa_loss.backward(inputs=self._actor_grad_params)
                self.aa_optimizer.step()
                with torch.no_grad():
                    self.metrics[5].copy_(act_loss_0)
                    self.metrics[6:9].copy_(sigma_stats)

            s0.wait_event(self._ev_post_done)
            s0.wait_event(self._ev_enc_done)

        return step

    # ---- acting & burst training --------------------------------------------------------------
    def select_action(self, obs: np.ndarray, slot_idx: int, rng: np.random.Generator) -> np.ndarray:
        mu, log_std = self.policy.act_self(obs, slot_idx, raw=True)
        sigma = np.exp(log_std) if self.args.sd_noise else self.args.exploration_noise
        return np.clip(mu + sigma * rng.standard_normal(mu.shape, dtype=np.float32), -1.0, 1.0)

    def train_burst(self, steps: int) -> None:
        self.runner.run_burst(steps)
        self.policy.refresh()
        if self.writer is not None:
            t = self.training_steps
            vals = dict(zip(self.metric_names, self.metrics.tolist()))
            for name in ("encoder_loss", "critic_loss", "pay_loss", "aux_loss", "q_pay_0", "actor_loss_0"):
                self.writer.add_scalar(f"losses/{name}", vals[name], t)
            self.writer.add_scalar("charts/pay_max_target", float(self.pay_bounds.max_target[0].item()), t)
            self.writer.add_scalar("charts/pay_min_target", float(self.pay_bounds.min_target[0].item()), t)
            self.writer.add_scalar("charts/radial_bound_0", float(self.radial_bounds.max_norm[0].item()), t)
            self.writer.add_scalar("diag/live_r_scale", self.live_r_scale_float, t)
            self.writer.add_scalar("diag/popart_fro_diff", self.last_popart_cond, t)
            if self.args.sd_noise:
                for name in ("sigma_mean_0", "sigma_min_0", "sigma_max_0"):
                    self.writer.add_scalar(f"charts/{name}", vals[name], t)
                self.writer.add_scalar("losses/alpha_0", float(self.log_alpha[0].detach().exp().item()), t)

    def checkpoint_dict(self, global_step: int) -> dict:
        k = self.num_selves
        return {
            "actor": self.actor.state_dict(),
            "encoder": self.encoder.state_dict(),
            "fixed_encoder": self.fixed_encoder.state_dict(),
            "critic": self.critic.state_dict(),
            "obs_encoder": self.obs_encoder.state_dict(),
            "obs_snap1": self.obs_snap1.state_dict(),
            "obs_snap2": self.obs_snap2.state_dict(),
            "obs_snap3": self.obs_snap3.state_dict(),
            "fixed_obs_encoder": self.obs_snap2.state_dict(),
            "obs_encoder_config": self.obs_encoder.config_dict(),
            "obs_mode": self.args.obs_mode,
            "env_id": self.args.env_id,
            "obs_dim": self.obs_dim,
            "state_dim": self.state_dim,
            "action_dim": self.action_dim,
            "psi_dim": self.psi_dim,
            "num_selves": k,
            "pay_index": 0,
            "self_names": ["pay"] + [f"slot_{m}" for m in range(1, k)],
            "zs_dim": self.args.zs_dim,
            "hidden_dim": self.args.hidden_dim,
            "sd_noise": self.args.sd_noise,
            "obs_rotation": self.obs_rotation,
            "obs_rotation_seed": self.args.obs_rotation_seed,
            "slot_wants": self.slot_wants.cpu(),
            "slot_alpha": self.slot_alpha.cpu(),
            "z_bar_pay": self.z_bar_pay.cpu(),
            "u_r": torch.tensor(self.tabu_pool.u_r, dtype=torch.float32),
            "live_r_scale": float(self.live_r_scale_float),
            "feat_whitener": self.feat_whitener.state_dict_tensors(),
            "retired_count": int(self.retired_count),
            "promoted_count": int(self.promoted_count),
            "global_step": int(global_step),
            "args": vars(self.args),
        }


# ---------------------------------------------------------------------------
# Batched deterministic CPU evaluators (zero privileged obs indexing!)
# ---------------------------------------------------------------------------
def evaluate_slots(
    policy: HostEnsemblePolicy,
    eval_envs: list[gym.Env],
    slot_indices: Sequence[int],
    max_action: float,
    obs_rotation: Optional[np.ndarray] = None,
    *,
    return_trajectories: bool = False,
    seed_base: Optional[int] = None,
):
    """Run one deterministic episode per `(env, slot_idx)` in lockstep.

    Reads torso rotations strictly from MuJoCo `data.qpos[rooty]` (diagnostic only, never seen by
    the policy) so rotated observations `Q @ obs` are handled with zero coordinate assumptions.
    """
    n = len(slot_indices)
    envs = eval_envs[:n]
    raw_list = []
    for i, env in enumerate(envs):
        obs_i, _ = env.reset(seed=None if seed_base is None else int(seed_base) + i)
        raw_list.append(obs_i)
    raw = np.stack(raw_list).astype(np.float32)

    pitch_idx = _pitch_qpos_index(envs[0])
    joint_slice = _joint_qvel_slice(envs[0])
    start_pitch = np.array(
        [float(e.unwrapped.data.qpos[pitch_idx]) if pitch_idx is not None else 0.0 for e in envs],
        dtype=np.float64,
    )
    end_pitch = start_pitch.copy()

    returns = np.zeros(n, dtype=np.float64)
    speeds = np.zeros(n, dtype=np.float64)
    active = np.ones(n, dtype=bool)
    traj_obs: list[list[np.ndarray]] = [[] for _ in range(n)] if return_trajectories else []

    rot_t = None if obs_rotation is None else obs_rotation.astype(np.float32).T
    unique_slots = sorted(set(int(s) for s in slot_indices))
    slot_groups = {s: np.array([i for i, si in enumerate(slot_indices) if int(si) == s], dtype=np.int64) for s in unique_slots}

    while active.any():
        obs_in = raw @ rot_t if rot_t is not None else raw
        actions = np.empty((n, policy.action_dim), dtype=np.float32)
        for s_idx, grp in slot_groups.items():
            act_grp = grp[active[grp]]
            if act_grp.size > 0:
                mu, _ = policy.act_self(obs_in[act_grp], s_idx, raw=True)
                actions[act_grp] = mu
        for i in np.flatnonzero(active):
            nxt, reward, terminated, truncated, _ = envs[i].step(actions[i] * max_action)
            raw[i] = nxt
            returns[i] += float(reward)
            if return_trajectories:
                nxt_obs = (nxt.astype(np.float32) @ rot_t) if rot_t is not None else nxt.astype(np.float32)
                traj_obs[i].append(nxt_obs)
            if pitch_idx is not None:
                end_pitch[i] = float(envs[i].unwrapped.data.qpos[pitch_idx])
            speeds[i] = max(speeds[i], float(np.abs(envs[i].unwrapped.data.qvel[joint_slice]).max()))
            active[i] = not (terminated or truncated)

    turns = (end_pitch - start_pitch) / (2.0 * np.pi)
    if return_trajectories:
        traj_arrays = [np.stack(seq, axis=0) if seq else np.zeros((0, raw.shape[1]), dtype=np.float32) for seq in traj_obs]
        return returns, turns, speeds, traj_arrays
    return returns, turns, speeds


def _parse_checkpoint_steps(spec: str) -> set[int]:
    if not spec.strip():
        return set()
    return {int(tok.strip()) for tok in spec.split(",") if tok.strip()}


# ---------------------------------------------------------------------------
# Main training loop
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    args = tyro.cli(Args)
    run_name = f"{args.env_id}__{args.exp_name}__{args.seed}__{int(time.time())}"
    writer = SummaryWriter(f"runs/{run_name}")
    writer.add_text(
        "hyperparameters",
        "|param|value|\n|-|-|\n%s" % ("\n".join([f"|{key}|{value}|" for key, value in vars(args).items()])),
    )

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    configure_runtime()
    assert torch.cuda.is_available(), "CUDA is required"
    device = torch.device("cuda")

    env = gym.make(args.env_id)
    env.action_space.seed(args.seed)
    assert isinstance(env.action_space, gym.spaces.Box), "only continuous action space is supported"
    obs_dim = int(np.prod(env.observation_space.shape))
    action_dim = int(np.prod(env.action_space.shape))
    max_action = float(env.action_space.high[0])

    obs_rotation = (
        make_orthogonal_matrix(obs_dim, args.obs_rotation_seed, dtype=np.float64)
        if args.obs_rotation_seed >= 0
        else None
    )
    agent = AdaptiveSelvesAgent(obs_dim, action_dim, env.spec.max_episode_steps, args, device, writer, obs_rotation)

    k_selves = agent.num_selves
    n_eval_envs = max(args.eval_eps, k_selves, 2 * args.eval_eps)
    eval_envs = [gym.make(args.env_id) for _ in range(n_eval_envs)]
    for i, eval_env in enumerate(eval_envs):
        eval_env.reset(seed=args.seed + 100 + i)

    print(
        f"[v7_adaptive] env={args.env_id} obs_mode={args.obs_mode} obs_dim={obs_dim} enc_dim={agent.state_dim} "
        f"K={k_selves} (1 pay + {args.num_explorers} explorers) rot_seed={args.obs_rotation_seed} "
        f"isotropic_init={args.isotropic_init} fourier_lr={args.fourier_lr} obs_grad_clip={args.obs_grad_clip}",
        flush=True,
    )

    timer = PhaseTimer()
    ckpt_steps = sorted(_parse_checkpoint_steps(args.checkpoint_steps))
    saved_ckpts: set[int] = set()
    rot_f32_t = None if obs_rotation is None else obs_rotation.astype(np.float32).T

    def maybe_rotate_obs(raw_obs: np.ndarray) -> np.ndarray:
        x = np.asarray(raw_obs, dtype=np.float32)
        return x @ rot_f32_t if rot_f32_t is not None else x

    start_time = time.time()
    allow_train = False
    active_slot = 0
    obs_raw, _ = env.reset(seed=args.seed)
    obs = maybe_rotate_obs(obs_raw)
    ep_return, ep_length = 0.0, 0
    ep_next_obs: list[np.ndarray] = []
    next_timing_log = 10000
    next_eval_step = 0
    next_sweep_step = args.sweep_freq

    for global_step in range(args.total_timesteps + 1):
        # Periodic deterministic pay_self (slot 0) evaluation.
        if global_step >= next_eval_step:
            next_eval_step += args.eval_freq
            with timer.span("eval", use_cuda=False):
                pay_rets, pay_turns, _, pay_trajs = evaluate_slots(
                    agent.policy, eval_envs, [0] * args.eval_eps, max_action, obs_rotation, return_trajectories=True
                )
            eval_return = float(pay_rets.mean())
            if allow_train:
                agent.j_pay = eval_return
                for tr in pay_trajs:
                    agent.observe_pay_trajectory(tr, ema=0.10)
            writer.add_scalar("charts/episodic_return", eval_return, global_step)
            writer.add_scalar("charts/pay_turns", float(np.abs(pay_turns).mean()), global_step)
            print(
                f"global_step={global_step}, pay_self={eval_return:.1f} "
                f"(retired={agent.retired_count}, promoted={agent.promoted_count})",
                flush=True,
            )

        # Periodic full-slot sweep & selves.jsonl logging.
        if allow_train and global_step >= next_sweep_step:
            next_sweep_step += args.sweep_freq
            with timer.span("eval", use_cuda=False):
                s_pays, s_turns, s_speeds = evaluate_slots(
                    agent.policy, eval_envs, list(range(k_selves)), max_action, obs_rotation
                )
            names = ["pay"] + [f"slot_{m}" for m in range(1, k_selves)]
            alphas_deg = [0.0] + [round(math.degrees(float(agent.slot_alpha[m].item())), 1) for m in range(1, k_selves)]
            margins = [0.0] + [round(float(agent.margin_ema[m]), 3) for m in range(1, k_selves)]
            p_beats = [1.0] + [
                round(agent.bandit.posterior(m, agent.effective_j_pay, agent.return_scale)[3], 4)
                for m in range(1, k_selves)
            ]
            rotating = np.abs(s_turns) > 10.0
            best_exp = 1 + int(np.argmax(s_pays[1:]))
            most_rot = int(np.argmax(np.abs(s_turns)))
            best_rot_pay = float(s_pays[rotating].max()) if rotating.any() else 0.0

            for tag, val in (
                ("best_other_pay", float(s_pays[best_exp])),
                ("max_rotations", float(abs(s_turns[most_rot]))),
                ("count_rotating", float(rotating.sum())),
                ("best_rotating_pay", best_rot_pay),
                ("retired_count", float(agent.retired_count)),
                ("promoted_count", float(agent.promoted_count)),
                ("archive_size", float(len(agent.tabu_pool.archive_b))),
            ):
                writer.add_scalar(f"selves/{tag}", val, global_step)
            print(
                f"  selves: pay={s_pays[0]:.0f} | best_exp={names[best_exp]} pay={s_pays[best_exp]:.0f} "
                f"turns={s_turns[best_exp]:.1f} alpha={alphas_deg[best_exp]:.0f}d margin={margins[best_exp]:.2f} "
                f"p_beat={p_beats[best_exp]:.3f} | max_rot={abs(s_turns[most_rot]):.1f} "
                f"| ret={agent.retired_count} prom={agent.promoted_count} arch={len(agent.tabu_pool.archive_b)}",
                flush=True,
            )
            with open(f"runs/{run_name}/selves.jsonl", "a") as f:
                f.write(
                    json.dumps(
                        {
                            "step": global_step,
                            "names": names,
                            "pay": s_pays.round(1).tolist(),
                            "turns": s_turns.round(2).tolist(),
                            "joint_speed": s_speeds.round(1).tolist(),
                            "alpha_deg": alphas_deg,
                            "margin": margins,
                            "p_beat": p_beats,
                            "retired_count": agent.retired_count,
                            "promoted_count": agent.promoted_count,
                            "archive_size": len(agent.tabu_pool.archive_b),
                        }
                    )
                    + "\n"
                )

        if args.save_model:
            for cs in ckpt_steps:
                if global_step >= cs and cs not in saved_ckpts:
                    ckpt_path = f"runs/{run_name}/{args.exp_name}_step{cs}.cleanrl_model"
                    torch.save(agent.checkpoint_dict(global_step), ckpt_path)
                    saved_ckpts.add(cs)
                    print(f"checkpoint saved to {ckpt_path}", flush=True)

        if global_step == args.total_timesteps:
            break

        with timer.span("rollout", use_cuda=False):
            if allow_train:
                action = agent.select_action(obs, active_slot, rng)
            else:
                action = (env.action_space.sample() / max_action).astype(np.float32)

        with timer.span("env", use_cuda=False):
            next_raw, reward, terminated, truncated, _ = env.step(action * max_action)
        next_obs = maybe_rotate_obs(next_raw)
        agent.stage(obs, action, next_obs, float(reward), float(terminated and not truncated))
        ep_next_obs.append(next_obs)
        obs = next_obs
        ep_return += float(reward)
        ep_length += 1

        if terminated or truncated:
            writer.add_scalar("life/mixed_return", ep_return, global_step)
            writer.add_scalar("charts/episodic_length", ep_length, global_step)
            writer.add_scalar("charts/SPS", int(global_step / max(time.time() - start_time, 1e-6)), global_step)

            with timer.span("update"):
                agent.flush(record_warmup_episode=(not allow_train))
                if not allow_train and agent.buffer.size >= args.learning_starts:
                    agent.initialize_after_warmup()
                    allow_train = True
                if allow_train:
                    agent.train_burst(ep_length)

            # Post-episode empirical updates, Bayesian bandit eval, Tier 2 promotion & retirement.
            if allow_train:
                ep_seq = np.stack(ep_next_obs, axis=0)
                if active_slot == 0:
                    agent.observe_pay_trajectory(ep_seq, ema=0.10)
                else:
                    m = active_slot
                    agent.observe_explorer_trajectory(m, ep_seq, update_dual=True)
                    agent.bandit.rollout_steps[m] += ep_length

                    if agent.bandit.rollout_steps[m] >= agent.bandit.next_eval_at[m]:
                        agent.bandit.next_eval_at[m] = agent.bandit.rollout_steps[m] + args.slot_eval_freq
                        with timer.span("eval", use_cuda=False):
                            e_pays, _, _, e_trajs = evaluate_slots(
                                agent.policy,
                                eval_envs,
                                [m] * args.slot_eval_eps,
                                max_action,
                                obs_rotation,
                                return_trajectories=True,
                            )
                        slot_pay = float(e_pays.mean())
                        for tr in e_trajs:
                            agent.observe_explorer_trajectory(m, tr, update_dual=False)
                        agent.bandit.record_eval(m, agent.bandit.rollout_steps[m], slot_pay)

                        # Tier 2 Verified Ground-Truth Head Promotion check.
                        s_scale = agent.return_scale
                        prom_thresh = max(args.promote_ratio * agent.j_pay, agent.j_pay + (args.promote_ratio - 1.0) * s_scale)
                        promoted = False
                        if slot_pay > prom_thresh:
                            with timer.span("eval", use_cuda=False):
                                c_pays_m, _, _, c_trajs_m = evaluate_slots(
                                    agent.policy,
                                    eval_envs,
                                    [m] * args.eval_eps,
                                    max_action,
                                    obs_rotation,
                                    return_trajectories=True,
                                    seed_base=args.seed + 500,
                                )
                                c_pays_0, _, _ = evaluate_slots(
                                    agent.policy,
                                    eval_envs,
                                    [0] * args.eval_eps,
                                    max_action,
                                    obs_rotation,
                                    seed_base=args.seed + 500,
                                )
                            jm_c = float(c_pays_m.mean())
                            j0_c = float(c_pays_0.mean())
                            c_thresh = max(args.promote_ratio * j0_c, j0_c + (args.promote_ratio - 1.0) * s_scale)
                            if jm_c > c_thresh:
                                z_means, disps = zip(*(agent.compute_empirical_displacement(tr) for tr in c_trajs_m))
                                agent.promote_explorer_to_pay(
                                    m,
                                    confirmed_pay=jm_c,
                                    confirmed_z_mean=np.mean(z_means, axis=0),
                                    confirmed_disp=np.mean(disps, axis=0),
                                )
                                promoted = True
                                print(
                                    f"  [PROMOTE step={global_step}] slot_{m} ({jm_c:.1f}) > pay ({j0_c:.1f}) "
                                    f"-> cloned to slot 0 (total={agent.promoted_count})",
                                    flush=True,
                                )

                        if not promoted:
                            retire, reason, p_beat = agent.bandit.should_retire(
                                m,
                                agent.effective_j_pay,
                                agent.return_scale,
                                margin_m=agent.margin_ema[m],
                                alpha_m_rad=float(agent.slot_alpha[m].item()),
                                delta=args.distinct_delta,
                            )
                            if retire:
                                agent.retired_count += 1
                                archive_flag = reason != "clone_reject"
                                print(
                                    f"  [RETIRE step={global_step}] slot_{m} reason={reason} "
                                    f"pay={slot_pay:.0f} margin={agent.margin_ema[m]:.2f} "
                                    f"alpha={math.degrees(float(agent.slot_alpha[m].item())):.0f}d "
                                    f"p_beat={p_beat:.4f} (total={agent.retired_count})",
                                    flush=True,
                                )
                                agent.reset_explorer_slot(m, archive_current=archive_flag)

            if global_step >= next_timing_log:
                next_timing_log += 10000
                for name, stats in timer.summary().items():
                    writer.add_scalar(f"time/{name}_s", stats["total_s"], global_step)
                timer.reset()

            # Select next whole-episode slot (50% pay slot 0, 50% Thompson-sampled explorer).
            if allow_train:
                if rng.random() < 0.5:
                    active_slot = 0
                else:
                    active_slot = agent.bandit.sample_explorer(rng, agent.effective_j_pay, agent.return_scale)
            else:
                active_slot = 0

            obs_raw, _ = env.reset()
            obs = maybe_rotate_obs(obs_raw)
            ep_return, ep_length = 0.0, 0
            ep_next_obs.clear()

    if args.save_model:
        model_path = f"runs/{run_name}/{args.exp_name}.cleanrl_model"
        torch.save(agent.checkpoint_dict(args.total_timesteps), model_path)
        print(f"model saved to {model_path}", flush=True)

    env.close()
    for eval_env in eval_envs:
        eval_env.close()
    writer.close()

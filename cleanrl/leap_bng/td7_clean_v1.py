# TD7 Clean v1 — Isolated Critic Architecture & Basin-Leaping Testbed.
#
# Key ideas & novelty:
#   - Pure single-actor (SiTU-GLU + ProjectedBoxClamp, zero legacy tanh), single Twin-Q (K=2)
#     TD7 SALE off-policy learner with zero ensembles, zero BilinearPrior, and zero ent_coef.
#   - Fast FP16 Triton SALE Encoder shared identically across all critic architectures for
#     clean single-variable isolation.
#   - Three isolated critic architectures (`--critic-arch`):
#       1. `legacy_elu`: lossless FP16 Triton Twin-Q critic matching epinet_belief_v2_fast bp_ctrl.
#       2. `ln_elu`: LayerNorm-stabilized Twin-Q (LN on q0 + Linear->LN->ELU on q1/q2) to prevent
#          ELU dead neurons, weight drift, and Hessian roughness.
#       3. `ln_situglu`: LayerNorm-sandwiched SiTU-GLU Twin-Q (M=160, orthogonal init) keeping
#          preactivations in the smooth 1x regime with 0% dead units.
#   - Wall B1 (`--traj-max-backup`): Smoothed Conservative Trajectory-Max Bellman backup taking
#     max(Q_min(s', clip(mu(s')+eps1)), Q_min(s', clip(a'_rep+eps2))) with matched independent
#     target-policy smoothing on both branches, masked strictly to valid non-boundary transitions.
#   - Wall B2 (`--nonlocal-pull`): Dimensionless LCB-gated exponential non-local replay pull
#     scaled by action-sensitivity EMA tau_a = EMA(rms(||grad_a Q_bar(s, a_0)||_2)), invariant to
#     Q -> c*Q + b and identically zero once a_0 outperforms Q_min(s, a_rep).
#
# Hypothesis: LayerNorm critic stabilization eliminates dead-unit rank collapse, while B1 + B2
# let a single actor leap across Q valleys without ensembles or value overestimation.

from __future__ import annotations

from contextlib import ExitStack
from dataclasses import dataclass
import hashlib
import math
import os
from pathlib import Path
import random
import signal
import time
from typing import Literal

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.tensorboard import SummaryWriter
import triton
import tyro

from cleanrl.epinet_belief.epinet_belief_v2_fast import (
    EnsembleLinear,
    FlatFP32ActorAdamState,
    FlatMasterShadowState,
    ProjectedBoxClamp,
    SALEEncoder,
    SiTUGLUActorLayout,
    SiTUGLUHostPolicy,
    TrackingPooledObsNorm,
    TwinQCritic,
    _actor_clip_adam_fp32_kernel,
    _actor_critic_bwd_kernel,
    _actor_critic_fwd_kernel,
    _actor_obj_grad_kernel,
    _actor_state_precomp_kernel,
    _actor_zsa_bwd_kernel,
    _actor_zsa_fwd_kernel,
    _crit_bwd_dx_kernel,
    _crit_dw_adam_kernel,
    _crit_fwd_kernel,
    _enc_bwd_dx_kernel,
    _enc_dw_adam_kernel,
    _enc_zs_fwd_kernel,
    _enc_zsa_fwd_kernel,
    _next_pow2_min,
    _situglu_batched_bwd_dx_kernel,
    _situglu_batched_dw_sqnorm_kernel,
    _situglu_batched_fwd_kernel,
    _update_lap_prio_metrics_kernel,
    avg_l1_norm,
    lap_huber,
    lift_obs_np,
    lifted_obs_dim,
    save_checkpoint,
    transform_obs_torch,
)
from cleanrl.shared.graph_step import ReplayWindow
from cleanrl.shared.host_actor import SITU_GLU_MEAN_SQUARE, situ_glu
from cleanrl.shared.mujoco_env import make_mujoco_vector_env, make_rollout_step
from cleanrl.shared.ppo_loop import explained_variance, gather_metrics
from cleanrl.shared.rollout_transfer import RolloutTransfer
from cleanrl.shared.runtime import configure_compile_cache, configure_runtime
from cleanrl.shared.staggered_envs import compute_phase_offsets, episode_horizon, run_phase_warmup
from cleanrl.shared.timing import PhaseTimer

try:
    IMPLEMENTATION_SHA256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:16]
except OSError:
    IMPLEMENTATION_SHA256 = "unknown"


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


@dataclass
class Args:
    exp_name: str = os.path.basename(__file__)[: -len(".py")]
    """experiment name"""
    seed: int = 1
    """random seed"""
    env_id: str = "HalfCheetah-v4"
    """Gymnasium MuJoCo environment id"""
    total_timesteps: int = 8_000_000
    """total environment transitions (including phase warmup)"""
    num_envs: int = 16
    """parallel environments"""
    num_steps: int = 128
    """rollout length per env (2,048 transitions/rollout at 16x128)"""
    env_threads: int = 2
    """native MuJoCo worker threads"""
    env_backend: Literal["native", "threaded", "sync"] = "native"
    """vector env backend"""
    stagger_phases: bool = True
    """run one unrecorded stochastic horizon to stagger episode ages"""
    capture_video: bool = False
    """record video of env 0 (forces sync backend)"""
    run_dir: str = ""
    """optional explicit run output directory (default runs/{env}__{exp}__{seed}__{ts})"""

    # Isolated Research Knobs
    critic_arch: Literal["legacy_elu", "ln_elu", "ln_situglu"] = "legacy_elu"
    """Twin-Q critic architecture: legacy_elu | ln_elu | ln_situglu"""
    traj_max_backup: bool = False
    """Wall B1: Smoothed Conservative Trajectory-Max Bellman backup"""
    nonlocal_pull: bool = False
    """Wall B2: Dimensionless LCB-gated exponential non-local replay pull"""
    beta_awr: float = 0.25
    """non-local exponential temperature in tau_a units"""
    lambda_nl: float = 0.5
    """non-local pull weight in tau_a units"""
    w_max: float = 15.0
    """cap on exponential non-local pull weight"""
    tau_a_ema: float = 0.01
    """EMA decay for action-sensitivity scale tau_a"""

    # Architecture (strictly 1 SiTU-GLU + ProjectedBox actor, 1 Twin-Q SALE critic)
    obs_lift: Literal["none", "perdim_fourier"] = "none"
    """optional privilege-free periodic lift appending [sin(x_raw), cos(x_raw)]"""
    actor_hidden_dim: int = 64
    """SiTU-GLU actor trunk width H"""
    readout_init_gain: float = 0.01
    """orthogonal gain for actor readout W3"""
    zs_dim: int = 256
    """SALE embedding dimensionality"""
    critic_hidden_dim: int = 256
    """SALE and Twin-Q hidden layer width H"""
    critic_situglu_dim: int = 160
    """SiTU-GLU gated width M for ln_situglu critic"""

    # Off-policy TD7 SALE + LAP Replay
    buffer_size: int = 1_000_000
    """GPU LAP replay capacity"""
    batch_size: int = 256
    """minibatch size per gradient step"""
    learning_starts: int = 25_000
    """recorded transitions of uniform random exploration before training starts"""
    critic_updates_per_rollout: int = 512
    """critic + encoder updates per rollout (UTD = 0.25 at 2048 steps/rollout)"""
    policy_freq: int = 2
    """delayed actor update frequency"""
    target_update_rate: int = 256
    """hard target / fixed-encoder update interval in critic steps"""
    gamma: float = 0.99
    """critic return discount factor"""
    target_policy_noise: float = 0.2
    """TD7 target policy smoothing noise std"""
    noise_clip: float = 0.5
    """TD7 target policy smoothing clip"""
    lap_alpha: float = 0.4
    """LAP priority exponent"""
    min_priority: float = 1.0
    """LAP minimum priority and Huber loss threshold"""
    exploration_noise: float = 0.1
    """Gaussian rollout action noise std"""
    encoder_lr: float = 3e-4
    """SALE encoder Adam learning rate"""
    critic_lr: float = 3e-4
    """Twin-Q critic Adam learning rate"""
    actor_lr: float = 3e-4
    """actor Adam learning rate"""
    actor_grad_clip: float = 10.0
    """actor grad norm clip (0 disables)"""

    # Execution, Evaluation, Diagnostics & Checkpointing
    compile: bool = True
    """compile hot losses/precomputes with torch.compile before CUDA graph capture"""
    compile_mode: str = "default"
    """CLI compatibility flag (compile uses fullgraph=True, triton.cudagraphs=False)"""
    graph_block_size: int = 16
    """number of critic steps captured into one CUDA graph replay"""
    use_cuda_graphs: bool = True
    """capture training steps into CUDA graphs"""
    eval_freq: int = 100_000
    """deterministic evaluation interval in env steps (0 disables)"""
    eval_eps: int = 10
    """episodes per deterministic evaluation"""
    diag_interval_rollouts: int = 50
    """critic health diagnostics logging cadence in rollouts"""
    log_interval_rollouts: int = 10
    """scalar training log cadence in rollouts"""
    save_model: bool = True
    """save periodic and final checkpoints"""
    checkpoint_interval: int = 2_000_000
    """periodic checkpoint interval in env steps (0 = final/signal only)"""


# ---------------------------------------------------------------------------
# LayerNorm-Stabilized Twin-Q Critics & Activation Health Diagnostics
# ---------------------------------------------------------------------------


class EnsembleLayerNorm(nn.Module):
    """Per-member LayerNorm over last dim for packed [K, B, D] Twin-Q tensors."""

    def __init__(self, members: int, dim: int, eps: float = 1e-5):
        super().__init__()
        self.members = int(members)
        self.dim = int(dim)
        self.eps = float(eps)
        self.weight = nn.Parameter(torch.ones(members, 1, dim))
        self.bias = nn.Parameter(torch.zeros(members, 1, dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.layer_norm(x, (self.dim,), eps=self.eps) * self.weight + self.bias

    def forward_detached(self, x: torch.Tensor) -> torch.Tensor:
        return F.layer_norm(x, (self.dim,), eps=self.eps) * self.weight.detach() + self.bias.detach()


def _elu_grad_mag(pre: torch.Tensor) -> torch.Tensor:
    return torch.where(pre >= 0.0, torch.ones_like(pre), torch.exp(pre.clamp_max(0.0)))


def _situglu_grad_mag(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    tg = torch.tanh(gate * 0.25)
    tu = torch.tanh(up * 0.04)
    sig = torch.sigmoid(gate)
    cg = 4.0 * tg
    cu = 25.0 * tu
    dg = ((1.0 - tg * tg) * sig + cg * sig * (1.0 - sig)) * cu
    du = (cg * sig) * (1.0 - tu * tu)
    return torch.hypot(dg, du)


def _baddbmm_detached(layer: EnsembleLinear, x: torch.Tensor) -> torch.Tensor:
    return torch.baddbmm(layer.bias.detach(), x, layer.weight.detach())


class LNEluTwinQCritic(nn.Module):
    """LayerNorm-stabilized Twin-Q critic: q0->LN, q1->LN->ELU, q2->LN->ELU, q3."""

    def __init__(self, obs_dim: int, act_dim: int, zs_dim: int = 256, hdim: int = 256):
        super().__init__()
        self.obs_dim = int(obs_dim)
        self.act_dim = int(act_dim)
        self.zs_dim = int(zs_dim)
        self.hdim = int(hdim)
        self.q0 = EnsembleLinear(2, obs_dim + act_dim, hdim)
        self.ln0 = EnsembleLayerNorm(2, hdim)
        self.q1 = EnsembleLinear(2, 2 * zs_dim + hdim, hdim)
        self.ln1 = EnsembleLayerNorm(2, hdim)
        self.q2 = EnsembleLinear(2, hdim, hdim)
        self.ln2 = EnsembleLayerNorm(2, hdim)
        self.q3 = EnsembleLinear(2, hdim, 1)

    def forward(self, x: torch.Tensor, a: torch.Tensor, zsa: torch.Tensor, zs: torch.Tensor) -> torch.Tensor:
        batch = x.shape[0]
        sa = torch.cat([x, a], dim=-1).unsqueeze(0).expand(2, batch, -1)
        h = self.ln0(self.q0(sa))
        emb = torch.cat([zsa, zs], dim=-1).unsqueeze(0).expand(2, batch, -1)
        h = F.elu(self.ln1(self.q1(torch.cat([h, emb], dim=-1))))
        h = F.elu(self.ln2(self.q2(h)))
        return self.q3(h).squeeze(-1).transpose(0, 1)

    def forward_detached_weights(
        self, x: torch.Tensor, a: torch.Tensor, zsa: torch.Tensor, zs: torch.Tensor
    ) -> torch.Tensor:
        batch = x.shape[0]
        sa = torch.cat([x, a], dim=-1).unsqueeze(0).expand(2, batch, -1)
        h = self.ln0.forward_detached(_baddbmm_detached(self.q0, sa))
        emb = torch.cat([zsa, zs], dim=-1).unsqueeze(0).expand(2, batch, -1)
        h = F.elu(self.ln1.forward_detached(_baddbmm_detached(self.q1, torch.cat([h, emb], dim=-1))))
        h = F.elu(self.ln2.forward_detached(_baddbmm_detached(self.q2, h)))
        return _baddbmm_detached(self.q3, h).squeeze(-1).transpose(0, 1)


class LNSiTUGLUTwinQCritic(nn.Module):
    """LayerNorm-sandwiched SiTU-GLU Twin-Q critic (M=160, orthogonal init)."""

    def __init__(self, obs_dim: int, act_dim: int, zs_dim: int = 256, hdim: int = 256, m_dim: int = 160):
        super().__init__()
        self.obs_dim = int(obs_dim)
        self.act_dim = int(act_dim)
        self.zs_dim = int(zs_dim)
        self.hdim = int(hdim)
        self.m_dim = int(m_dim)
        self.q0 = EnsembleLinear(2, obs_dim + act_dim, hdim)
        self.ln0 = EnsembleLayerNorm(2, hdim)
        self.q1 = EnsembleLinear(2, 2 * zs_dim + hdim, 2 * m_dim)
        self.ln1 = EnsembleLayerNorm(2, 2 * m_dim)
        self.q2 = EnsembleLinear(2, m_dim, 2 * m_dim)
        self.ln2 = EnsembleLayerNorm(2, 2 * m_dim)
        self.q3 = EnsembleLinear(2, m_dim, 1)

        # Orthogonal init: q1 gain=sqrt(2), q2 gain=sqrt(2/SITU_GLU_MEAN_SQUARE), q3 uniform(-1/sqrt(M), 1/sqrt(M))
        with torch.no_grad():
            g1 = math.sqrt(2.0)
            g2 = math.sqrt(2.0 / SITU_GLU_MEAN_SQUARE)
            b3 = 1.0 / math.sqrt(self.m_dim)
            for k in range(2):
                nn.init.orthogonal_(self.q1.weight[k], gain=g1)
                self.q1.bias[k].zero_()
                nn.init.orthogonal_(self.q2.weight[k], gain=g2)
                self.q2.bias[k].zero_()
                self.q3.weight[k].uniform_(-b3, b3)
                self.q3.bias[k].uniform_(-b3, b3)

    def forward(self, x: torch.Tensor, a: torch.Tensor, zsa: torch.Tensor, zs: torch.Tensor) -> torch.Tensor:
        batch = x.shape[0]
        sa = torch.cat([x, a], dim=-1).unsqueeze(0).expand(2, batch, -1)
        h = self.ln0(self.q0(sa))
        emb = torch.cat([zsa, zs], dim=-1).unsqueeze(0).expand(2, batch, -1)
        g1, u1 = self.ln1(self.q1(torch.cat([h, emb], dim=-1))).chunk(2, dim=-1)
        h = situ_glu(g1, u1)
        g2, u2 = self.ln2(self.q2(h)).chunk(2, dim=-1)
        h = situ_glu(g2, u2)
        return self.q3(h).squeeze(-1).transpose(0, 1)

    def forward_detached_weights(
        self, x: torch.Tensor, a: torch.Tensor, zsa: torch.Tensor, zs: torch.Tensor
    ) -> torch.Tensor:
        batch = x.shape[0]
        sa = torch.cat([x, a], dim=-1).unsqueeze(0).expand(2, batch, -1)
        h = self.ln0.forward_detached(_baddbmm_detached(self.q0, sa))
        emb = torch.cat([zsa, zs], dim=-1).unsqueeze(0).expand(2, batch, -1)
        g1, u1 = self.ln1.forward_detached(_baddbmm_detached(self.q1, torch.cat([h, emb], dim=-1))).chunk(2, dim=-1)
        h = situ_glu(g1, u1)
        g2, u2 = self.ln2.forward_detached(_baddbmm_detached(self.q2, h)).chunk(2, dim=-1)
        h = situ_glu(g2, u2)
        return _baddbmm_detached(self.q3, h).squeeze(-1).transpose(0, 1)


@torch.no_grad()
def inspect_critic_health(
    critic: nn.Module,
    x: torch.Tensor,
    a: torch.Tensor,
    zsa: torch.Tensor,
    zs: torch.Tensor,
) -> dict[str, torch.Tensor]:
    """Compute honest dead-unit fractions, h2 effective rank (participation ratio), and Q stats."""
    batch = x.shape[0]
    sa = torch.cat([x, a], dim=-1).unsqueeze(0).expand(2, batch, -1)
    emb = torch.cat([zsa, zs], dim=-1).unsqueeze(0).expand(2, batch, -1)

    if isinstance(critic, LNSiTUGLUTwinQCritic):
        h0 = critic.ln0(critic.q0(sa))
        pre1 = critic.ln1(critic.q1(torch.cat([h0, emb], dim=-1)))
        g1, u1 = pre1.chunk(2, dim=-1)
        d1 = _situglu_grad_mag(g1, u1)
        h1 = situ_glu(g1, u1)
        pre2 = critic.ln2(critic.q2(h1))
        g2, u2 = pre2.chunk(2, dim=-1)
        d2 = _situglu_grad_mag(g2, u2)
        h2 = situ_glu(g2, u2)
        q = critic.q3(h2).squeeze(-1).transpose(0, 1)
    elif isinstance(critic, LNEluTwinQCritic):
        h0 = critic.ln0(critic.q0(sa))
        pre1 = critic.ln1(critic.q1(torch.cat([h0, emb], dim=-1)))
        d1 = _elu_grad_mag(pre1)
        h1 = F.elu(pre1)
        pre2 = critic.ln2(critic.q2(h1))
        d2 = _elu_grad_mag(pre2)
        h2 = F.elu(pre2)
        q = critic.q3(h2).squeeze(-1).transpose(0, 1)
    else:
        h0 = avg_l1_norm(critic.q0(sa))
        pre1 = critic.q1(torch.cat([h0, emb], dim=-1))
        d1 = _elu_grad_mag(pre1)
        h1 = F.elu(pre1)
        pre2 = critic.q2(h1)
        d2 = _elu_grad_mag(pre2)
        h2 = F.elu(pre2)
        q = critic.q3(h2).squeeze(-1).transpose(0, 1)

    dead_q1 = (d1 < 1e-3).float().mean()
    dead_q2 = (d2 < 1e-3).float().mean()

    ranks = []
    for k in range(2):
        hc = h2[k] - h2[k].mean(dim=0, keepdim=True)
        lam = torch.linalg.svdvals(hc).square()
        ranks.append(lam.sum().square() / lam.square().sum().clamp_min(1e-12))
    h2_eff_rank = 0.5 * (ranks[0] + ranks[1])

    return {
        "critic/dead_q1_frac": dead_q1,
        "critic/dead_q2_frac": dead_q2,
        "critic/h2_eff_rank": h2_eff_rank,
        "critic/q_disagreement": (q[:, 0] - q[:, 1]).abs().mean(),
        "critic/h2_norm": h2.norm(dim=-1).mean(),
    }


# ---------------------------------------------------------------------------
# GPU LAP Replay Buffer with Trajectory Next-Action Storage (Wall B1)
# ---------------------------------------------------------------------------


@torch.no_grad()
def compute_rollout_next_actions(
    actions: torch.Tensor,
    terminations: torch.Tensor,
    truncations: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute (next_actions, has_next_action) for a (T, E, A) rollout.

    has_next_action[t, e] = 1 iff t < T - 1 and not (terminations[t, e] or truncations[t, e]);
    strictly 0 at episode terminals, truncations, and rollout boundary T - 1.
    """
    t_len, n_envs, act_dim = actions.shape
    next_actions = torch.zeros_like(actions)
    has_next = torch.zeros((t_len, n_envs), dtype=torch.float32, device=actions.device)
    if t_len > 1:
        done = (terminations[:-1] > 0.5) | (truncations[:-1] > 0.5)
        valid = ~done
        has_next[:-1] = valid.float()
        next_actions[:-1] = torch.where(valid.unsqueeze(-1), actions[1:], next_actions[:-1])
    return next_actions, has_next


class TrajectoryLAPReplayBuffer:
    """GPU LAP replay storing [s, a, s', r, not_done, a'_next, has_next_action]."""

    def __init__(self, capacity: int, raw_obs_dim: int, act_dim: int, device: torch.device):
        self.capacity = int(capacity)
        self.raw_obs_dim = int(raw_obs_dim)
        self.act_dim = int(act_dim)
        self.device = device
        self.row_dim = 2 * self.raw_obs_dim + 2 * self.act_dim + 3
        self.storage = torch.zeros(self.capacity, self.row_dim, dtype=torch.float32, device=device)
        self.priority = torch.zeros(self.capacity, dtype=torch.float32, device=device)
        self.last = torch.zeros(1, dtype=torch.long, device=device)
        self.max_priority = torch.ones((), dtype=torch.float32, device=device)
        self.ptr = 0
        self.size = 0

    @torch.no_grad()
    def add_batch(
        self,
        s_raw: torch.Tensor,
        actions: torch.Tensor,
        s_next_raw: torch.Tensor,
        rewards: torch.Tensor,
        terminations: torch.Tensor,
        next_actions: torch.Tensor | None = None,
        has_next_action: torch.Tensor | None = None,
    ) -> None:
        n = s_raw.shape[0]
        if n == 0:
            return
        if next_actions is None:
            next_actions = torch.zeros_like(actions)
        if has_next_action is None:
            has_next_action = torch.zeros(n, dtype=torch.float32, device=self.device)
        idx = (self.ptr + torch.arange(n, device=self.device)) % self.capacity
        rows = torch.cat(
            [
                s_raw,
                actions,
                s_next_raw,
                rewards.unsqueeze(-1),
                (1.0 - terminations).unsqueeze(-1),
                next_actions,
                has_next_action.unsqueeze(-1),
            ],
            dim=-1,
        )
        self.storage.index_copy_(0, idx, rows)
        self.priority.index_put_((idx,), self.max_priority.expand(n))
        self.ptr = (self.ptr + n) % self.capacity
        self.size = min(self.size + n, self.capacity)
        self.last.fill_(self.size - 1)

    def sample_graph_safe(self, batch_size: int) -> tuple[torch.Tensor, torch.Tensor]:
        csum = torch.cumsum(self.priority, dim=0)
        total = csum.gather(0, self.last)
        draws = torch.rand(batch_size, device=self.device) * total
        ind = torch.minimum(torch.searchsorted(csum, draws), self.last)
        return ind, self.storage.index_select(0, ind)

    def split(
        self, batch: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        s = self.raw_obs_dim
        a = self.act_dim
        i1 = s
        i2 = s + a
        i3 = 2 * s + a
        return (
            batch[:, :i1],
            batch[:, i1:i2],
            batch[:, i2:i3],
            batch[:, i3 : i3 + 1],
            batch[:, i3 + 1 : i3 + 2],
            batch[:, i3 + 2 : i3 + 2 + a],
            batch[:, i3 + 2 + a : i3 + 3 + a],
        )


# ---------------------------------------------------------------------------
# Wall B2: Dimensionless LCB-Gated Exponential Non-Local Pull (Single Source)
# ---------------------------------------------------------------------------


def compute_nonlocal_pull_terms(
    q_min_rep: torch.Tensor,
    q_bar_0: torch.Tensor,
    a_0: torch.Tensor,
    a_rep: torch.Tensor,
    da_q: torch.Tensor,
    tau_a_prev: torch.Tensor,
    *,
    beta_awr: float,
    lambda_nl: float,
    w_max: float,
    tau_a_ema: float = 0.01,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute non-local pull gradient contribution da_nl and telemetry.

    Inputs:
        q_min_rep: [B] detached min(Q1, Q2)(s, a_rep)
        q_bar_0:   [B] detached mean(Q1, Q2)(s, a_0)
        a_0:       [B, A] current actor actions (detached)
        a_rep:     [B, A] replay actions
        da_q:      [B, A] d(-Q_bar.mean()) / da_0 = -(1/B) * grad_a Q_bar(s, a_0)
        tau_a_prev: scalar tensor (<= 0.0 signals first-batch initialization)

    Returns:
        (da_nl, new_tau_a, loss_nl, jump_frac, w_mean, grad_ratio)
    """
    b, act_dim = a_0.shape
    grad_a_q = -float(b) * da_q
    # Rotation-invariant RMS action sensitivity of Q_bar: sqrt(mean_b ||grad_a Q_bar(s_b, a_0)||_2^2)
    batch_tau = grad_a_q.square().sum(dim=-1).mean().clamp_min(1e-12).sqrt()
    new_tau = torch.where(
        tau_a_prev <= 0.0,
        batch_tau,
        (1.0 - tau_a_ema) * tau_a_prev + tau_a_ema * batch_tau,
    ).clamp_min(1e-3)

    a_nl = q_min_rep - q_bar_0
    adv_hat = F.relu(a_nl) / new_tau
    w_nl = (torch.exp((adv_hat / beta_awr).clamp_max(4.0)) - 1.0).clamp_max(w_max)

    diff = a_0 - a_rep
    loss_nl = new_tau * lambda_nl * (w_nl * 0.5 * diff.square().mean(dim=-1)).mean()
    da_nl = (new_tau * lambda_nl / float(b * act_dim)) * w_nl.unsqueeze(-1) * diff

    jump_frac = (a_nl > 0.0).float().mean()
    w_mean = w_nl.mean()
    grad_ratio = da_nl.norm() / da_q.norm().clamp_min(1e-12)
    return da_nl, new_tau, loss_nl, jump_frac, w_mean, grad_ratio


# ---------------------------------------------------------------------------
# Hybrid CUDA Graph Capture (Triton Flat States + PyTorch Fused Optimizers)
# ---------------------------------------------------------------------------


def _capture_hybrid_graphs(step_fns, custom_state_objs, torch_optimizers, state_tensors, warmup: int = 3):
    """Warm up, restore custom + PyTorch optimizer states, tensors, and RNG, then capture graphs."""
    configure_compile_cache()
    for opt in torch_optimizers:
        for group in opt.param_groups:
            if not group.get("fused", False):
                raise ValueError("PyTorch optimizers must use fused=True for CUDA graph capture")
            group["capturable"] = True

    torch_params = list({id(p): p for o in torch_optimizers for g in o.param_groups for p in g["params"]}.values())
    all_tensors = list({id(t): t for t in [*torch_params, *state_tensors]}.values())
    device = all_tensors[0].device

    obj_snaps = [o.snapshot_state() for o in custom_state_objs]
    tensor_snaps = [t.detach().clone() for t in all_tensors]
    opt_snaps = [
        {p: {k: v.clone() for k, v in s.items() if isinstance(v, torch.Tensor)} for p, s in o.state.items()}
        for o in torch_optimizers
    ]
    rng = torch.cuda.get_rng_state(device)
    caller = torch.cuda.current_stream(device)
    stream = torch.cuda.Stream(device=device)
    stream.wait_stream(caller)
    graphs = []
    try:
        with torch.cuda.stream(stream):
            for _ in range(warmup):
                for fn in step_fns:
                    fn()
            for p in torch_params:
                if p.grad is not None:
                    p.grad = p.grad.detach().clone()
        stream.synchronize()
        with torch.no_grad():
            for o, snap in zip(custom_state_objs, obj_snaps):
                o.restore_state(snap)
            for t, snap in zip(all_tensors, tensor_snaps):
                t.copy_(snap)
            for opt, saved in zip(torch_optimizers, opt_snaps):
                for p, state in opt.state.items():
                    prev = saved.get(p, {})
                    for k, v in state.items():
                        if isinstance(v, torch.Tensor):
                            v.copy_(prev[k]) if k in prev else v.zero_()
        torch.cuda.set_rng_state(rng, device)
        stream.synchronize()
        for fn in step_fns:
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, stream=stream):
                fn()
            graphs.append(g)
    finally:
        stream.synchronize()
        caller.wait_stream(stream)
    return graphs


# ---------------------------------------------------------------------------
# TD7 Clean Agent
# ---------------------------------------------------------------------------


def _build_critic(args: Args, obs_dim: int, act_dim: int, device: torch.device) -> nn.Module:
    if args.critic_arch == "legacy_elu":
        return TwinQCritic(obs_dim, act_dim, args.zs_dim, args.critic_hidden_dim).to(device)
    if args.critic_arch == "ln_elu":
        return LNEluTwinQCritic(obs_dim, act_dim, args.zs_dim, args.critic_hidden_dim).to(device)
    if args.critic_arch == "ln_situglu":
        return LNSiTUGLUTwinQCritic(
            obs_dim, act_dim, args.zs_dim, args.critic_hidden_dim, args.critic_situglu_dim
        ).to(device)
    raise ValueError(f"unknown critic_arch: {args.critic_arch!r}")


class TD7CleanAgent:
    """Clean single-actor TD7 SALE agent with isolated critic arch & B1/B2 basin-leaping flags."""

    def __init__(self, raw_obs_dim: int, act_dim: int, args: Args, device: torch.device):
        self.args = args
        self.device = device
        self.raw_obs_dim = int(raw_obs_dim)
        self.obs_dim = lifted_obs_dim(self.raw_obs_dim, args.obs_lift)
        self.act_dim = int(act_dim)

        # Single SiTU-GLU + ProjectedBoxClamp actor
        self.layout = SiTUGLUActorLayout(self.obs_dim, self.act_dim, args.actor_hidden_dim)
        self.mu = nn.Parameter(self.layout.init_single(device, readout_gain=args.readout_init_gain))
        self.actor_target_w = self.mu.detach().clone()

        # SALE encoder (identical across all 3 critic architectures) + Twin-Q critic
        self.encoder = SALEEncoder(self.obs_dim, self.act_dim, args.zs_dim, args.critic_hidden_dim).to(device)
        self.fixed_encoder = SALEEncoder(self.obs_dim, self.act_dim, args.zs_dim, args.critic_hidden_dim).to(device)
        self.fixed_encoder_target = SALEEncoder(self.obs_dim, self.act_dim, args.zs_dim, args.critic_hidden_dim).to(device)
        self.critic = _build_critic(args, self.obs_dim, self.act_dim, device)
        self.critic_target = _build_critic(args, self.obs_dim, self.act_dim, device)

        for tgt, src in (
            (self.fixed_encoder, self.encoder),
            (self.fixed_encoder_target, self.encoder),
            (self.critic_target, self.critic),
        ):
            tgt.load_state_dict(src.state_dict())
            tgt.requires_grad_(False)

        self._hard_updates = [
            (list(self.critic_target.parameters()), list(self.critic.parameters())),
            (list(self.fixed_encoder_target.parameters()), list(self.fixed_encoder.parameters())),
            (list(self.fixed_encoder.parameters()), list(self.encoder.parameters())),
        ]

        # Replay buffer & device normalization buffers
        self.replay = TrajectoryLAPReplayBuffer(args.buffer_size, self.raw_obs_dim, self.act_dim, device)
        f32 = dict(device=device, dtype=torch.float32)
        self.obs_mean = torch.zeros(self.raw_obs_dim, **f32)
        self.obs_inv_std = torch.ones(self.raw_obs_dim, **f32)

        # TD7 value bounds & non-local pull action-sensitivity EMA
        self.running_max = torch.full((), -1e8, **f32)
        self.running_min = torch.full((), 1e8, **f32)
        self.max_target = torch.zeros((), **f32)
        self.min_target = torch.zeros((), **f32)
        self.tau_a = torch.zeros((), **f32)

        # Slots 0..7 match v2_fast kernel slots (5 & 7 reserved/zeroed by imported kernels); 8..11 = leap
        self.metrics = torch.zeros(12, **f32)
        self.training_steps = 0

        self.graph_block_size = max(1, int(args.graph_block_size))
        if self.graph_block_size % args.policy_freq != 0:
            raise ValueError(
                f"graph_block_size ({self.graph_block_size}) must be a multiple of policy_freq ({args.policy_freq})"
            )

        self.use_triton_encoder = (
            device.type == "cuda"
            and args.zs_dim == 256
            and args.critic_hidden_dim == 256
            and args.batch_size >= 16
            and args.batch_size % 16 == 0
        )
        self.use_triton_critic = (
            self.use_triton_encoder
            and args.critic_arch == "legacy_elu"
            and args.actor_hidden_dim <= 256
        )

        if args.compile:
            torch._dynamo.config.cache_size_limit = max(torch._dynamo.config.cache_size_limit, 64)
            torch._dynamo.config.recompile_limit = max(torch._dynamo.config.recompile_limit, 64)

            def maybe_compile(fn):
                return torch.compile(fn, fullgraph=True, dynamic=False, options={"triton.cudagraphs": False})
        else:
            def maybe_compile(fn):
                return fn

        self._prefit_ev_compiled = maybe_compile(self._compute_prefit_ev_fn)
        self._init_engine(maybe_compile)

    # ---- Engine Setup -----------------------------------------------------

    def _init_engine(self, maybe_compile) -> None:
        args, device = self.args, self.device
        B, S, A = args.batch_size, self.obs_dim, self.act_dim
        SA = S + A
        L = self.layout
        H, M_B = L.hidden_dim, L.branch_hidden
        bf = dict(device=device, dtype=torch.float16)
        f32 = dict(device=device, dtype=torch.float32)

        self._B = B
        self._DW_K = 64 if B % 64 == 0 else (32 if B % 32 == 0 else 16)
        self._S_PAD = _next_pow2_min(S, 16)
        self._SA_PAD = _next_pow2_min(SA, 16)
        self._A_PAD = _next_pow2_min(A, 16)
        self._H_PAD = _next_pow2_min(H, 16)
        self._M_PAD = _next_pow2_min(M_B, 16)
        self._SA_EMB_DIM = SA + 512
        self._OANO_DIM = 2 * S + A
        self._ZSA_IN_DIM = 256 + A

        self._enc_stream = torch.cuda.Stream(device=device, priority=-1)
        self._enc_fork_evt = torch.cuda.Event()
        self._enc_join_evt = torch.cuda.Event()

        custom_objs = []
        torch_opts = []

        # 1. SALE Encoder (fast FP16 Triton across ALL 3 critic architectures when dims=256)
        if self.use_triton_encoder:
            self.encoder_opt = FlatMasterShadowState(self.encoder, lr=args.encoder_lr)
            custom_objs.append(self.encoder_opt)
            self._e_obs = torch.zeros(B, S, **bf)
            self._e_p1 = torch.zeros(B, 256, **bf)
            self._e_h1 = torch.zeros(2 * B, 256, **bf)
            self._e_p2 = torch.zeros(B, 256, **bf)
            self._e_h2 = torch.zeros(2 * B, 256, **bf)
            self._e_p3 = torch.zeros(B, 256, **f32)
            self._e_dinv = torch.zeros(B, **f32)
            self._e_zso = torch.zeros(B, 256, **bf)
            self._e_zain = torch.zeros(B, self._ZSA_IN_DIM, **bf)
            self._e_zsn = torch.zeros(B, 256, **f32)
            self._e_zp1 = torch.zeros(B, 256, **bf)
            self._e_zh1 = torch.zeros(B, 256, **bf)
            self._e_zp2 = torch.zeros(B, 256, **bf)
            self._e_zh2 = torch.zeros(B, 256, **bf)
            self._e_dpred = torch.zeros(B, 256, **bf)
            self._e_dzp2 = torch.zeros(B, 256, **bf)
            self._e_dzp1 = torch.zeros(B, 256, **bf)
            self._e_dp3 = torch.zeros(B, 256, **bf)
            self._e_dp2 = torch.zeros(B, 256, **bf)
            self._e_dp1 = torch.zeros(B, 256, **bf)
        else:
            self.encoder_opt = None
            self.encoder_optimizer = torch.optim.Adam(self.encoder.parameters(), lr=args.encoder_lr, fused=True)
            torch_opts.append(self.encoder_optimizer)
            self._encoder_loss_compiled = maybe_compile(self._encoder_loss_fn)

        # 2. Critic + Actor engine
        if self.use_triton_critic:
            self.critic_opt = FlatMasterShadowState(self.critic, lr=args.critic_lr)
            self.actor_opt = FlatFP32ActorAdamState([self.mu], lr=args.actor_lr)
            custom_objs.extend([self.critic_opt, self.actor_opt])

            self._fenc_zsa1w_bf = torch.empty_like(self.fixed_encoder.zsa1.weight, dtype=torch.float16)
            self._fenc_zsa2w_bf = torch.empty_like(self.fixed_encoder.zsa2.weight, dtype=torch.float16)
            self._fenc_zsa2b_bf = torch.empty_like(self.fixed_encoder.zsa2.bias, dtype=torch.float16)
            self._fenc_zsa3w_bf = torch.empty_like(self.fixed_encoder.zsa3.weight, dtype=torch.float16)
            self._fenc_zsa3b_bf = torch.empty_like(self.fixed_encoder.zsa3.bias, dtype=torch.float16)
            self._sync_fixed_encoder_shadows()

            # Critic scratch
            self._c_sa = torch.zeros(B, SA, **bf)
            self._c_p0 = torch.zeros(2, B, 256, **f32)
            self._c_d0i = torch.zeros(2, B, **f32)
            self._c_h0 = torch.zeros(2, B, 256, **bf)
            self._c_in1 = torch.zeros(2, B, 768, **bf)
            self._c_p1 = torch.zeros(2, B, 256, **bf)
            self._c_h1 = torch.zeros(2, B, 256, **bf)
            self._c_p2 = torch.zeros(2, B, 256, **bf)
            self._c_h2 = torch.zeros(2, B, 256, **bf)
            self._c_dpred = torch.zeros(2, B, **f32)
            self._c_td = torch.zeros(B, 2, **f32)
            self._c_pred = torch.zeros(B, 2, **f32)
            self._c_dp2 = torch.zeros(2, B, 256, **bf)
            self._c_dp1 = torch.zeros(2, B, 256, **bf)
            self._c_dp0 = torch.zeros(2, B, 256, **bf)

            # Actor Half-B & Half-A scratch (K=1 single actor)
            self._ab_q0x = torch.zeros(2, B, 256, **f32)
            self._ab_q1zs = torch.zeros(2, B, 256, **f32)
            self._ab_zp1 = torch.zeros(B, 256, **bf)
            self._ab_zh1 = torch.zeros(B, 256, **bf)
            self._ab_zp2 = torch.zeros(B, 256, **bf)
            self._ab_zh2 = torch.zeros(B, 256, **bf)
            self._ab_zsa = torch.zeros(B, 256, **bf)
            self._ab_p0 = torch.zeros(2, B, 256, **f32)
            self._ab_d0i = torch.zeros(2, B, **f32)
            self._ab_h0 = torch.zeros(2, B, 256, **bf)
            self._ab_p1 = torch.zeros(2, B, 256, **bf)
            self._ab_h1 = torch.zeros(2, B, 256, **bf)
            self._ab_p2 = torch.zeros(2, B, 256, **bf)
            self._ab_h2 = torch.zeros(2, B, 256, **bf)
            self._ab_q = torch.zeros(B, 2, **f32)
            self._ab_q_rep = torch.zeros(B, 2, **f32)
            self._ab_dq = torch.zeros(B, 2, **f32)
            self._ab_dp2 = torch.zeros(2, B, 256, **bf)
            self._ab_dp1 = torch.zeros(2, B, 256, **bf)
            self._ab_dp0 = torch.zeros(2, B, 256, **bf)
            self._ab_dzsa = torch.zeros(2, B, 256, **bf)
            self._ab_daq = torch.zeros(2, B, A, **f32)
            self._ab_dzp2 = torch.zeros(B, 256, **bf)
            self._ab_dzp1 = torch.zeros(B, 256, **bf)
            self._ab_da_all = torch.zeros(B, A, **f32)

            self._aa_g1 = torch.zeros(B, M_B, **f32)
            self._aa_u1 = torch.zeros(B, M_B, **f32)
            self._aa_a1 = torch.zeros(B, M_B, **f32)
            self._aa_h1 = torch.zeros(B, H, **f32)
            self._aa_g2 = torch.zeros(B, M_B, **f32)
            self._aa_u2 = torch.zeros(B, M_B, **f32)
            self._aa_a2 = torch.zeros(B, M_B, **f32)
            self._aa_h2 = torch.zeros(B, H, **f32)
            self._aa_u = torch.zeros(B, A, **f32)
            self._aa_a = torch.zeros(B, A, **f32)
            self._aa_du = torch.zeros(B, A, **f32)
            self._aa_dh2 = torch.zeros(B, H, **f32)
            self._aa_dg2 = torch.zeros(B, M_B, **f32)
            self._aa_du2 = torch.zeros(B, M_B, **f32)
            self._aa_dh1 = torch.zeros(B, H, **f32)
            self._aa_dg1 = torch.zeros(B, M_B, **f32)
            self._aa_du1 = torch.zeros(B, M_B, **f32)
            self._act_sqnorm = torch.zeros(1, **f32)
            self._dummy_f32 = torch.zeros(1, **f32)
            self._dummy_f16 = torch.zeros(1, **bf)

            self._precompute_single = maybe_compile(self._precompute_triton_fn)
            self._precompute_block = maybe_compile(self._precompute_triton_fn)
            if args.nonlocal_pull:
                self._nl_triton_compiled = maybe_compile(self._nl_triton_math_fn)
        else:
            self.critic_opt = None
            self.actor_opt = None
            self.critic_optimizer = torch.optim.Adam(self.critic.parameters(), lr=args.critic_lr, fused=True)
            self.actor_optimizer = torch.optim.Adam([self.mu], lr=args.actor_lr, fused=True)
            torch_opts.extend([self.critic_optimizer, self.actor_optimizer])

            self._precompute_single = maybe_compile(self._precompute_pt_fn)
            self._precompute_block = maybe_compile(self._precompute_pt_fn)
            self._critic_loss_compiled = maybe_compile(self._critic_online_loss_fn)
            if args.nonlocal_pull:
                self._actor_fwd_compiled = maybe_compile(self._actor_fwd_fn)
                self._actor_q_only_compiled = maybe_compile(self._actor_q_only_fn)
                self._nl_pt_compiled = maybe_compile(self._nl_pt_combine_fn)
            else:
                self._actor_loss_plain_compiled = maybe_compile(self._actor_loss_plain_fn)

        self._step_critic = self._make_single_step(update_actor=False)
        self._step_both = self._make_single_step(update_actor=True)
        self._step_block = self._make_block_step(self.graph_block_size)

        state_tensors = [
            self.replay.priority,
            self.replay.max_priority,
            self.running_max,
            self.running_min,
            self.tau_a,
            self.metrics,
        ]
        if args.use_cuda_graphs:
            step_fns = [self._step_critic, self._step_both]
            if self.graph_block_size > 1:
                step_fns.append(self._step_block)
            self._graphs = _capture_hybrid_graphs(step_fns, custom_objs, torch_opts, state_tensors, warmup=3)
            self._replay_window = ReplayWindow(depth=2) if torch.version.hip else None
        else:
            self._graphs = None
            self._replay_window = None

    @torch.no_grad()
    def _sync_fixed_encoder_shadows(self) -> None:
        fe = self.fixed_encoder
        self._fenc_zsa1w_bf.copy_(fe.zsa1.weight.clamp(-65000.0, 65000.0).half())
        self._fenc_zsa2w_bf.copy_(fe.zsa2.weight.clamp(-65000.0, 65000.0).half())
        self._fenc_zsa2b_bf.copy_(fe.zsa2.bias.clamp(-65000.0, 65000.0).half())
        self._fenc_zsa3w_bf.copy_(fe.zsa3.weight.clamp(-65000.0, 65000.0).half())
        self._fenc_zsa3b_bf.copy_(fe.zsa3.bias.clamp(-65000.0, 65000.0).half())

    @torch.no_grad()
    def sync_all_shadows(self) -> None:
        if self.use_triton_encoder:
            self.encoder_opt.sync_shadow_from_master()
        if self.use_triton_critic:
            self.critic_opt.sync_shadow_from_master()
            self._sync_fixed_encoder_shadows()

    # ---- Target Precompute (supports Wall B1 traj_max_backup cleanly) -----

    def _eval_target_critic_legacy(
        self, x_next: torch.Tensor, act_next: torch.Tensor, ft_zs: torch.Tensor
    ) -> torch.Tensor:
        with torch.autocast("cuda", dtype=torch.float16):
            ft_zsa = self.fixed_encoder_target.zsa(ft_zs, act_next)
            n_rows = x_next.shape[0]
            sa_n = torch.cat([x_next, act_next], dim=-1).clamp(-65000.0, 65000.0).half().unsqueeze(0).expand(2, n_rows, -1)
            h0_t = avg_l1_norm(self.critic_target.q0(sa_n).float()).clamp(-65000.0, 65000.0).half()
            emb_t = torch.cat([ft_zsa, ft_zs], dim=-1).clamp(-65000.0, 65000.0).half().unsqueeze(0).expand(2, n_rows, -1)
            h1_t = F.elu(self.critic_target.q1(torch.cat([h0_t, emb_t], dim=-1)))
            p2_t = self.critic_target.q2(h1_t)
        h2_t_f32 = F.elu(p2_t.float())
        q_twin = torch.baddbmm(self.critic_target.q3.bias, h2_t_f32, self.critic_target.q3.weight).squeeze(-1).transpose(0, 1)
        return q_twin.min(dim=1, keepdim=True)[0]

    def _eval_target_critic_pt(
        self, x_next: torch.Tensor, act_next: torch.Tensor, ft_zs: torch.Tensor
    ) -> torch.Tensor:
        with torch.autocast("cuda", dtype=torch.float16):
            ft_zsa = self.fixed_encoder_target.zsa(ft_zs, act_next)
        q_twin = self.critic_target(x_next, act_next, ft_zsa.float(), ft_zs.float())
        return q_twin.min(dim=1, keepdim=True)[0]

    def _compute_bellman_targets(
        self,
        x_next: torch.Tensor,
        r: torch.Tensor,
        not_done: torch.Tensor,
        next_a_replay: torch.Tensor,
        has_next_action: torch.Tensor,
        noise_1: torch.Tensor,
        noise_2: torch.Tensor,
        min_target: torch.Tensor,
        max_target: torch.Tensor,
        ft_zs: torch.Tensor,
        *,
        use_legacy_eval: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        args = self.args
        eval_fn = self._eval_target_critic_legacy if use_legacy_eval else self._eval_target_critic_pt

        next_mu = self.actor_target_eval(x_next)
        eps_1 = (noise_1 * args.target_policy_noise).clamp(-args.noise_clip, args.noise_clip)
        next_a_mu = (next_mu + eps_1).clamp(-1.0, 1.0)
        q_next_mu = eval_fn(x_next, next_a_mu, ft_zs)

        if args.traj_max_backup:
            eps_2 = (noise_2 * args.target_policy_noise).clamp(-args.noise_clip, args.noise_clip)
            next_a_rep = (next_a_replay + eps_2).clamp(-1.0, 1.0)
            q_next_rep = eval_fn(x_next, next_a_rep, ft_zs)
            valid = has_next_action > 0.5
            q_next = torch.where(valid, torch.maximum(q_next_mu, q_next_rep), q_next_mu)
            valid_f = valid.float()
            replay_max_frac = ((q_next_rep > q_next_mu).float() * valid_f).sum() / valid_f.sum().clamp_min(1.0)
        else:
            q_next = q_next_mu
            replay_max_frac = torch.zeros((), device=x_next.device, dtype=torch.float32)

        q_targ_next = q_next.clamp(min_target, max_target)
        q_targ = (r + args.gamma * not_done * q_targ_next).squeeze(-1)
        return q_targ, replay_max_frac

    def _precompute_triton_fn(
        self,
        s_raw: torch.Tensor,
        a: torch.Tensor,
        s_next_raw: torch.Tensor,
        r: torch.Tensor,
        not_done: torch.Tensor,
        next_a_rep: torch.Tensor,
        has_next_a: torch.Tensor,
        noise_1: torch.Tensor,
        noise_2: torch.Tensor,
        min_target: torch.Tensor,
        max_target: torch.Tensor,
    ):
        args = self.args
        x = transform_obs_torch(s_raw, self.obs_mean, self.obs_inv_std, args.obs_lift)
        x_next = transform_obs_torch(s_next_raw, self.obs_mean, self.obs_inv_std, args.obs_lift)

        with torch.autocast("cuda", dtype=torch.float16):
            ft_zs = self.fixed_encoder_target.zs(x_next)
            f_zs = self.fixed_encoder.zs(x)
            f_zsa = self.fixed_encoder.zsa(f_zs, a)

        q_targ, replay_max_frac = self._compute_bellman_targets(
            x_next, r, not_done, next_a_rep, has_next_a, noise_1, noise_2, min_target, max_target,
            ft_zs, use_legacy_eval=True,
        )

        x_bf = x.clamp(-65000.0, 65000.0).half()
        a_bf = a.clamp(-65000.0, 65000.0).half()
        xn_bf = x_next.clamp(-65000.0, 65000.0).half()
        f_zs_bf = f_zs.clamp(-65000.0, 65000.0).half()
        f_zsa_bf = f_zsa.clamp(-65000.0, 65000.0).half()
        sa_emb = torch.cat([x_bf, a_bf, f_zsa_bf, f_zs_bf], dim=-1)
        oano = torch.cat([x_bf, a_bf, xn_bf], dim=-1)
        zsa1_base = F.linear(
            f_zs_bf,
            self.fixed_encoder.zsa1.weight[:, :256].clamp(-65000.0, 65000.0).half(),
            self.fixed_encoder.zsa1.bias.clamp(-65000.0, 65000.0).half(),
        ).float()
        return (
            q_targ, replay_max_frac, sa_emb, oano, x, x_bf, a.contiguous(), f_zs_bf, f_zsa_bf, zsa1_base,
            q_targ.max(), q_targ.min(),
        )

    def _precompute_pt_fn(
        self,
        s_raw: torch.Tensor,
        a: torch.Tensor,
        s_next_raw: torch.Tensor,
        r: torch.Tensor,
        not_done: torch.Tensor,
        next_a_rep: torch.Tensor,
        has_next_a: torch.Tensor,
        noise_1: torch.Tensor,
        noise_2: torch.Tensor,
        min_target: torch.Tensor,
        max_target: torch.Tensor,
    ):
        args = self.args
        x = transform_obs_torch(s_raw, self.obs_mean, self.obs_inv_std, args.obs_lift)
        x_next = transform_obs_torch(s_next_raw, self.obs_mean, self.obs_inv_std, args.obs_lift)

        with torch.autocast("cuda", dtype=torch.float16):
            ft_zs = self.fixed_encoder_target.zs(x_next)
            f_zs = self.fixed_encoder.zs(x)
            f_zsa = self.fixed_encoder.zsa(f_zs, a)

        q_targ, replay_max_frac = self._compute_bellman_targets(
            x_next, r, not_done, next_a_rep, has_next_a, noise_1, noise_2, min_target, max_target,
            ft_zs, use_legacy_eval=False,
        )

        x_bf = x.clamp(-65000.0, 65000.0).half()
        a_bf = a.clamp(-65000.0, 65000.0).half()
        xn_bf = x_next.clamp(-65000.0, 65000.0).half()
        oano = torch.cat([x_bf, a_bf, xn_bf], dim=-1)
        return (
            q_targ, replay_max_frac, oano, x, x_next, a.contiguous(), f_zs.float(), f_zsa.float(),
            q_targ.max(), q_targ.min(),
        )

    # ---- Triton Fast Step Launchers ---------------------------------------

    def _run_enc_step_triton(self, oano_sl: torch.Tensor, step_off: int, *, log_loss: bool) -> None:
        B = self._B
        n_blk = B // 16
        ev = self.encoder_opt.shadow_views
        eo = self.encoder_opt.offsets
        _enc_zs_fwd_kernel[(2 * n_blk,)](
            oano_sl,
            ev["zs1.weight"], ev["zs1.bias"], ev["zs2.weight"], ev["zs2.bias"], ev["zs3.weight"], ev["zs3.bias"],
            self._e_obs, self._e_p1, self._e_h1, self._e_p2, self._e_h2,
            self._e_p3, self._e_dinv, self._e_zso, self._e_zain, self._e_zsn,
            self.metrics,
            ZERO_LOSS=log_loss,
            B=B, S_DIM=self.obs_dim, S_PAD=self._S_PAD, A_DIM=self.act_dim, A_PAD=self._A_PAD,
            OANO_DIM=self._OANO_DIM, ZSA_IN_DIM=self._ZSA_IN_DIM, BLOCK_B=16,
            num_warps=8, num_stages=3,
        )
        _enc_zsa_fwd_kernel[(n_blk,)](
            self._e_zain, self._e_zsn,
            ev["zsa1.weight"], ev["zsa1.bias"], ev["zsa2.weight"], ev["zsa2.bias"], ev["zsa3.weight"], ev["zsa3.bias"],
            self._e_zp1, self._e_zh1, self._e_zp2, self._e_zh2, self._e_dpred, self.metrics,
            LOG_LOSS=log_loss,
            B=B, A_DIM=self.act_dim, A_PAD=self._A_PAD, ZSA_IN_DIM=self._ZSA_IN_DIM, BLOCK_B=16,
            num_warps=8,
        )
        _enc_bwd_dx_kernel[(n_blk,)](
            ev["zsa3.weight"], ev["zsa2.weight"], ev["zsa1.weight"], ev["zs3.weight"], ev["zs2.weight"],
            self._e_zp2, self._e_zp1,
            self._e_p3, self._e_dinv, self._e_zso, self._e_p2, self._e_p1,
            self._e_dpred, self._e_dzp2, self._e_dzp1, self._e_dp3, self._e_dp2, self._e_dp1,
            ZSA_IN_DIM=self._ZSA_IN_DIM, BLOCK_B=16,
            num_warps=8, num_stages=3,
        )
        _enc_dw_adam_kernel[(88,)](
            self._e_obs, self._e_h1, self._e_h2, self._e_zain, self._e_zh1, self._e_zh2,
            self._e_dp1, self._e_dp2, self._e_dp3, self._e_dzp1, self._e_dzp2, self._e_dpred,
            self.encoder_opt.master, self.encoder_opt.shadow, self.encoder_opt.m, self.encoder_opt.v,
            self.encoder_opt.step_t, step_off,
            self.encoder_opt.lr, self.encoder_opt.beta1, self.encoder_opt.beta2, self.encoder_opt.eps,
            OFF_ZS1W=eo["zs1.weight"], OFF_ZS1B=eo["zs1.bias"],
            OFF_ZS2W=eo["zs2.weight"], OFF_ZS2B=eo["zs2.bias"],
            OFF_ZS3W=eo["zs3.weight"], OFF_ZS3B=eo["zs3.bias"],
            OFF_ZSA1W=eo["zsa1.weight"], OFF_ZSA1B=eo["zsa1.bias"],
            OFF_ZSA2W=eo["zsa2.weight"], OFF_ZSA2B=eo["zsa2.bias"],
            OFF_ZSA3W=eo["zsa3.weight"], OFF_ZSA3B=eo["zsa3.bias"],
            B=B, DW_K=self._DW_K, S_DIM=self.obs_dim, S_PAD=self._S_PAD, ZSA_IN_DIM=self._ZSA_IN_DIM,
        )

    def _run_crit_step_triton(
        self, ind_sl: torch.Tensor, sa_emb_sl: torch.Tensor, qt_sl: torch.Tensor, step_off: int, *, record_metrics: bool
    ) -> None:
        args = self.args
        B = self._B
        n_blk = B // 16
        cv = self.critic_opt.shadow_views
        cm = self.critic_opt.master_views
        co = self.critic_opt.offsets
        _crit_fwd_kernel[(2, n_blk)](
            sa_emb_sl, qt_sl,
            cv["q0.weight"], cv["q0.bias"], cv["q1.weight"], cv["q1.bias"],
            cv["q2.weight"], cv["q2.bias"], cm["q3.weight"], cm["q3.bias"],
            self._c_sa, self._c_p0, self._c_d0i, self._c_h0, self._c_in1,
            self._c_p1, self._c_h1, self._c_p2, self._c_h2,
            self._c_dpred, self._c_td, self._c_pred,
            1.0 / B, float(args.min_priority),
            B=B, SA_DIM=self.obs_dim + self.act_dim, SA_PAD=self._SA_PAD,
            SA_EMB_DIM=self._SA_EMB_DIM, BLOCK_B=16,
            num_warps=8, num_stages=2,
        )
        _crit_bwd_dx_kernel[(2, n_blk)](
            cv["q1.weight"], cv["q2.weight"], cm["q3.weight"],
            self._c_p0, self._c_d0i, self._c_h0, self._c_p1, self._c_p2,
            self._c_dpred, self._c_dp2, self._c_dp1, self._c_dp0,
            B=B, BLOCK_B=16,
            num_warps=8, num_stages=3,
        )
        _crit_dw_adam_kernel[(2, 72)](
            self._c_sa, self._c_in1, self._c_h1, self._c_h2,
            self._c_dp0, self._c_dp1, self._c_dp2, self._c_dpred,
            self.critic_opt.master, self.critic_opt.shadow, self.critic_opt.m, self.critic_opt.v,
            self.critic_opt.step_t, step_off,
            self.critic_opt.lr, self.critic_opt.beta1, self.critic_opt.beta2, self.critic_opt.eps,
            OFF_Q0W=co["q0.weight"], OFF_Q0B=co["q0.bias"],
            OFF_Q1W=co["q1.weight"], OFF_Q1B=co["q1.bias"],
            OFF_Q2W=co["q2.weight"], OFF_Q2B=co["q2.bias"],
            OFF_Q3W=co["q3.weight"], OFF_Q3B=co["q3.bias"],
            B=B, DW_K=self._DW_K, SA_DIM=self.obs_dim + self.act_dim, SA_PAD=self._SA_PAD,
        )
        _update_lap_prio_metrics_kernel[(1,)](
            ind_sl, self._c_td, self._c_pred,
            self.replay.priority, self.replay.max_priority, self.metrics,
            float(args.min_priority), float(args.lap_alpha),
            RECORD_METRICS=record_metrics, B=B,
        )

    def _nl_triton_math_fn(
        self,
        q_rep: torch.Tensor,
        q_0: torch.Tensor,
        a_0: torch.Tensor,
        a_rep: torch.Tensor,
        da_q: torch.Tensor,
        tau_a_prev: torch.Tensor,
    ):
        args = self.args
        da_nl, new_tau, loss_nl, jump_frac, w_mean, grad_ratio = compute_nonlocal_pull_terms(
            q_rep.min(dim=1).values,
            q_0.mean(dim=1),
            a_0,
            a_rep,
            da_q,
            tau_a_prev,
            beta_awr=args.beta_awr,
            lambda_nl=args.lambda_nl,
            w_max=args.w_max,
            tau_a_ema=args.tau_a_ema,
        )
        return da_q + da_nl, new_tau, loss_nl, jump_frac, w_mean, grad_ratio

    def _run_actor_step_triton(
        self,
        x_sl: torch.Tensor,
        x_bf_sl: torch.Tensor,
        a_rep_sl: torch.Tensor,
        fzs_bf_sl: torch.Tensor,
        fzsa_bf_sl: torch.Tensor,
        zsa1_base_sl: torch.Tensor,
        act_step_off: int,
        *,
        record_metrics: bool,
    ) -> None:
        args = self.args
        B = self._B
        L = self.layout
        n_blk_b = B // 16
        sit_blk = 32 if (B % 32 == 0) else 16
        n_sit_b = B // sit_blk
        S, A = self.obs_dim, self.act_dim
        SA = S + A
        cv = self.critic_opt.shadow_views
        cm = self.critic_opt.master_views

        # 1. Half-A Forward (Exact FP32 SiTU-GLU + ProjectedBoxClamp)
        _situglu_batched_fwd_kernel[(1, n_sit_b)](
            x_sl, self.mu,
            self._aa_g1, self._aa_u1, self._aa_a1, self._aa_h1,
            self._aa_g2, self._aa_u2, self._aa_a2, self._aa_h2,
            self._aa_u, self._aa_a,
            IS_PROJ_BOX=True, B=B, P_DIM=L.total_params,
            S_DIM=S, S_PAD=self._S_PAD, H_DIM=L.hidden_dim, H_PAD=self._H_PAD,
            M_DIM=L.branch_hidden, M_PAD=self._M_PAD, A_DIM=A, A_PAD=self._A_PAD,
            OFF_G1=L.slices["g1"].start, OFF_U1=L.slices["u1"].start, OFF_D1=L.slices["d1"].start,
            OFF_G2=L.slices["g2"].start, OFF_U2=L.slices["u2"].start, OFF_D2=L.slices["d2"].start,
            OFF_W3=L.slices["w3"].start, OFF_B3=L.slices["b3"].start,
            BLOCK_B=sit_blk, num_warps=4,
        )

        # 2. Half-B Forward & Backward d(-Q_bar)/da_0
        _actor_state_precomp_kernel[(n_blk_b,)](
            x_bf_sl, fzs_bf_sl,
            cv["q0.weight"], cv["q0.bias"], cv["q1.weight"], cv["q1.bias"],
            self._dummy_f16, self._dummy_f16,
            self._ab_q0x, self._ab_q1zs, self._dummy_f32, self.metrics,
            HAS_EPINET=False, USE_PHI=False, RECORD_METRICS=record_metrics,
            B=B, S_DIM=S, S_PAD=self._S_PAD, SA_DIM=SA, EPI_IN_DIM=SA, BLOCK_B=16,
            num_warps=8,
        )
        _actor_zsa_fwd_kernel[(n_blk_b,)](
            self._aa_a, zsa1_base_sl,
            self._fenc_zsa1w_bf, self._fenc_zsa2w_bf, self._fenc_zsa2b_bf,
            self._fenc_zsa3w_bf, self._fenc_zsa3b_bf,
            self._ab_zp1, self._ab_zh1, self._ab_zp2, self._ab_zh2, self._ab_zsa,
            B=B, A_DIM=A, A_PAD=self._A_PAD, ZSA_IN_DIM=self._ZSA_IN_DIM, BLOCK_B=16,
            num_warps=8,
        )
        _actor_critic_fwd_kernel[(2, n_blk_b)](
            self._aa_a, self._ab_zsa, self._ab_q0x, self._ab_q1zs,
            cv["q0.weight"], cv["q1.weight"], cv["q2.weight"], cv["q2.bias"],
            cm["q3.weight"], cm["q3.bias"],
            self._ab_p0, self._ab_d0i, self._ab_h0, self._ab_p1, self._ab_h1,
            self._ab_p2, self._ab_h2, self._ab_q,
            N=B, B=B, S_DIM=S, A_DIM=A, A_PAD=self._A_PAD, SA_DIM=SA, BLOCK_B=16,
            num_warps=8, num_stages=2,
        )
        _actor_obj_grad_kernel[(n_blk_b,)](
            self._ab_q, self._dummy_f32, self._aa_a,
            self._dummy_f32, self._dummy_f32, self._dummy_f32,
            self._ab_dq, self._dummy_f32, self._dummy_f32, self.metrics,
            0.0, 1.0, 0.0,
            MODE=0, K_MODES=1, RECORD_METRICS=record_metrics,
            B=B, A_DIM=A, A_PAD=self._A_PAD, DZ=1, DZ_PAD=16, BLOCK_B=16,
            num_warps=4,
        )
        _actor_critic_bwd_kernel[(2, n_blk_b)](
            cv["q0.weight"], cv["q1.weight"], cv["q2.weight"], cm["q3.weight"],
            self._ab_p0, self._ab_d0i, self._ab_h0, self._ab_p1, self._ab_p2,
            self._ab_dq, self._ab_dp2, self._ab_dp1, self._ab_dp0, self._ab_dzsa, self._ab_daq,
            N=B, B=B, S_DIM=S, A_DIM=A, A_PAD=self._A_PAD, SA_DIM=SA, BLOCK_B=16,
            num_warps=8, num_stages=2,
        )
        _actor_zsa_bwd_kernel[(n_blk_b,)](
            self._fenc_zsa3w_bf, self._fenc_zsa2w_bf, self._fenc_zsa1w_bf,
            self._ab_zp2, self._ab_zp1,
            self._ab_dzsa, self._ab_daq, self._ab_dzp2, self._ab_dzp1,
            self._ab_da_all,
            SUM_WITH_Q=True,
            N=B, B=B, A_DIM=A, A_PAD=self._A_PAD, ZSA_IN_DIM=self._ZSA_IN_DIM, BLOCK_B=16,
            num_warps=8, num_stages=2,
        )

        # Optional Wall B2: 1 cheap no-grad forward on (s, a_rep) reusing precomputed state projections!
        if args.nonlocal_pull:
            _actor_critic_fwd_kernel[(2, n_blk_b)](
                a_rep_sl, fzsa_bf_sl, self._ab_q0x, self._ab_q1zs,
                cv["q0.weight"], cv["q1.weight"], cv["q2.weight"], cv["q2.bias"],
                cm["q3.weight"], cm["q3.bias"],
                self._ab_p0, self._ab_d0i, self._ab_h0, self._ab_p1, self._ab_h1,
                self._ab_p2, self._ab_h2, self._ab_q_rep,
                N=B, B=B, S_DIM=S, A_DIM=A, A_PAD=self._A_PAD, SA_DIM=SA, BLOCK_B=16,
                num_warps=8, num_stages=2,
            )
            da_total, new_tau, loss_nl, jump_frac, w_mean, grad_ratio = self._nl_triton_compiled(
                self._ab_q_rep, self._ab_q, self._aa_a, a_rep_sl, self._ab_da_all, self.tau_a
            )
            self.tau_a.copy_(new_tau)
            self._ab_da_all.copy_(da_total)
            if record_metrics:
                self.metrics[6].add_(loss_nl)
                self.metrics[9].copy_(jump_frac)
                self.metrics[10].copy_(w_mean)
                self.metrics[11].copy_(grad_ratio)

        # 3. Half-A Backward + Grad Clip + Exact FP32 Adam
        _situglu_batched_bwd_dx_kernel[(1, n_sit_b)](
            self._ab_da_all, self._aa_u, self._aa_a,
            self._aa_g2, self._aa_u2, self._aa_g1, self._aa_u1, self.mu,
            self._aa_du, self._aa_dh2, self._aa_dg2, self._aa_du2,
            self._aa_dh1, self._aa_dg1, self._aa_du1, self._act_sqnorm,
            IS_PROJ_BOX=True, B=B, P_DIM=L.total_params,
            H_DIM=L.hidden_dim, H_PAD=self._H_PAD, M_DIM=L.branch_hidden, M_PAD=self._M_PAD,
            A_DIM=A, A_PAD=self._A_PAD,
            OFF_D1=L.slices["d1"].start, OFF_G2=L.slices["g2"].start, OFF_U2=L.slices["u2"].start,
            OFF_D2=L.slices["d2"].start, OFF_W3=L.slices["w3"].start,
            BLOCK_B=sit_blk, num_warps=4,
        )
        _situglu_batched_dw_sqnorm_kernel[(1, 7)](
            x_sl, self._aa_a1, self._aa_h1, self._aa_a2, self._aa_h2,
            self._aa_dg1, self._aa_du1, self._aa_dh1,
            self._aa_dg2, self._aa_du2, self._aa_dh2, self._aa_du,
            self.actor_opt.grads[0], self._act_sqnorm,
            B=B, DW_K=self._DW_K, P_DIM=L.total_params,
            S_DIM=S, S_PAD=self._S_PAD, H_DIM=L.hidden_dim, H_PAD=self._H_PAD,
            M_DIM=L.branch_hidden, M_PAD=self._M_PAD, A_DIM=A, A_PAD=self._A_PAD,
            OFF_G1=L.slices["g1"].start, OFF_U1=L.slices["u1"].start, OFF_D1=L.slices["d1"].start,
            OFF_G2=L.slices["g2"].start, OFF_U2=L.slices["u2"].start, OFF_D2=L.slices["d2"].start,
            OFF_W3=L.slices["w3"].start, OFF_B3=L.slices["b3"].start,
            num_warps=4,
        )
        _actor_clip_adam_fp32_kernel[(1, triton.cdiv(L.total_params, 256))](
            self.mu, self.actor_opt.grads[0], self.actor_opt.m[0], self.actor_opt.v[0],
            self._act_sqnorm, self.actor_opt.step_t, act_step_off,
            self.actor_opt.lr, float(args.actor_grad_clip),
            self.actor_opt.beta1, self.actor_opt.beta2, self.actor_opt.eps,
            N=L.total_params, BLOCK=256,
        )

    # ---- Compiled PyTorch Path (ln_elu & ln_situglu) ----------------------

    def _encoder_loss_fn(self, x: torch.Tensor, a: torch.Tensor, x_next: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            next_zs = self.encoder.zs(x_next)
        zs = self.encoder.zs(x)
        return F.mse_loss(self.encoder.zsa(zs, a), next_zs)

    def _critic_online_loss_fn(
        self, x: torch.Tensor, a: torch.Tensor, f_zsa: torch.Tensor, f_zs: torch.Tensor, q_targ: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        q = self.critic(x, a, f_zsa, f_zs)
        td = (q - q_targ.unsqueeze(1)).abs()
        loss = lap_huber(td, self.args.min_priority)
        return loss, td.detach(), q.detach().mean()

    def _actor_loss_plain_fn(self, x: torch.Tensor, f_zs: torch.Tensor) -> torch.Tensor:
        a_0 = self.layout.forward_single(x, self.mu, "proj_box")
        zsa_0 = self.fixed_encoder.zsa(f_zs, a_0)
        q_0 = self.critic.forward_detached_weights(x, a_0, zsa_0, f_zs)
        return -q_0.mean()

    def _actor_fwd_fn(self, x: torch.Tensor) -> torch.Tensor:
        return self.layout.forward_single(x, self.mu, "proj_box")

    def _actor_q_only_fn(
        self, a_in: torch.Tensor, x: torch.Tensor, f_zs: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        zsa_0 = self.fixed_encoder.zsa(f_zs, a_in)
        q_0 = self.critic.forward_detached_weights(x, a_in, zsa_0, f_zs)
        q_bar_0 = q_0.mean(dim=1)
        return -q_bar_0.mean(), q_bar_0.detach()

    def _nl_pt_combine_fn(
        self,
        x: torch.Tensor,
        a_rep: torch.Tensor,
        f_zsa: torch.Tensor,
        f_zs: torch.Tensor,
        a_0: torch.Tensor,
        q_bar_0: torch.Tensor,
        da_q: torch.Tensor,
        tau_a_prev: torch.Tensor,
    ):
        args = self.args
        q_rep = self.critic.forward_detached_weights(x, a_rep, f_zsa, f_zs)
        da_nl, new_tau, loss_nl, jump_frac, w_mean, grad_ratio = compute_nonlocal_pull_terms(
            q_rep.min(dim=1).values,
            q_bar_0,
            a_0,
            a_rep,
            da_q,
            tau_a_prev,
            beta_awr=args.beta_awr,
            lambda_nl=args.lambda_nl,
            w_max=args.w_max,
            tau_a_ema=args.tau_a_ema,
        )
        return da_q + da_nl, new_tau, loss_nl, jump_frac, w_mean, grad_ratio

    def _clip_actor_grad_pt(self) -> None:
        max_norm = self.args.actor_grad_clip
        if max_norm > 0.0 and self.mu.grad is not None:
            gn = self.mu.grad.detach().square().sum().clamp_min(1e-12).sqrt()
            self.mu.grad.mul_((max_norm / gn).clamp_max(1.0))

    def _run_pt_online_step(
        self,
        ind: torch.Tensor,
        x: torch.Tensor,
        a: torch.Tensor,
        f_zs: torch.Tensor,
        f_zsa: torch.Tensor,
        q_targ: torch.Tensor,
        update_actor: bool,
        record_metrics: bool,
    ) -> None:
        args = self.args
        self.critic_optimizer.zero_grad(set_to_none=False)
        critic_loss, td, q_mean = self._critic_loss_compiled(x, a, f_zsa, f_zs, q_targ)
        critic_loss.backward()
        self.critic_optimizer.step()

        with torch.no_grad():
            td_max = td.max(dim=1).values
            priority = td_max.clamp_min(args.min_priority).pow(args.lap_alpha)
            self.replay.priority[ind] = priority
            torch.maximum(self.replay.max_priority, priority.max(), out=self.replay.max_priority)
            if record_metrics:
                self.metrics[1].copy_(critic_loss.detach())
                self.metrics[2].copy_(q_mean)
                self.metrics[3].copy_(td.mean())
                self.metrics[4].copy_((td_max <= args.min_priority).float().mean())

        if update_actor:
            self.actor_optimizer.zero_grad(set_to_none=False)
            if args.nonlocal_pull:
                a_0 = self._actor_fwd_compiled(x)
                a_leaf = a_0.detach().requires_grad_(True)
                loss_q, q_bar_0 = self._actor_q_only_compiled(a_leaf, x, f_zs)
                (da_q,) = torch.autograd.grad(loss_q, (a_leaf,))
                with torch.no_grad():
                    da_total, new_tau, loss_nl, jump_frac, w_mean, grad_ratio = self._nl_pt_compiled(
                        x, a, f_zsa, f_zs, a_0.detach(), q_bar_0, da_q, self.tau_a
                    )
                    self.tau_a.copy_(new_tau)
                a_0.backward(da_total)
                self._clip_actor_grad_pt()
                self.actor_optimizer.step()
                if record_metrics:
                    with torch.no_grad():
                        self.metrics[6].copy_(loss_q.detach() + loss_nl)
                        self.metrics[9].copy_(jump_frac)
                        self.metrics[10].copy_(w_mean)
                        self.metrics[11].copy_(grad_ratio)
            else:
                actor_loss = self._actor_loss_plain_compiled(x, f_zs)
                actor_loss.backward()
                self._clip_actor_grad_pt()
                self.actor_optimizer.step()
                if record_metrics:
                    self.metrics[6].copy_(actor_loss.detach())

    # ---- Step & Block Builders (CUDA-Graph Capturable) --------------------

    def _draw_noises(self, total_b: int) -> tuple[torch.Tensor, torch.Tensor]:
        noise_1 = torch.randn(total_b, self.act_dim, device=self.device)
        if self.args.traj_max_backup:
            noise_2 = torch.randn(total_b, self.act_dim, device=self.device)
        else:
            noise_2 = noise_1
        return noise_1, noise_2

    def _make_single_step(self, update_actor: bool):
        B = self.args.batch_size

        def step():
            ind, batch = self.replay.sample_graph_safe(B)
            s_raw, a, s_next_raw, r, nd, next_a, has_next_a = self.replay.split(batch)
            n1, n2 = self._draw_noises(B)

            if self.use_triton_critic:
                with torch.no_grad():
                    (
                        qt, rmax_frac, sa_emb, oano, x, x_bf, a_c, fzs_bf, fzsa_bf, zsa1_base, qt_max, qt_min
                    ) = self._precompute_single(
                        s_raw, a, s_next_raw, r, nd, next_a, has_next_a, n1, n2, self.min_target, self.max_target
                    )
                    torch.maximum(self.running_max, qt_max, out=self.running_max)
                    torch.minimum(self.running_min, qt_min, out=self.running_min)
                    self.metrics[8].copy_(rmax_frac)
                    self._run_enc_step_triton(oano, 1, log_loss=True)
                    self.encoder_opt.advance_step(1)
                    self._run_crit_step_triton(ind, sa_emb, qt, 1, record_metrics=True)
                    self.critic_opt.advance_step(1)
                    if update_actor:
                        self._run_actor_step_triton(
                            x, x_bf, a_c, fzs_bf, fzsa_bf, zsa1_base, 1, record_metrics=True
                        )
                        self.actor_opt.advance_step(1)
            else:
                with torch.no_grad():
                    qt, rmax_frac, oano, x, x_next, a_c, fzs, fzsa, qt_max, qt_min = self._precompute_single(
                        s_raw, a, s_next_raw, r, nd, next_a, has_next_a, n1, n2, self.min_target, self.max_target
                    )
                    torch.maximum(self.running_max, qt_max, out=self.running_max)
                    torch.minimum(self.running_min, qt_min, out=self.running_min)
                    self.metrics[8].copy_(rmax_frac)
                if self.use_triton_encoder:
                    with torch.no_grad():
                        self._run_enc_step_triton(oano, 1, log_loss=True)
                        self.encoder_opt.advance_step(1)
                else:
                    self.encoder_optimizer.zero_grad(set_to_none=False)
                    enc_loss = self._encoder_loss_compiled(x, a_c, x_next)
                    enc_loss.backward()
                    self.encoder_optimizer.step()
                    self.metrics[0].copy_(enc_loss.detach())
                self._run_pt_online_step(ind, x, a_c, fzs, fzsa, qt, update_actor, True)

        return step

    def _make_block_step(self, block_size: int):
        args, device = self.args, self.device
        B = args.batch_size
        pf = args.policy_freq
        total_b = block_size * B
        n_act_steps = block_size // pf

        def step():
            ind_all, batch_all = self.replay.sample_graph_safe(total_b)
            s_raw, a_all, s_next_raw, r_all, nd_all, next_a_all, has_na_all = self.replay.split(batch_all)
            n1_all, n2_all = self._draw_noises(total_b)

            if self.use_triton_critic:
                with torch.no_grad():
                    (
                        qt_all, rmax_frac, sa_emb_all, oano_all,
                        x_all, x_bf_all, a_c_all, fzs_bf_all, fzsa_bf_all, zsa1_base_all,
                        qt_max, qt_min,
                    ) = self._precompute_block(
                        s_raw, a_all, s_next_raw, r_all, nd_all, next_a_all, has_na_all,
                        n1_all, n2_all, self.min_target, self.max_target,
                    )
                    torch.maximum(self.running_max, qt_max, out=self.running_max)
                    torch.minimum(self.running_min, qt_min, out=self.running_min)
                    self.metrics[8].copy_(rmax_frac)

                    cur = torch.cuda.current_stream(device)
                    self._enc_fork_evt.record(cur)
                    self._enc_stream.wait_event(self._enc_fork_evt)
                    with torch.cuda.stream(self._enc_stream):
                        for i in range(block_size):
                            sl = slice(i * B, (i + 1) * B)
                            self._run_enc_step_triton(oano_all[sl], i + 1, log_loss=(i == block_size - 1))
                        self.encoder_opt.advance_step(block_size)
                    self._enc_join_evt.record(self._enc_stream)

                    act_idx = 0
                    for i in range(block_size):
                        sl = slice(i * B, (i + 1) * B)
                        self._run_crit_step_triton(
                            ind_all[sl], sa_emb_all[sl], qt_all[sl], i + 1, record_metrics=(i == block_size - 1)
                        )
                        if (i + 1) % pf == 0:
                            act_idx += 1
                            self._run_actor_step_triton(
                                x_all[sl], x_bf_all[sl], a_c_all[sl],
                                fzs_bf_all[sl], fzsa_bf_all[sl], zsa1_base_all[sl],
                                act_idx, record_metrics=(act_idx == n_act_steps),
                            )

                    self.critic_opt.advance_step(block_size)
                    self.actor_opt.advance_step(n_act_steps)
                    cur.wait_event(self._enc_join_evt)
                    del oano_all
            else:
                with torch.no_grad():
                    (
                        qt_all, rmax_frac, oano_all, x_all, x_next_all, a_c_all, fzs_all, fzsa_all, qt_max, qt_min
                    ) = self._precompute_block(
                        s_raw, a_all, s_next_raw, r_all, nd_all, next_a_all, has_na_all,
                        n1_all, n2_all, self.min_target, self.max_target,
                    )
                    torch.maximum(self.running_max, qt_max, out=self.running_max)
                    torch.minimum(self.running_min, qt_min, out=self.running_min)
                    self.metrics[8].copy_(rmax_frac)

                cur = torch.cuda.current_stream(device)
                self._enc_fork_evt.record(cur)
                self._enc_stream.wait_event(self._enc_fork_evt)
                with torch.cuda.stream(self._enc_stream):
                    if self.use_triton_encoder:
                        with torch.no_grad():
                            for i in range(block_size):
                                sl = slice(i * B, (i + 1) * B)
                                self._run_enc_step_triton(oano_all[sl], i + 1, log_loss=(i == block_size - 1))
                            self.encoder_opt.advance_step(block_size)
                    else:
                        enc_loss_last = None
                        for i in range(block_size):
                            sl = slice(i * B, (i + 1) * B)
                            self.encoder_optimizer.zero_grad(set_to_none=False)
                            enc_loss_last = self._encoder_loss_compiled(x_all[sl], a_c_all[sl], x_next_all[sl])
                            enc_loss_last.backward()
                            self.encoder_optimizer.step()
                        self.metrics[0].copy_(enc_loss_last.detach())
                self._enc_join_evt.record(self._enc_stream)

                for i in range(block_size):
                    sl = slice(i * B, (i + 1) * B)
                    self._run_pt_online_step(
                        ind_all[sl], x_all[sl], a_c_all[sl], fzs_all[sl], fzsa_all[sl], qt_all[sl],
                        ((i + 1) % pf == 0), (i == block_size - 1),
                    )
                cur.wait_event(self._enc_join_evt)
                del oano_all, x_all, a_c_all, x_next_all

        return step

    # ---- Public Agent API -------------------------------------------------

    @torch.no_grad()
    def sync_obs_stats(self, obs_norm: TrackingPooledObsNorm) -> None:
        mean_np = obs_norm.means[0].astype(np.float32, copy=False)
        inv_std_np = (1.0 / np.sqrt(obs_norm.variances[0] + obs_norm.epsilon)).astype(np.float32, copy=False)
        self.obs_mean.copy_(torch.from_numpy(mean_np), non_blocking=True)
        self.obs_inv_std.copy_(torch.from_numpy(inv_std_np), non_blocking=True)

    def make_host_policy(self, num_envs: int) -> SiTUGLUHostPolicy:
        return SiTUGLUHostPolicy(
            self.layout, num_envs, mode="bp_ctrl", output_bound="proj_box", mu_src=self.mu
        )

    def actor_target_eval(self, x: torch.Tensor) -> torch.Tensor:
        return self.layout.forward_single(x, self.actor_target_w, "proj_box")

    @torch.no_grad()
    def hard_update(self) -> None:
        for dst, src in self._hard_updates:
            torch._foreach_copy_(dst, src)
        if self.use_triton_critic:
            self._sync_fixed_encoder_shadows()
        self.actor_target_w.copy_(self.mu.detach())
        self.replay.max_priority.copy_(self.replay.priority.max().clamp_min(1.0))
        self.max_target.copy_(self.running_max)
        self.min_target.copy_(self.running_min)

    def _replay_graph(self, graph: torch.cuda.CUDAGraph) -> None:
        if self._replay_window is not None:
            self._replay_window.replay(graph)
        else:
            graph.replay()

    def run_updates(self, num_updates: int) -> None:
        remaining = int(num_updates)
        rate = self.args.target_update_rate
        pf = self.args.policy_freq
        bs = self.graph_block_size
        while remaining > 0:
            until_hard = rate - (self.training_steps % rate)
            can_block = (
                bs > 1
                and remaining >= bs
                and until_hard >= bs
                and (self.training_steps % pf == 0)
            )
            if can_block:
                if self._graphs is not None:
                    self._replay_graph(self._graphs[2])
                else:
                    self._step_block()
                self.training_steps += bs
                remaining -= bs
            else:
                self.training_steps += 1
                do_actor = (self.training_steps % pf == 0)
                if self._graphs is not None:
                    self._replay_graph(self._graphs[int(do_actor)])
                else:
                    (self._step_both if do_actor else self._step_critic)()
                remaining -= 1
            if self.training_steps % rate == 0:
                self.hard_update()

    def _compute_prefit_ev_fn(
        self,
        s_raw: torch.Tensor,
        actions: torch.Tensor,
        s_next_raw: torch.Tensor,
        rewards: torch.Tensor,
        terminations: torch.Tensor,
    ) -> torch.Tensor:
        x = transform_obs_torch(s_raw, self.obs_mean, self.obs_inv_std, self.args.obs_lift)
        x_next = transform_obs_torch(s_next_raw, self.obs_mean, self.obs_inv_std, self.args.obs_lift)
        zs = self.fixed_encoder.zs(x)
        zsa = self.fixed_encoder.zsa(zs, actions)
        q_pred = self.critic(x, actions, zsa, zs).mean(dim=1)

        zs_next = self.fixed_encoder_target.zs(x_next)
        a_next = self.actor_target_eval(x_next)
        zsa_next = self.fixed_encoder_target.zsa(zs_next, a_next)
        q_next = self.critic_target(x_next, a_next, zsa_next, zs_next).min(dim=1)[0]
        q_next = q_next.clamp(self.min_target, self.max_target)
        q_targ = rewards + self.args.gamma * (1.0 - terminations) * q_next
        return explained_variance(q_pred, q_targ)

    @torch.no_grad()
    def compute_prefit_ev(
        self,
        s_raw: torch.Tensor,
        actions: torch.Tensor,
        s_next_raw: torch.Tensor,
        rewards: torch.Tensor,
        terminations: torch.Tensor,
    ) -> torch.Tensor:
        return self._prefit_ev_compiled(s_raw, actions, s_next_raw, rewards, terminations)

    @torch.no_grad()
    def compute_diagnostics(self, num_states: int = 512) -> dict[str, torch.Tensor]:
        n = min(num_states, max(1, self.replay.size))
        idx = torch.randint(0, max(1, self.replay.size), (n,), device=self.device)
        batch = self.replay.storage.index_select(0, idx)
        s_raw, a_rep, _, _, _, _, _ = self.replay.split(batch)
        x = transform_obs_torch(s_raw, self.obs_mean, self.obs_inv_std, self.args.obs_lift)
        zs = self.fixed_encoder.zs(x)
        zsa = self.fixed_encoder.zsa(zs, a_rep)
        return inspect_critic_health(self.critic, x, a_rep, zsa, zs)

    def checkpoint_state(self, obs_norm: TrackingPooledObsNorm, global_step: int, iteration: int) -> dict:
        return {
            "version": 1,
            "impl_sha256": IMPLEMENTATION_SHA256,
            "args": vars(self.args),
            "global_step": int(global_step),
            "iteration": int(iteration),
            "training_steps": int(self.training_steps),
            "mu": self.mu.detach().cpu(),
            "actor_target_w": self.actor_target_w.detach().cpu(),
            "encoder": self.encoder.state_dict(),
            "fixed_encoder": self.fixed_encoder.state_dict(),
            "fixed_encoder_target": self.fixed_encoder_target.state_dict(),
            "critic": self.critic.state_dict(),
            "critic_target": self.critic_target.state_dict(),
            "obs_norm_mean": obs_norm.means[0].copy(),
            "obs_norm_var": obs_norm.variances[0].copy(),
            "obs_norm_count": float(obs_norm.counts[0]),
            "running_max": float(self.running_max.item()),
            "running_min": float(self.running_min.item()),
            "max_target": float(self.max_target.item()),
            "min_target": float(self.min_target.item()),
            "tau_a": float(self.tau_a.item()),
        }


# ---------------------------------------------------------------------------
# Deterministic Evaluation with Exact Empirical Discounted-Return Telemetry
# ---------------------------------------------------------------------------


@torch.no_grad()
def evaluate_with_q_telemetry(
    agent: TD7CleanAgent,
    host_policy: SiTUGLUHostPolicy,
    obs_norm: TrackingPooledObsNorm,
    eval_envs: gym.vector.VectorEnv,
    obs_lift: str,
    action_mid: np.ndarray,
    action_half: np.ndarray,
    eval_seed: int,
    gamma: float,
) -> dict[str, float]:
    """Deterministic single-actor evaluation + exact empirical discounted-return Q overestimation."""
    w0 = host_policy.exploiter_weights()
    n_eval = eval_envs.num_envs
    states, _ = eval_envs.reset(seed=[eval_seed + i for i in range(n_eval)])
    states = np.asarray(states, dtype=np.float32)

    returns = np.zeros(n_eval, dtype=np.float64)
    lengths = np.zeros(n_eval, dtype=np.int64)
    active = np.ones(n_eval, dtype=bool)
    ended_term = np.zeros(n_eval, dtype=bool)

    ep_obs: list[list[np.ndarray]] = [[] for _ in range(n_eval)]
    ep_act: list[list[np.ndarray]] = [[] for _ in range(n_eval)]
    ep_rew: list[list[float]] = [[] for _ in range(n_eval)]

    step_fn = make_rollout_step(eval_envs)
    while active.any():
        obs_n = obs_norm.freeze_normalize(states)
        obs_in = lift_obs_np(obs_n, states, obs_lift)
        raw_actions = host_policy.forward_single(obs_in, w0)
        env_actions = np.ascontiguousarray(action_mid + action_half * raw_actions, dtype=np.float32)
        nxt, rews, terms, truncs, _ = step_fn(env_actions)

        for i in np.flatnonzero(active):
            ep_obs[i].append(obs_in[i].copy())
            ep_act[i].append(raw_actions[i].copy())
            ep_rew[i].append(float(rews[i]))
            returns[i] += float(rews[i])
            lengths[i] += 1
            if terms[i] or truncs[i]:
                ended_term[i] = bool(terms[i])
                active[i] = False
        states = np.asarray(nxt, dtype=np.float32)

    # Exact empirical discounted return-to-go per step (0 tail on terminal, stationary tail on truncation)
    all_obs_list = []
    all_act_list = []
    all_g_list = []
    ep_g0 = np.zeros(n_eval, dtype=np.float64)
    for i in range(n_eval):
        r = np.asarray(ep_rew[i], dtype=np.float64)
        L = len(r)
        if L == 0:
            continue
        g_arr = np.empty(L, dtype=np.float64)
        g_tail = 0.0 if ended_term[i] else float(r[L // 2 :].mean()) / (1.0 - gamma)
        g = g_tail
        for t in range(L - 1, -1, -1):
            g = r[t] + gamma * g
            g_arr[t] = g
        # Also compute exact finite sum_t gamma^t r_t at t=0
        discounts = gamma ** np.arange(L, dtype=np.float64)
        ep_g0[i] = float(np.dot(discounts, r))
        all_obs_list.append(np.stack(ep_obs[i], axis=0))
        all_act_list.append(np.stack(ep_act[i], axis=0))
        all_g_list.append(g_arr)

    obs_cat = np.concatenate(all_obs_list, axis=0)
    act_cat = np.concatenate(all_act_list, axis=0)
    g_cat = np.concatenate(all_g_list, axis=0)

    q_vals = []
    chunk = 2048
    for s0 in range(0, obs_cat.shape[0], chunk):
        xb = torch.from_numpy(obs_cat[s0 : s0 + chunk]).to(agent.device, dtype=torch.float32)
        ab = torch.from_numpy(act_cat[s0 : s0 + chunk]).to(agent.device, dtype=torch.float32)
        zs = agent.fixed_encoder.zs(xb)
        zsa = agent.fixed_encoder.zsa(zs, ab)
        q_vals.append(agent.critic(xb, ab, zsa, zs).mean(dim=1).cpu().numpy())
    q_all = np.concatenate(q_vals, axis=0)

    q_eval_mean = float(q_all.mean())
    emp_disc_mean = float(g_cat.mean())
    q_overest_bias = q_eval_mean - emp_disc_mean
    q_overest_ratio = (q_eval_mean / emp_disc_mean) if abs(emp_disc_mean) > 1.0 else 0.0
    return {
        "eval/episodic_return": float(returns.mean()),
        "eval/episodic_length": float(lengths.mean()),
        "eval/q_mean": q_eval_mean,
        "eval/emp_disc_return": emp_disc_mean,
        "eval/emp_disc_return_t0": float(ep_g0.mean()),
        "eval/q_overest_ratio": q_overest_ratio,
        "eval/q_overest_bias": q_overest_bias,
    }


# ---------------------------------------------------------------------------
# Main Training Loop
# ---------------------------------------------------------------------------


def train(args: Args) -> dict:
    configure_runtime()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for td7_clean_v1")
    device = torch.device("cuda")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    rng = np.random.default_rng(args.seed)

    run_name = f"{args.env_id}__{args.exp_name}__{args.seed}__{int(time.time())}"
    run_dir = Path(args.run_dir) if args.run_dir else Path("runs") / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    writer = SummaryWriter(str(run_dir))
    writer.add_text(
        "hyperparameters",
        "|param|value|\n|-|-|\n%s" % ("\n".join(f"|{k}|{v}|" for k, v in vars(args).items())),
    )

    stopping = {"signal": None}
    old_handlers = {}

    def _handle_stop(signum, _frame):
        stopping["signal"] = signum

    for sig in (signal.SIGTERM, signal.SIGINT):
        try:
            old_handlers[sig] = signal.getsignal(sig)
            signal.signal(sig, _handle_stop)
        except ValueError:
            pass

    summary: dict = {"run_dir": str(run_dir), "eval_returns": [], "checkpoints": []}

    with ExitStack() as resources:
        resources.callback(writer.close)
        for sig, prev in old_handlers.items():
            resources.callback(signal.signal, sig, prev)

        envs = make_mujoco_vector_env(
            args.env_id,
            args.num_envs,
            backend=args.env_backend,
            num_threads=args.env_threads,
            capture_video=args.capture_video,
            run_name=run_name,
        )
        resources.callback(envs.close)
        rollout_step = make_rollout_step(envs)

        eval_envs = make_mujoco_vector_env(
            args.env_id,
            args.eval_eps,
            backend=args.env_backend,
            num_threads=min(args.env_threads, max(1, args.eval_eps)),
            capture_video=False,
            run_name="",
        )
        resources.callback(eval_envs.close)

        assert isinstance(envs.single_action_space, gym.spaces.Box), "continuous Box action space required"
        raw_obs_shape = tuple(envs.single_observation_space.shape)
        raw_obs_dim = int(np.prod(raw_obs_shape))
        act_dim = int(np.prod(envs.single_action_space.shape))
        act_low = np.asarray(envs.single_action_space.low, dtype=np.float32).reshape(-1)
        act_high = np.asarray(envs.single_action_space.high, dtype=np.float32).reshape(-1)
        act_mid = 0.5 * (act_low + act_high)
        act_half = 0.5 * (act_high - act_low)

        obs_norm = TrackingPooledObsNorm(args.num_envs, raw_obs_shape, clip=None)
        agent = TD7CleanAgent(raw_obs_dim, act_dim, args, device)
        host_policy = agent.make_host_policy(args.num_envs)
        host_policy.refresh()
        host_policy.init_episodes(rng)

        transfer = RolloutTransfer(
            args.num_steps,
            args.num_envs,
            raw_obs_shape,
            device,
            store_transition_observations=True,
            non_blocking=True,
            fields={"observations": raw_obs_shape, "actions": (act_dim,)},
        )
        resources.callback(transfer.close)

        timer = PhaseTimer()
        start_time = time.perf_counter()
        suppress = np.zeros(args.num_envs, dtype=bool)

        def warmup_action(_obs_batch: np.ndarray) -> np.ndarray:
            raw_u = rng.uniform(-1.0, 1.0, size=(args.num_envs, act_dim)).astype(np.float32)
            return np.ascontiguousarray(act_mid + act_half * raw_u, dtype=np.float32)

        if args.stagger_phases:
            horizon = episode_horizon(args.env_id)
            phases = compute_phase_offsets(args.num_envs, horizon, args.seed)
            writer.add_text("initial_phase_offsets", ",".join(map(str, phases)))
            warm = run_phase_warmup(
                envs,
                obs_norm=obs_norm,
                act_fn=warmup_action,
                horizon=horizon,
                phase_offsets=phases,
                seed=args.seed,
                rew_norm=None,
            )
            next_obs_norm = warm.next_obs
            global_step = warm.transitions
            suppress = warm.suppress_mask
        else:
            raw_obs, _ = envs.reset(seed=args.seed)
            next_obs_norm = obs_norm.normalize(raw_obs)
            global_step = 0

        raw_obs_curr = obs_norm.raw.copy()
        agent.sync_obs_stats(obs_norm)
        writer.add_scalar("timing/warmup_s", time.perf_counter() - start_time, global_step)

        rollout_transitions = args.num_envs * args.num_steps
        num_iterations = max(0, (args.total_timesteps - global_step) // rollout_transitions)
        next_eval_step = args.eval_freq if args.eval_freq > 0 else 0
        next_ckpt_step = args.checkpoint_interval if args.checkpoint_interval > 0 else 0
        last_saved_step = -1
        train_start_time = time.perf_counter()
        train_start_step = global_step

        last_logged: dict[str, float] = {}
        last_diag: dict[str, float] = {}

        for iteration in range(1, num_iterations + 1):
            if stopping["signal"] is not None:
                break

            allow_policy = agent.replay.size >= args.learning_starts
            for step in range(args.num_steps):
                with timer.span("rollout", use_cuda=False):
                    if allow_policy:
                        obs_in = lift_obs_np(next_obs_norm, raw_obs_curr, args.obs_lift)
                        policy_action = host_policy.act_rollout(obs_in, rng, args.exploration_noise)
                    else:
                        policy_action = rng.uniform(-1.0, 1.0, size=(args.num_envs, act_dim)).astype(np.float32)
                    env_action = np.ascontiguousarray(act_mid + act_half * policy_action, dtype=np.float32)

                with timer.span("env", use_cuda=False):
                    raw_next_obs, raw_reward, terms, truncs, infos = rollout_step(env_action)

                with timer.span("rollout", use_cuda=False):
                    next_obs_norm, _ = obs_norm.normalize_step(raw_next_obs, terms, truncs, infos)
                    transfer.push(
                        step,
                        raw_reward,
                        terms,
                        truncs,
                        transition_observations=obs_norm.raw_transition,
                        observations=raw_obs_curr,
                        actions=policy_action,
                    )
                    raw_obs_curr[...] = obs_norm.raw
                    global_step += args.num_envs

                    if np.count_nonzero(terms) or np.count_nonzero(truncs):
                        boundaries = np.flatnonzero(np.logical_or(terms, truncs))
                        final_infos = infos.get("final_info", ())
                        for idx in boundaries:
                            idx_i = int(idx)
                            if idx_i < len(final_infos) and final_infos[idx_i] and "episode" in final_infos[idx_i]:
                                if suppress[idx_i]:
                                    suppress[idx_i] = False
                                else:
                                    ep_r = float(final_infos[idx_i]["episode"]["r"][0])
                                    ep_l = int(final_infos[idx_i]["episode"]["l"][0])
                                    writer.add_scalar("charts/episodic_return", ep_r, global_step)
                                    writer.add_scalar("charts/episodic_length", ep_l, global_step)
                                    if idx_i == 0:
                                        writer.add_scalar("charts/env0_return", ep_r, global_step)

            with timer.span("update"):
                batch = transfer.upload()
                s_flat = batch.fields["observations"].reshape(-1, raw_obs_dim)
                actions_te = batch.fields["actions"]
                a_flat = actions_te.reshape(-1, act_dim)
                s_next_flat = batch.transition_observations.reshape(-1, raw_obs_dim)
                r_flat = batch.rewards.reshape(-1)
                term_flat = batch.terminations.reshape(-1)
                next_a_te, has_next_te = compute_rollout_next_actions(
                    actions_te, batch.terminations, batch.truncations
                )

                agent.sync_obs_stats(obs_norm)
                prefit_ev = agent.compute_prefit_ev(s_flat, a_flat, s_next_flat, r_flat, term_flat)
                agent.replay.add_batch(
                    s_flat, a_flat, s_next_flat, r_flat, term_flat,
                    next_a_te.reshape(-1, act_dim), has_next_te.reshape(-1),
                )

                did_update = agent.replay.size >= args.learning_starts
                if did_update:
                    agent.run_updates(args.critic_updates_per_rollout)
                    host_policy.refresh()

            should_log = did_update and (
                iteration % args.log_interval_rollouts == 0 or iteration == num_iterations
            )
            should_diag = did_update and (
                iteration % args.diag_interval_rollouts == 0 or iteration == num_iterations
            )

            if should_log or should_diag:
                metric_tensors = {
                    "critic/encoder_loss": agent.metrics[0],
                    "critic/loss": agent.metrics[1],
                    "critic/q_mean": agent.metrics[2],
                    "critic/absolute_td": agent.metrics[3],
                    "critic/priority_floor_fraction": agent.metrics[4],
                    "actor/loss": agent.metrics[6],
                    "critic/prefit_ev": prefit_ev,
                }
                if args.traj_max_backup:
                    metric_tensors["leap/replay_max_frac"] = agent.metrics[8]
                if args.nonlocal_pull:
                    metric_tensors["leap/nl_jump_frac"] = agent.metrics[9]
                    metric_tensors["leap/nl_w_mean"] = agent.metrics[10]
                    metric_tensors["leap/nl_grad_ratio"] = agent.metrics[11]
                    metric_tensors["leap/tau_a"] = agent.tau_a
                if should_diag:
                    metric_tensors.update(agent.compute_diagnostics())

                gathered = gather_metrics(metric_tensors)
                for k, v in gathered.items():
                    if k != "critic/prefit_ev" and not math.isfinite(v):
                        raise FloatingPointError(f"nonfinite metric {k}: {v}")
                    writer.add_scalar(k, v, global_step)
                last_logged = gathered
                if should_diag:
                    last_diag = gathered

                elapsed = max(time.perf_counter() - train_start_time, 1e-6)
                sps = (global_step - train_start_step) / elapsed
                writer.add_scalar("charts/SPS", sps, global_step)
                writer.add_scalar("training/replay_size", agent.replay.size, global_step)
                writer.add_scalar("training/updates", agent.training_steps, global_step)
                stats = timer.summary()
                for phase_name in ("env", "rollout", "update", "eval"):
                    if phase_name in stats:
                        writer.add_scalar(f"timing/{phase_name}_s", stats[phase_name]["total_s"], global_step)
                timer.reset()

            if args.eval_freq > 0 and global_step >= next_eval_step:
                with timer.span("eval", use_cuda=False):
                    eval_metrics = evaluate_with_q_telemetry(
                        agent,
                        host_policy,
                        obs_norm,
                        eval_envs,
                        args.obs_lift,
                        act_mid,
                        act_half,
                        eval_seed=args.seed + 1000,
                        gamma=args.gamma,
                    )
                for k, v in eval_metrics.items():
                    writer.add_scalar(k, v, global_step)
                eval_ret = eval_metrics["eval/episodic_return"]
                eval_len = eval_metrics["eval/episodic_length"]
                summary["eval_returns"].append((global_step, eval_ret, eval_len))
                elapsed = max(time.perf_counter() - train_start_time, 1e-6)
                sps = (global_step - train_start_step) / elapsed
                print(
                    f"[{args.critic_arch}|b1={int(args.traj_max_backup)}|b2={int(args.nonlocal_pull)}] "
                    f"step={global_step} eval_ret={eval_ret:.1f} eval_len={eval_len:.0f} "
                    f"overest={eval_metrics['eval/q_overest_ratio']:.3f} SPS={int(sps)} "
                    f"q={last_logged.get('critic/q_mean', 0.0):.1f} "
                    f"td={last_logged.get('critic/absolute_td', 0.0):.2f}",
                    flush=True,
                )
                while next_eval_step <= global_step:
                    next_eval_step += args.eval_freq

            ckpt_due = args.checkpoint_interval > 0 and global_step >= next_ckpt_step
            if args.save_model and (ckpt_due or stopping["signal"] is not None):
                tag = "signal" if stopping["signal"] is not None else f"step_{global_step}"
                path = save_checkpoint(run_dir, agent.checkpoint_state(obs_norm, global_step, iteration), tag)
                summary["checkpoints"].append(str(path))
                last_saved_step = global_step
                while args.checkpoint_interval > 0 and next_ckpt_step <= global_step:
                    next_ckpt_step += args.checkpoint_interval

        if args.save_model and global_step != last_saved_step:
            tag = "signal" if stopping["signal"] is not None else "final"
            path = save_checkpoint(run_dir, agent.checkpoint_state(obs_norm, global_step, num_iterations), tag)
            summary["checkpoints"].append(str(path))

        summary["global_step"] = global_step
        summary["training_steps"] = agent.training_steps
        summary["replay_size"] = agent.replay.size
        summary["last_logged"] = last_logged
        summary["last_diag"] = last_diag
        summary["agent"] = agent
        summary["obs_norm"] = obs_norm
        summary["host_policy"] = host_policy

    return summary


if __name__ == "__main__":
    train(tyro.cli(Args))

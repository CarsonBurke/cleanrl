# Streaming Per-Step Online Belief Updates for Actor H_aa-BNG (v1) on TD7 Clean.
#
# Key ideas & novelty:
#   - Eliminates 2,048-step frozen-policy rollout batching: every single env tick (1 step x 16
#     envs = 16 fresh transitions), all explorers act from live GPU belief weights
#     W_{e,t} = M_t + (c_exp / sqrt(N_eff)) * L_B_t^{-T} Z_e L_A_t^{-1}, where Z_e ~ N(0, I)
#     is persistent per env across the episode (Z_0 = 0 tracks live M_t) and resampled ONLY
#     when env e resets (done_e). Every explorer tracks M_t and contracts/rotates Sigma_t^{1/2}
#     live mid-episode as an online recursive belief filter.
#   - Zero CPU weight mirroring: Z_e, W_{e,t}, batched torch.bmm policy forward, GPU-only
#     c_exp calibration, per-tick TrajectoryLAPReplayBuffer next_a_rep/has_next_a linking,
#     CUDA-graphed per-tick updates (default UTD = 4/16 = 0.25, configurable to 1.0), and
#     CUDA-graphed 6x6 H_aa curvature updates all stay on GPU (~2.8 KB H2D, 384 B D2H/tick).
#   - Supports fast Triton backends for BOTH `ln_situglu` (FastLNSiTUGLUCriticEngine) and
#     `legacy_elu`, plus compiled PyTorch `ln_elu` and `pre_ln_situglu`, `--traj-max-backup`,
#     `--explore-mode actor_bng|gauss`, and strictly 1-pass deterministic mu(s) evaluation.
#
# Hypothesis: Tightening collect -> learn -> re-collect from 2,048 steps to 16 steps while
# tracking live (M_t, Sigma_t) mid-episode accelerates early policy/belief adaptation without
# sacrificing steady-state GPU throughput.

from __future__ import annotations

from contextlib import ExitStack
from dataclasses import dataclass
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
import tyro

from cleanrl.epinet_belief.epinet_belief_v2_fast import (
    EnsembleLinear,
    FlatMasterShadowState,
    SALEEncoder,
    SiTUGLUActorLayout,
    SiTUGLUHostPolicy,
    TrackingPooledObsNorm,
    TwinQCritic,
    _actor_critic_bwd_kernel,
    _actor_critic_fwd_kernel,
    _actor_obj_grad_kernel,
    _actor_state_precomp_kernel,
    _actor_zsa_bwd_kernel,
    _actor_zsa_fwd_kernel,
    _next_pow2_min,
    _situglu_batched_bwd_dx_kernel,
    _situglu_batched_dw_sqnorm_kernel,
    _situglu_batched_fwd_kernel,
    lift_obs_np,
    lifted_obs_dim,
    save_checkpoint,
    transform_obs_torch,
)
from cleanrl.leap_bng import actor_haa_bng_v1 as haa
from cleanrl.leap_bng.actor_haa_bng_v1 import (
    ActorHAABNGOptimizer,
    _situglu_derivs,
    eval_q_bar_detached,
)
from cleanrl.leap_bng.fast_lnsituglu_critic import FastLNSiTUGLUCriticEngine
from cleanrl.leap_bng.td7_clean_v1 import (
    EnsembleLayerNorm,
    LNEluTwinQCritic,
    LNSiTUGLUTwinQCritic,
    TD7CleanAgent,
    TrajectoryLAPReplayBuffer,
    _baddbmm_detached,
    _capture_hybrid_graphs,
    _situglu_grad_mag,
    evaluate_with_q_telemetry,
    inspect_critic_health,
)
from cleanrl.shared.graph_step import ReplayWindow
from cleanrl.shared.host_actor import SITU_GLU_MEAN_SQUARE, situ_glu
from cleanrl.shared.mujoco_env import make_mujoco_vector_env, make_rollout_step
from cleanrl.shared.ppo_loop import explained_variance, gather_metrics
from cleanrl.shared.rollout_transfer import ActionTransfer
from cleanrl.shared.runtime import configure_runtime
from cleanrl.shared.staggered_envs import compute_phase_offsets, episode_horizon, run_phase_warmup
from cleanrl.shared.timing import PhaseTimer


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


@dataclass
class Args(haa.Args):
    exp_name: str = os.path.basename(__file__)[: -len(".py")]
    """experiment name"""
    critic_arch: Literal["legacy_elu", "ln_elu", "ln_situglu", "pre_ln_situglu"] = "ln_situglu"
    """Twin-Q critic architecture: ln_situglu | legacy_elu | ln_elu | pre_ln_situglu"""
    learning_starts: int = 1024
    """recorded transitions of uniform random exploration before streaming updates start"""
    updates_per_tick: int = 4
    """critic + encoder updates per env tick (4/16 = UTD 0.25; up to 16 = UTD 1.0)"""
    actor_update_freq: int = 0
    """if > 0, overrides policy_freq (actor BNG update every N critic updates)"""
    cal_freq_ticks: int = 16
    """GPU-only c_exp calibration interval in env ticks (0 disables)"""
    log_interval_ticks: int = 1280
    """scalar training log cadence in env ticks (1280 x 16 = 20,480 steps)"""
    diag_interval_ticks: int = 6400
    """critic health diagnostics cadence in env ticks (6400 x 16 = 102,400 steps)"""
    prefit_window_ticks: int = 32
    """ticks right before a log point used to accumulate honest pre-fit EV"""
    use_fast_lnsituglu: bool = True
    """use fused FP16/FP32 Triton FastLNSiTUGLUCriticEngine for ln_situglu"""
    use_curv_graph: bool = True
    """capture 6x6 H_aa curvature update in a CUDA graph"""


# ---------------------------------------------------------------------------
# Pre-LN SiTU-GLU Critic Hook + Critic Factory & Health Diagnostics
# ---------------------------------------------------------------------------


class PreLNSiTUGLUTwinQCritic(nn.Module):
    """Pre-LayerNorm SiTU-GLU Twin-Q critic: q0->LN0, LN1->q1->SiTU-GLU, LN2->q2->SiTU-GLU, q3."""

    def __init__(self, obs_dim: int, act_dim: int, zs_dim: int = 256, hdim: int = 256, m_dim: int = 160):
        super().__init__()
        self.obs_dim = int(obs_dim)
        self.act_dim = int(act_dim)
        self.zs_dim = int(zs_dim)
        self.hdim = int(hdim)
        self.m_dim = int(m_dim)
        self.q0 = EnsembleLinear(2, obs_dim + act_dim, hdim)
        self.ln0 = EnsembleLayerNorm(2, hdim)
        self.ln1 = EnsembleLayerNorm(2, 2 * zs_dim + hdim)
        self.q1 = EnsembleLinear(2, 2 * zs_dim + hdim, 2 * m_dim)
        self.ln2 = EnsembleLayerNorm(2, m_dim)
        self.q2 = EnsembleLinear(2, m_dim, 2 * m_dim)
        self.q3 = EnsembleLinear(2, m_dim, 1)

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
        g1, u1 = self.q1(self.ln1(torch.cat([h, emb], dim=-1))).chunk(2, dim=-1)
        h = situ_glu(g1, u1)
        g2, u2 = self.q2(self.ln2(h)).chunk(2, dim=-1)
        h = situ_glu(g2, u2)
        return self.q3(h).squeeze(-1).transpose(0, 1)

    def forward_detached_weights(
        self, x: torch.Tensor, a: torch.Tensor, zsa: torch.Tensor, zs: torch.Tensor
    ) -> torch.Tensor:
        batch = x.shape[0]
        sa = torch.cat([x, a], dim=-1).unsqueeze(0).expand(2, batch, -1)
        h = self.ln0.forward_detached(_baddbmm_detached(self.q0, sa))
        emb = torch.cat([zsa, zs], dim=-1).unsqueeze(0).expand(2, batch, -1)
        g1, u1 = _baddbmm_detached(self.q1, self.ln1.forward_detached(torch.cat([h, emb], dim=-1))).chunk(2, dim=-1)
        h = situ_glu(g1, u1)
        g2, u2 = _baddbmm_detached(self.q2, self.ln2.forward_detached(h)).chunk(2, dim=-1)
        h = situ_glu(g2, u2)
        return _baddbmm_detached(self.q3, h).squeeze(-1).transpose(0, 1)


def build_streaming_critic(args: Args, obs_dim: int, act_dim: int, device: torch.device) -> nn.Module:
    if args.critic_arch == "legacy_elu":
        return TwinQCritic(obs_dim, act_dim, args.zs_dim, args.critic_hidden_dim).to(device)
    if args.critic_arch == "ln_elu":
        return LNEluTwinQCritic(obs_dim, act_dim, args.zs_dim, args.critic_hidden_dim).to(device)
    if args.critic_arch == "ln_situglu":
        return LNSiTUGLUTwinQCritic(
            obs_dim, act_dim, args.zs_dim, args.critic_hidden_dim, args.critic_situglu_dim
        ).to(device)
    if args.critic_arch == "pre_ln_situglu":
        return PreLNSiTUGLUTwinQCritic(
            obs_dim, act_dim, args.zs_dim, args.critic_hidden_dim, args.critic_situglu_dim
        ).to(device)
    raise ValueError(f"unknown critic_arch: {args.critic_arch!r}")


@torch.no_grad()
def inspect_streaming_critic_health(
    critic: nn.Module, x: torch.Tensor, a: torch.Tensor, zsa: torch.Tensor, zs: torch.Tensor
) -> dict[str, torch.Tensor]:
    if not isinstance(critic, PreLNSiTUGLUTwinQCritic):
        return inspect_critic_health(critic, x, a, zsa, zs)
    batch = x.shape[0]
    sa = torch.cat([x, a], dim=-1).unsqueeze(0).expand(2, batch, -1)
    emb = torch.cat([zsa, zs], dim=-1).unsqueeze(0).expand(2, batch, -1)
    h0 = critic.ln0(critic.q0(sa))
    g1, u1 = critic.q1(critic.ln1(torch.cat([h0, emb], dim=-1))).chunk(2, dim=-1)
    d1 = _situglu_grad_mag(g1, u1)
    h1 = situ_glu(g1, u1)
    g2, u2 = critic.q2(critic.ln2(h1)).chunk(2, dim=-1)
    d2 = _situglu_grad_mag(g2, u2)
    h2 = situ_glu(g2, u2)
    q = critic.q3(h2).squeeze(-1).transpose(0, 1)
    ranks = []
    for k in range(2):
        hc = h2[k] - h2[k].mean(dim=0, keepdim=True)
        lam = torch.linalg.svdvals(hc).square()
        ranks.append(lam.sum().square() / lam.square().sum().clamp_min(1e-12))
    return {
        "critic/dead_q1_frac": (d1 < 1e-3).float().mean(),
        "critic/dead_q2_frac": (d2 < 1e-3).float().mean(),
        "critic/h2_eff_rank": 0.5 * (ranks[0] + ranks[1]),
        "critic/q_disagreement": (q[:, 0] - q[:, 1]).abs().mean(),
        "critic/h2_norm": h2.norm(dim=-1).mean(),
    }


# ---------------------------------------------------------------------------
# Per-Tick GPU Trajectory Replay Linker (Exact trajmax Linking on Every Tick)
# ---------------------------------------------------------------------------


class StreamingReplayLinker:
    """Pushes 1 tick (E transitions) into TrajectoryLAPReplayBuffer with exact next_a linking.

    On tick t:
      1. Retroactively back-patches tick (t-1)'s [next_a, has_next_a] <- [a_t, 1.0] ONLY for
         envs whose tick (t-1) did NOT terminate or truncate (prev_open[e] == 1).
      2. Inserts tick t's E transitions with [next_a = 0, has_next_a = 0] and
         not_done = 1.0 - term_t (preserving exact truncation bootstrap).
      3. Advances prev_idx <- idx_t and prev_open <- (~(term_t | trunc_t)).
    Zero CPU-GPU syncs; handles arbitrary ring wraparound cleanly for capacity >= 2 * E.
    """

    def __init__(self, replay: TrajectoryLAPReplayBuffer, num_envs: int):
        if replay.capacity < 2 * num_envs:
            raise ValueError(f"replay capacity ({replay.capacity}) must be >= 2 * num_envs ({2 * num_envs})")
        self.replay = replay
        self.num_envs = int(num_envs)
        self.device = replay.device
        self.col_na_start = 2 * replay.raw_obs_dim + replay.act_dim + 2
        self.col_na_end = self.col_na_start + replay.act_dim + 1

        self._arange_e = torch.arange(self.num_envs, device=self.device, dtype=torch.long)
        self._ones_e1 = torch.ones((self.num_envs, 1), device=self.device, dtype=torch.float32)
        self._zeros_tail = torch.zeros((self.num_envs, replay.act_dim + 1), device=self.device, dtype=torch.float32)
        self.prev_idx = torch.arange(self.num_envs, device=self.device, dtype=torch.long)
        self.prev_ptr = -1
        self.prev_open = torch.zeros(self.num_envs, device=self.device, dtype=torch.float32)

    @torch.no_grad()
    def reset(self) -> None:
        self.prev_ptr = -1
        self.prev_open.zero_()

    @torch.no_grad()
    def push_tick(
        self,
        s_raw: torch.Tensor,
        actions: torch.Tensor,
        s_next_raw: torch.Tensor,
        rewards: torch.Tensor,
        terminations: torch.Tensor,
        truncations: torch.Tensor,
    ) -> None:
        E = self.num_envs
        rep = self.replay
        cap = rep.capacity

        # 1. Back-patch tick (t-1)'s next_a and has_next_a for open (non-done) envs
        if self.prev_ptr >= 0:
            new_tail = torch.cat([actions, self._ones_e1], dim=-1)
            open_mask = self.prev_open.unsqueeze(-1) > 0.5
            if self.prev_ptr + E <= cap:
                tail_view = rep.storage[self.prev_ptr : self.prev_ptr + E, self.col_na_start : self.col_na_end]
                tail_view.copy_(torch.where(open_mask, new_tail, tail_view))
            else:
                old_tail = rep.storage.index_select(0, self.prev_idx)[:, self.col_na_start : self.col_na_end]
                rep.storage[self.prev_idx, self.col_na_start : self.col_na_end] = torch.where(
                    open_mask, new_tail, old_tail
                )

        # 2. Insert tick t's E fresh transitions with next_a=0, has_next_a=0
        not_done = (1.0 - terminations).unsqueeze(-1)
        rows = torch.cat(
            [s_raw, actions, s_next_raw, rewards.unsqueeze(-1), not_done, self._zeros_tail],
            dim=-1,
        )
        ptr = rep.ptr
        if ptr + E <= cap:
            rep.storage[ptr : ptr + E].copy_(rows)
            rep.priority[ptr : ptr + E].copy_(rep.max_priority.expand(E))
            self.prev_ptr = ptr
        else:
            idx = (ptr + self._arange_e) % cap
            rep.storage.index_copy_(0, idx, rows)
            rep.priority.index_put_((idx,), rep.max_priority.expand(E))
            self.prev_idx.copy_(idx)
            self.prev_ptr = ptr

        # 3. Advance ring state and open-episode mask
        self.prev_open.copy_(((terminations < 0.5) & (truncations < 0.5)).float())
        rep.ptr = (ptr + E) % cap
        rep.size = min(rep.size + E, cap)
        rep.last.fill_(rep.size - 1)


# ---------------------------------------------------------------------------
# Single-Packet Double-Buffered Per-Tick H2D Staging (~2.8 KB/tick)
# ---------------------------------------------------------------------------


class StreamingTickTransfer:
    """Packs all per-tick CPU->GPU fields into one double-buffered pinned ~2.8 KB copy."""

    def __init__(self, num_envs: int, raw_obs_dim: int, act_dim: int, device: torch.device, slots: int = 2):
        self.num_envs = int(num_envs)
        self.raw_obs_dim = int(raw_obs_dim)
        self.act_dim = int(act_dim)
        self.device = torch.device(device)
        self.slots = int(slots)

        E, S, A = self.num_envs, self.raw_obs_dim, self.act_dim
        n_trans = E * S
        n_next = E * S
        n_act = E * A
        # Layout: [s_trans (E*S), s_next_pol (E*S), rew (E), term (E), trunc (E), mean (S), inv_std (S), rand_act (E*A)]
        o0 = 0
        o1 = o0 + n_trans
        o2 = o1 + n_next
        o3 = o2 + E
        o4 = o3 + E
        o5 = o4 + E
        o6 = o5 + S
        o7 = o6 + S
        total = o7 + n_act

        self._host_slots = [torch.empty(total, dtype=torch.float32, pin_memory=True) for _ in range(self.slots)]
        self._events: list[torch.cuda.Event | None] = [None] * self.slots
        self._slot = 0

        self._host_views = []
        for buf in self._host_slots:
            arr = buf.numpy()
            self._host_views.append((
                arr[o0:o1].reshape(E, S),
                arr[o1:o2].reshape(E, S),
                arr[o2:o3],
                arr[o3:o4],
                arr[o4:o5],
                arr[o5:o6],
                arr[o6:o7],
                arr[o7:total].reshape(E, A),
            ))

        self._dev = torch.empty(total, dtype=torch.float32, device=self.device)
        self.dev_s_trans = self._dev[o0:o1].view(E, S)
        self.dev_s_next_pol = self._dev[o1:o2].view(E, S)
        self.dev_rew = self._dev[o2:o3]
        self.dev_term = self._dev[o3:o4]
        self.dev_trunc = self._dev[o4:o5]
        self.dev_obs_mean = self._dev[o5:o6]
        self.dev_obs_inv_std = self._dev[o6:o7]
        self.dev_rand_act = self._dev[o7:total].view(E, A)

    def upload(
        self,
        s_trans: np.ndarray,
        s_next_pol: np.ndarray,
        rewards: np.ndarray,
        terms: np.ndarray,
        truncs: np.ndarray,
        obs_mean: np.ndarray,
        obs_inv_std: np.ndarray,
        rand_act: np.ndarray | None = None,
    ) -> None:
        slot = self._slot
        ev = self._events[slot]
        if ev is not None:
            ev.synchronize()
        h_tr, h_np, h_r, h_tm, h_tc, h_m, h_is, h_ra = self._host_views[slot]
        h_tr[...] = s_trans
        h_np[...] = s_next_pol
        h_r[...] = rewards
        h_tm[...] = terms
        h_tc[...] = truncs
        h_m[...] = obs_mean
        h_is[...] = obs_inv_std
        if rand_act is not None:
            h_ra[...] = rand_act

        stream = torch.cuda.current_stream(self.device)
        self._dev.copy_(self._host_slots[slot], non_blocking=True)
        if ev is None:
            ev = torch.cuda.Event()
            self._events[slot] = ev
        ev.record(stream)
        self._slot = (slot + 1) % self.slots

    def close(self) -> None:
        for ev in self._events:
            if ev is not None:
                ev.synchronize()


# ---------------------------------------------------------------------------
# CUDA-Graphable Actor H_aa-Pullback Matrix-Normal BNG Optimizer
# ---------------------------------------------------------------------------


def _sym_eigh_jacobi(mat: torch.Tensor, sweeps: int = 5) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact CUDA-graph-safe batched symmetric Jacobi eigensolver for small [B, A, A] matrices."""
    B, A, _ = mat.shape
    M = mat.clone()
    V = torch.eye(A, device=mat.device, dtype=mat.dtype).unsqueeze(0).expand(B, A, A).clone()
    for _ in range(sweeps):
        for p in range(A - 1):
            for q in range(p + 1, A):
                app = M[:, p, p]
                aqq = M[:, q, q]
                apq = M[:, p, q]
                nz = apq.abs() > 1e-12
                safe_apq = torch.where(nz, apq, torch.ones_like(apq))
                tau = (aqq - app) / (2.0 * safe_apq)
                sign_tau = torch.where(tau >= 0.0, 1.0, -1.0)
                t = torch.where(nz, sign_tau / (tau.abs() + torch.sqrt(1.0 + tau * tau)), torch.zeros_like(tau))
                c = torch.rsqrt(1.0 + t * t)
                s = t * c
                cu = c.unsqueeze(-1)
                su = s.unsqueeze(-1)

                mp = M[:, p, :].clone()
                mq = M[:, q, :].clone()
                M[:, p, :] = cu * mp - su * mq
                M[:, q, :] = su * mp + cu * mq

                mpc = M[:, :, p].clone()
                mqc = M[:, :, q].clone()
                M[:, :, p] = cu * mpc - su * mqc
                M[:, :, q] = su * mpc + cu * mqc

                vp = V[:, :, p].clone()
                vq = V[:, :, q].clone()
                V[:, :, p] = cu * vp - su * vq
                V[:, :, q] = su * vp + cu * vq
    return M.diagonal(dim1=-2, dim2=-1), V


class StreamingActorHAABNGOptimizer(ActorHAABNGOptimizer):
    """ActorHAABNGOptimizer upgraded for CUDA-graphed 6x6 H_aa curvature updates."""

    def __init__(self, layout: SiTUGLUActorLayout, mu: nn.Parameter, args: Args, device: torch.device):
        super().__init__(layout, mu, args, device)
        self.curv_step_t = torch.zeros((), device=device, dtype=torch.int64)
        self._ones_b = torch.ones((args.batch_size, 1), device=device, dtype=torch.float32)
        self._curv_graph: torch.cuda.CUDAGraph | None = None
        self._curv_graph_replay_window: ReplayWindow | None = None
        self._curv_graph_err: str = ""
        self._eigh_fn = (
            torch.compile(_sym_eigh_jacobi, fullgraph=True, dynamic=False, options={"triton.cudagraphs": False})
            if args.compile
            else _sym_eigh_jacobi
        )

    def curvature_state_tensors(self) -> list[torch.Tensor]:
        return [
            self.tau_a,
            self.curv_step_t,
            self.metrics,
            *self.A_ema,
            *self.B_ema,
            *self.L_A,
            *self.L_B,
            *self.L_A_inv,
            *self.L_B_invT,
            *self.A_d_inv,
            *self.B_d_inv,
        ]

    def update_curvature_body(
        self,
        x: torch.Tensor,
        f_zs: torch.Tensor,
        critic: nn.Module,
        fixed_encoder: nn.Module,
        *,
        compute_align: bool = True,
    ) -> None:
        """Graph-safe curvature step (uses L_inv.T @ L_inv, GPU curv_step_t, zero CPU sync)."""
        args, B, A = self.args, x.shape[0], self.layout.act_dim
        B_h = min(args.curv_batch_size, B)
        ones = self._ones_b if B == self._ones_b.shape[0] else torch.ones((B, 1), device=x.device, dtype=x.dtype)

        with torch.no_grad():
            weights = self.split_flat(self.mu.detach())
            gu1, d1, gu2, d2, w3b = weights
            g1, u1 = F.linear(x, gu1).chunk(2, dim=-1)
            a1 = situ_glu(g1, u1)
            h1 = F.linear(a1, d1)
            g2, u2 = F.linear(h1, gu2).chunk(2, dim=-1)
            a2 = situ_glu(g2, u2)
            h2 = F.linear(a2, d2)
            h2_aug = torch.cat([h2, ones], dim=-1)
            u_pre = F.linear(h2_aug, w3b)
            x_acts = (x, a1, h1, a2, h2_aug)
            inv_b = 1.0 / B
            A_hats = [(act.T @ act) * inv_b for act in x_acts]
            dg1_f, du1_f = _situglu_derivs(g1[:B_h], u1[:B_h])
            dg2_f, du2_f = _situglu_derivs(g2[:B_h], u2[:B_h])

        with torch.enable_grad():
            a_var = u_pre[:B_h].clamp(-1.0, 1.0).detach().requires_grad_(True)
            q_bar = eval_q_bar_detached(critic, fixed_encoder, x[:B_h], a_var, f_zs[:B_h])
            (grad_a,) = torch.autograd.grad(q_bar.sum(), a_var, create_graph=True)
            H_aa = torch.stack(
                [torch.autograd.grad(grad_a[:, j].sum(), a_var, retain_graph=(j < A - 1))[0] for j in range(A)],
                dim=1,
            )

        with torch.no_grad():
            grad_a_det = grad_a.detach()
            btau = grad_a_det.square().mean().clamp_min(1e-12).sqrt().clamp_min(1e-3)
            self.tau_a.copy_(torch.where(self.tau_a <= 0.0, btau, self.tau_a))
            tau = self.tau_a.clamp_min(1e-3)

            H_neg = -0.5 * (H_aa + H_aa.transpose(-1, -2)) / tau
            evals, evecs = self._eigh_fn(H_neg)
            V = evecs * evals.clamp_min(0.0).sqrt().unsqueeze(-2)
            u_sub = u_pre[:B_h]
            active = (~(((u_sub >= 1.0) & (grad_a_det > 0.0)) | ((u_sub <= -1.0) & (grad_a_det < 0.0)))).to(x.dtype)
            V_modes = V.permute(2, 0, 1).contiguous() * active.unsqueeze(0)

            d_blocks = self._linearized_backprop(V_modes, weights, dg1_f, du1_f, dg2_f, du2_f)
            inv_bh = 1.0 / B_h
            B_hats = [
                (db.reshape(-1, db.shape[-1]).T @ db.reshape(-1, db.shape[-1])) * inv_bh for db in d_blocks
            ]

            self.curv_step_t.add_(1)
            b2 = args.beta_2
            bc2 = (1.0 - torch.exp(self.curv_step_t.to(torch.float32) * math.log(1.0 - b2))).clamp_min(1e-8)
            inv_bc2 = 1.0 / bc2
            sqrt_lam = math.sqrt(args.lam_act)
            for l, (n_out, n_in) in enumerate(self.block_dims):
                self.A_ema[l].mul_(1.0 - b2).add_(A_hats[l], alpha=b2)
                self.B_ema[l].mul_(1.0 - b2).add_(B_hats[l], alpha=b2)
                A_l, B_l = self.A_ema[l] * inv_bc2, self.B_ema[l] * inv_bc2
                pi_l = torch.sqrt(
                    (B_l.diagonal().sum() / n_out).clamp_min(1e-8) / (A_l.diagonal().sum() / n_in).clamp_min(1e-8)
                ).clamp(1e-4, 1e4)
                B_d = 0.5 * (B_l + B_l.T) + (pi_l * sqrt_lam) * self._eye_B[l]
                A_d = 0.5 * (A_l + A_l.T) + (sqrt_lam / pi_l) * self._eye_A[l]
                L_B, info_B = torch.linalg.cholesky_ex(B_d, check_errors=False)
                L_A, info_A = torch.linalg.cholesky_ex(A_d, check_errors=False)
                self.L_B[l].copy_(torch.where(info_B == 0, L_B, self.L_B[l]))
                self.L_A[l].copy_(torch.where(info_A == 0, L_A, self.L_A[l]))
                L_B_inv = torch.linalg.solve_triangular(self.L_B[l], self._eye_B[l], upper=False)
                L_A_inv = torch.linalg.solve_triangular(self.L_A[l], self._eye_A[l], upper=False)
                L_B_invT = L_B_inv.T
                self.L_B_invT[l].copy_(L_B_invT)
                self.L_A_inv[l].copy_(L_A_inv)
                self.B_d_inv[l].copy_(L_B_invT @ L_B_inv)
                self.A_d_inv[l].copy_(L_A_inv.T @ L_A_inv)

            if compute_align:
                E_modes = self._eye_act.unsqueeze(1).expand(A, B_h, A) * active.unsqueeze(0)
                e_blocks = self._linearized_backprop(E_modes, weights, dg1_f, du1_f, dg2_f, du2_f)
                tr_H_Sigma = torch.zeros(B_h, device=self.device, dtype=torch.float32)
                tr_Sigma = torch.zeros(B_h, device=self.device, dtype=torch.float32)
                for l in range(5):
                    q_x = (x_acts[l][:B_h] @ self.L_A_inv[l].T).square().sum(dim=-1)
                    tr_H_Sigma.add_(q_x * (d_blocks[l] @ self.L_B_invT[l]).square().sum(dim=(0, 2)))
                    tr_Sigma.add_(q_x * (e_blocks[l] @ self.L_B_invT[l]).square().sum(dim=(0, 2)))
                tr_H = V_modes.square().sum(dim=(0, 2))
                a_act_mean = active.sum(dim=-1).mean().clamp_min(1.0)
                iso_cost = (tr_Sigma.mean() / a_act_mean) * tr_H.mean()
                self.metrics[0].copy_(tr_H_Sigma.mean() / iso_cost.clamp_min(1e-12))

    def capture_curvature_graph(
        self, x_buf: torch.Tensor, fzs_buf: torch.Tensor, critic: nn.Module, fixed_encoder: nn.Module
    ) -> bool:
        """Capture update_curvature_body into a CUDA graph (snapshots/restores all state)."""
        state_tensors = self.curvature_state_tensors()
        snaps = [t.detach().clone() for t in state_tensors]
        rng = torch.cuda.get_rng_state(self.device)
        caller = torch.cuda.current_stream(self.device)
        stream = torch.cuda.Stream(device=self.device)
        stream.wait_stream(caller)
        captured = False
        try:
            with torch.cuda.stream(stream):
                for _ in range(3):
                    self.update_curvature_body(x_buf, fzs_buf, critic, fixed_encoder, compute_align=True)
            stream.synchronize()
            with torch.no_grad():
                for t, s in zip(state_tensors, snaps):
                    t.copy_(s)
            torch.cuda.set_rng_state(rng, self.device)
            stream.synchronize()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, stream=stream):
                self.update_curvature_body(x_buf, fzs_buf, critic, fixed_encoder, compute_align=True)
            self._curv_graph = g
            self._curv_graph_replay_window = ReplayWindow(depth=2) if torch.version.hip else None
            captured = True
        except RuntimeError as exc:
            self._curv_graph_err = str(exc)
            with torch.no_grad():
                for t, s in zip(state_tensors, snaps):
                    t.copy_(s)
            torch.cuda.set_rng_state(rng, self.device)
            self._curv_graph = None
        finally:
            stream.synchronize()
            caller.wait_stream(stream)
        return captured

    def run_curvature_step(
        self, x_buf: torch.Tensor, fzs_buf: torch.Tensor, critic: nn.Module, fixed_encoder: nn.Module
    ) -> None:
        if self._curv_graph is not None:
            if self._curv_graph_replay_window is not None:
                self._curv_graph_replay_window.replay(self._curv_graph)
            else:
                self._curv_graph.replay()
        else:
            self.update_curvature_body(x_buf, fzs_buf, critic, fixed_encoder, compute_align=True)
        self.curv_step += 1


# ---------------------------------------------------------------------------
# Live GPU Per-Env Recursive Belief Policy (Zero CPU Weight Mirroring)
# ---------------------------------------------------------------------------


class StreamingGPUActorBNGPolicy:
    """Live per-env GPU belief policy W_{e,t} = M_t + (c_exp/sqrt(N_eff)) L_B_t^{-T} Z_e L_A_t^{-1}.

    - Z_e ~ N(0, I) lives on GPU, stays persistent per env across the episode, and is resampled
      ONLY for resetting envs e > 0 (env 0 permanently keeps Z_0 = 0, tracking live mean M_t).
    - Computes all E env actions in one tiny GPU batched forward pass (~0.05 ms) via CUDA graph
      captured in exact IEEE FP32 (matches CPU SiTUGLU to < 1e-5).
    - Calibrates c_exp strictly on GPU (zero CPU roundtrips in the inner tick loop).
    - Exposes strictly 1-pass deterministic mu(s) evaluation compatible with evaluate_with_q_telemetry.
    """

    def __init__(self, agent: StreamingActorHAABNGAgent, num_envs: int, *, seed: int = 1):
        self.agent = agent
        self.layout = agent.layout
        self.bng = agent.bng
        self.mu = agent.mu
        self.device = agent.device
        self.num_envs = int(num_envs)
        self.raw_obs_dim = agent.raw_obs_dim
        self.obs_lift = agent.args.obs_lift
        self.explore_mode = agent.args.explore_mode
        self.exploration_noise = float(agent.args.exploration_noise)
        self.n_eff_act = float(agent.args.n_eff_act)
        self.inv_sqrt_neff = 1.0 / math.sqrt(self.n_eff_act)
        self.target_act_std = float(agent.args.target_act_std)

        f32 = dict(device=self.device, dtype=torch.float32)
        self._gpu_gen = torch.Generator(device=self.device).manual_seed(int(seed) + 17)
        self.z_blocks = [torch.zeros((self.num_envs, no, ni), **f32) for no, ni in self.bng.block_dims]
        self.c_exp_t = torch.tensor(float(agent.args.c_exp), **f32)
        self._cal_rate_t = torch.tensor(0.25, **f32)
        self._init_cal_rate_t = torch.tensor(0.30, **f32)
        self._did_initial_cal = False

        # Static GPU buffers for CUDA-graphed per-tick inference & online act_std telemetry
        self.s_curr_gpu = torch.zeros((self.num_envs, self.raw_obs_dim), **f32)
        self.w_env_gpu = torch.zeros((self.num_envs, self.layout.total_params), **f32)
        self.act_gpu = torch.zeros((self.num_envs, agent.act_dim), **f32)
        self._act_std_sq_sum = torch.zeros((), **f32)
        self._act_std_cnt = torch.zeros((), **f32)

        # Live 2*E (=32) recent on-policy raw state probe ring for GPU-only c_exp calibration
        self._probe_slots = max(2, math.ceil(32 / max(1, self.num_envs)))
        self._probe_ring = torch.zeros((self._probe_slots, self.num_envs, self.raw_obs_dim), **f32)
        self._probe_idx = 0

        # Strictly 1-pass CPU deterministic evaluator helper (refreshed ONLY at eval_freq)
        self._eval_host = SiTUGLUHostPolicy(
            self.layout, 1, mode="bp_ctrl", output_bound="proj_box", mu_src=self.mu
        )

        self._act_graph: torch.cuda.CUDAGraph | None = None
        self._act_graph_replay_window: ReplayWindow | None = None
        self._cal_graph: torch.cuda.CUDAGraph | None = None
        self._cal_graph_replay_window: ReplayWindow | None = None

        self.init_episodes()
        if agent.args.use_cuda_graphs:
            self._capture_act_graph()
            if self.explore_mode == "actor_bng" and self.target_act_std > 0.0 and self.num_envs > 1:
                self._capture_cal_graph()

    @torch.no_grad()
    def init_episodes(self) -> None:
        for l, (no, ni) in enumerate(self.bng.block_dims):
            self.z_blocks[l][0].zero_()
            if self.explore_mode == "actor_bng" and self.num_envs > 1:
                self.z_blocks[l][1:].normal_(0.0, 1.0, generator=self._gpu_gen)

    @torch.no_grad()
    def on_resets(self, done_env_ids: list[int] | np.ndarray) -> None:
        """Resample persistent Z_e on GPU ONLY for resetting explorer envs e > 0."""
        if self.explore_mode != "actor_bng":
            return
        exp_ids = [int(i) for i in done_env_ids if int(i) > 0]
        if not exp_ids:
            return
        idx_t = torch.tensor(exp_ids, device=self.device, dtype=torch.long)
        n = len(exp_ids)
        for l, (no, ni) in enumerate(self.bng.block_dims):
            draws = torch.empty((n, no, ni), device=self.device, dtype=torch.float32)
            draws.normal_(0.0, 1.0, generator=self._gpu_gen)
            self.z_blocks[l].index_copy_(0, idx_t, draws)

    @torch.no_grad()
    def assemble_weights(self, out: torch.Tensor | None = None) -> torch.Tensor:
        """Assemble live W_{e,t} = M_t + (c_exp/sqrt(N_eff)) * L_B_t^{-T} Z_e L_A_t^{-1} on GPU."""
        E = self.num_envs
        if self.explore_mode != "actor_bng":
            w = self.mu.detach().unsqueeze(0).expand(E, -1)
            if out is not None:
                out.copy_(w)
                return out
            return w.contiguous()

        scale = self.c_exp_t * self.inv_sqrt_neff
        dw_parts = []
        for l in range(5):
            # [no, no] @ [E, no, ni] @ [ni, ni] -> [E, no, ni]; Z_0 == 0 => dw[0] == 0
            dw = torch.matmul(torch.matmul(self.bng.L_B_invT[l], self.z_blocks[l]), self.bng.L_A_inv[l])
            if l < 4:
                dw_parts.append(dw.reshape(E, -1))
            else:
                dw_parts.append(dw[:, :, :-1].reshape(E, -1))
                dw_parts.append(dw[:, :, -1])
        dw_flat = torch.cat(dw_parts, dim=-1)
        if out is not None:
            out.copy_(self.mu.detach().unsqueeze(0))
            out.add_(dw_flat * scale)
            return out
        return self.mu.detach().unsqueeze(0) + dw_flat * scale

    @torch.no_grad()
    def _act_body(self) -> None:
        x = transform_obs_torch(self.s_curr_gpu, self.agent.obs_mean, self.agent.obs_inv_std, self.obs_lift)
        if self.explore_mode == "actor_bng":
            self.assemble_weights(out=self.w_env_gpu)
            a = self.layout.forward_per_sample(x, self.w_env_gpu, "proj_box")
            self.act_gpu.copy_(a)
            if self.num_envs > 1:
                a_mu_exp = self.layout.forward_single(x[1:], self.mu.detach(), "proj_box")
                self._act_std_sq_sum.add_((self.act_gpu[1:] - a_mu_exp).square().mean())
                self._act_std_cnt.add_(1.0)
        else:
            a_mu = self.layout.forward_single(x, self.mu.detach(), "proj_box")
            if self.exploration_noise > 0.0:
                a = (a_mu + torch.randn_like(a_mu) * self.exploration_noise).clamp(-1.0, 1.0)
            else:
                a = a_mu
            self.act_gpu.copy_(a)
            self._act_std_sq_sum.add_((self.act_gpu - a_mu).square().mean())
            self._act_std_cnt.add_(1.0)

    def _capture_act_graph(self) -> None:
        # Capture tiny inference graph in IEEE FP32 (0.6 us math, exact <1e-5 CPU SiTUGLU parity).
        prev_tf32 = torch.backends.cuda.matmul.allow_tf32
        torch.backends.cuda.matmul.allow_tf32 = False
        snaps = [self.w_env_gpu.clone(), self.act_gpu.clone(), self._act_std_sq_sum.clone(), self._act_std_cnt.clone()]
        rng = torch.cuda.get_rng_state(self.device)
        caller = torch.cuda.current_stream(self.device)
        stream = torch.cuda.Stream(device=self.device)
        stream.wait_stream(caller)
        try:
            with torch.cuda.stream(stream):
                for _ in range(3):
                    self._act_body()
            stream.synchronize()
            with torch.no_grad():
                self.w_env_gpu.copy_(snaps[0])
                self.act_gpu.copy_(snaps[1])
                self._act_std_sq_sum.copy_(snaps[2])
                self._act_std_cnt.copy_(snaps[3])
            torch.cuda.set_rng_state(rng, self.device)
            stream.synchronize()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, stream=stream):
                self._act_body()
            self._act_graph = g
            self._act_graph_replay_window = ReplayWindow(depth=2) if torch.version.hip else None
        finally:
            stream.synchronize()
            caller.wait_stream(stream)
            torch.backends.cuda.matmul.allow_tf32 = prev_tf32

    @torch.no_grad()
    def act_tick(self) -> torch.Tensor:
        """Compute live [E, act_dim] actions on GPU from s_curr_gpu (1 graph replay)."""
        if self._act_graph is not None:
            if self._act_graph_replay_window is not None:
                self._act_graph_replay_window.replay(self._act_graph)
            else:
                self._act_graph.replay()
        else:
            prev_tf32 = torch.backends.cuda.matmul.allow_tf32
            torch.backends.cuda.matmul.allow_tf32 = False
            try:
                self._act_body()
            finally:
                torch.backends.cuda.matmul.allow_tf32 = prev_tf32
        return self.act_gpu

    @torch.no_grad()
    def record_probe_state(self, s_raw_gpu: torch.Tensor) -> None:
        self._probe_ring[self._probe_idx].copy_(s_raw_gpu)
        self._probe_idx = (self._probe_idx + 1) % self._probe_slots

    @torch.no_grad()
    def _cal_body(self, *, initial_mode: bool = False) -> None:
        # Multiplicative log-space proportional control with damped gain alpha <= 0.30:
        # 5-block SiTU-GLU has local elasticity p = d(log std)/d(log c) up to ~4-5 near the
        # nonlinear knee; alpha=0.25 keeps |1 - alpha*p| < 1 (strictly stable, zero limit cycle).
        x_probe = transform_obs_torch(
            self._probe_ring.reshape(-1, self.raw_obs_dim),
            self.agent.obs_mean,
            self.agent.obs_inv_std,
            self.obs_lift,
        )
        w_all = self.assemble_weights()
        w_exp = w_all[1:]
        a_mu = self.layout.forward_single(x_probe, self.mu.detach(), "proj_box")
        a_exp = self.layout.forward_batched(x_probe, w_exp, "proj_box")
        pred_std = (a_exp - a_mu.unsqueeze(0)).square().mean().clamp_min(1e-12).sqrt()
        target = self.target_act_std
        rate = self._init_cal_rate_t if initial_mode else self._cal_rate_t
        max_step = 1.6 if initial_mode else 1.4
        min_step = 0.5 if initial_mode else 0.6
        ratio = (target / pred_std.clamp_min(1e-5)).pow(rate).clamp(min_step, max_step)
        new_c = torch.where(pred_std > 1e-5, (self.c_exp_t * ratio).clamp(0.02, 50.0), self.c_exp_t)
        self.c_exp_t.copy_(new_c)

    def _capture_cal_graph(self) -> None:
        c_snap = self.c_exp_t.clone()
        caller = torch.cuda.current_stream(self.device)
        stream = torch.cuda.Stream(device=self.device)
        stream.wait_stream(caller)
        try:
            with torch.cuda.stream(stream):
                for _ in range(3):
                    self._cal_body(initial_mode=False)
            stream.synchronize()
            with torch.no_grad():
                self.c_exp_t.copy_(c_snap)
            stream.synchronize()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, stream=stream):
                self._cal_body(initial_mode=False)
            self._cal_graph = g
            self._cal_graph_replay_window = ReplayWindow(depth=2) if torch.version.hip else None
        finally:
            stream.synchronize()
            caller.wait_stream(stream)

    @torch.no_grad()
    def calibrate_c_exp_gpu(self, *, initial: bool = False) -> None:
        """GPU-only c_exp calibration (ZERO CPU roundtrips!)."""
        if self.explore_mode != "actor_bng" or self.target_act_std <= 0.0 or self.num_envs <= 1:
            return
        if initial or not self._did_initial_cal:
            for _ in range(8):
                self._cal_body(initial_mode=True)
            self._did_initial_cal = True
            return
        if self._cal_graph is not None:
            if self._cal_graph_replay_window is not None:
                self._cal_graph_replay_window.replay(self._cal_graph)
            else:
                self._cal_graph.replay()
        else:
            self._cal_body(initial_mode=False)

    @torch.no_grad()
    def consume_act_std_tensor(self) -> torch.Tensor:
        """Return GPU scalar RMS rollout act_std over the log window and reset accumulators."""
        val = (self._act_std_sq_sum / self._act_std_cnt.clamp_min(1.0)).clamp_min(0.0).sqrt()
        self._act_std_sq_sum.zero_()
        self._act_std_cnt.zero_()
        return val

    # ---- Strictly 1-Pass Deterministic Evaluation Interface ---------------

    @torch.no_grad()
    def sync_eval_weights(self) -> None:
        self._eval_host.refresh()

    def exploiter_weights(self) -> np.ndarray:
        return self._eval_host.exploiter_weights()

    def forward_single(self, x: np.ndarray, w_flat: np.ndarray | None = None) -> np.ndarray:
        return self._eval_host.forward_single(x, w_flat)


# ---------------------------------------------------------------------------
# Streaming Actor H_aa-BNG Agent (Fast Triton ln_situglu + legacy_elu + PyTorch)
# ---------------------------------------------------------------------------


def _choose_streaming_block_size(updates_per_tick: int, policy_freq: int, curv_freq: int, target_rate: int) -> int:
    """Choose the largest per-tick CUDA graph block size aligned to policy_freq, curv_freq, and target_rate."""
    u = max(1, int(updates_per_tick))
    pf = max(1, int(policy_freq))
    cf = max(1, int(curv_freq))
    tr = max(1, int(target_rate))
    curv_period = cf * pf
    cand = math.gcd(u, curv_period)
    if tr % cand == 0 and cand >= pf and cand % pf == 0:
        return cand
    if u >= pf and u % pf == 0 and u <= curv_period and tr % u == 0:
        return u
    if pf <= u and tr % pf == 0:
        return pf
    return 1


class StreamingActorHAABNGAgent(TD7CleanAgent):
    """Streaming TD7 + Actor H_aa-BNG agent with fused Triton ln_situglu & legacy_elu engines."""

    def __init__(self, raw_obs_dim: int, act_dim: int, args: Args, device: torch.device):
        if args.actor_update_freq > 0:
            args.policy_freq = int(args.actor_update_freq)

        self.args = args
        self.device = device
        self.raw_obs_dim = int(raw_obs_dim)
        self.obs_dim = lifted_obs_dim(self.raw_obs_dim, args.obs_lift)
        self.act_dim = int(act_dim)

        # Single SiTU-GLU + ProjectedBoxClamp actor
        self.layout = SiTUGLUActorLayout(self.obs_dim, self.act_dim, args.actor_hidden_dim)
        self.mu = nn.Parameter(self.layout.init_single(device, readout_gain=args.readout_init_gain))
        self.actor_target_w = self.mu.detach().clone()

        # SALE encoder + Twin-Q critic (supports ln_situglu, legacy_elu, ln_elu, pre_ln_situglu)
        self.encoder = SALEEncoder(self.obs_dim, self.act_dim, args.zs_dim, args.critic_hidden_dim).to(device)
        self.fixed_encoder = SALEEncoder(self.obs_dim, self.act_dim, args.zs_dim, args.critic_hidden_dim).to(device)
        self.fixed_encoder_target = SALEEncoder(self.obs_dim, self.act_dim, args.zs_dim, args.critic_hidden_dim).to(device)
        self.critic = build_streaming_critic(args, self.obs_dim, self.act_dim, device)
        self.critic_target = build_streaming_critic(args, self.obs_dim, self.act_dim, device)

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
        self.metrics = torch.zeros(12, **f32)
        self.training_steps = 0
        self._actor_steps_since_curv = 0

        self.graph_block_size = _choose_streaming_block_size(
            args.updates_per_tick, args.policy_freq, args.curv_freq, args.target_update_rate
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
        self.use_fast_lnsituglu = (
            self.use_triton_encoder
            and args.use_fast_lnsituglu
            and args.critic_arch == "ln_situglu"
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

        self._prefit_ev_compiled = self._compute_prefit_ev_fn
        self._prefit_pair_compiled = self._compute_prefit_pair_fn
        self._init_streaming_engine(maybe_compile)

    def _alloc_situglu_actor_scratch(self) -> None:
        device, B, L = self.device, self._B, self.layout
        H, M_B, A = L.hidden_dim, L.branch_hidden, self.act_dim
        f32 = dict(device=device, dtype=torch.float32)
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
        self._act_grad_buf = torch.zeros(L.total_params, **f32)

    def _init_streaming_engine(self, maybe_compile) -> None:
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

        # 1. SALE Encoder (fast FP16 Triton across ALL critic architectures when dims=256)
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

        # 2. Critic + Actor Half-B Engine
        self.fast_lnsituglu: FastLNSiTUGLUCriticEngine | None = None
        if self.use_triton_critic:
            self.critic_opt = FlatMasterShadowState(self.critic, lr=args.critic_lr)
            self.actor_opt = None
            custom_objs.append(self.critic_opt)
            self._fenc_zsa1w_bf = torch.empty_like(self.fixed_encoder.zsa1.weight, dtype=torch.float16)
            self._fenc_zsa2w_bf = torch.empty_like(self.fixed_encoder.zsa2.weight, dtype=torch.float16)
            self._fenc_zsa2b_bf = torch.empty_like(self.fixed_encoder.zsa2.bias, dtype=torch.float16)
            self._fenc_zsa3w_bf = torch.empty_like(self.fixed_encoder.zsa3.weight, dtype=torch.float16)
            self._fenc_zsa3b_bf = torch.empty_like(self.fixed_encoder.zsa3.bias, dtype=torch.float16)
            self._sync_fixed_encoder_shadows()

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
            self._dummy_f32 = torch.zeros(1, **f32)
            self._dummy_f16 = torch.zeros(1, **bf)
            self._alloc_situglu_actor_scratch()

            self._precompute_single = maybe_compile(self._precompute_triton_fn)
            self._precompute_block = maybe_compile(self._precompute_triton_fn)
            if args.nonlocal_pull:
                self._nl_triton_compiled = maybe_compile(self._nl_triton_math_fn)
        elif self.use_fast_lnsituglu:
            self.fast_lnsituglu = FastLNSiTUGLUCriticEngine(
                self.critic,
                batch_size=B,
                lr=args.critic_lr,
                critic_target=self.critic_target,
                fixed_encoder=self.fixed_encoder,
                max_precompute_rows=max(self.graph_block_size * B, 16 * B),
            )
            self.critic_opt = self.fast_lnsituglu.critic_opt
            self.actor_opt = None
            custom_objs.append(self.critic_opt)
            self._ab_da_all = torch.zeros(B, A, **f32)
            self._alloc_situglu_actor_scratch()

            self._pre_fast_a_single = maybe_compile(self._precompute_fast_ln_part_a)
            self._pre_fast_c_single = maybe_compile(self._precompute_fast_ln_part_c)
            self._pre_fast_a_block = maybe_compile(self._precompute_fast_ln_part_a)
            self._pre_fast_c_block = maybe_compile(self._precompute_fast_ln_part_c)
            if args.nonlocal_pull:
                self._nl_triton_compiled = maybe_compile(self._nl_triton_math_fn)
        else:
            self.critic_opt = None
            self.actor_opt = None
            self.critic_optimizer = torch.optim.Adam(self.critic.parameters(), lr=args.critic_lr, fused=True)
            torch_opts.append(self.critic_optimizer)

            self._precompute_single = maybe_compile(self._precompute_pt_fn)
            self._precompute_block = maybe_compile(self._precompute_pt_fn)
            self._critic_loss_compiled = maybe_compile(self._critic_online_loss_fn)
            self._actor_fwd_compiled = maybe_compile(self._actor_fwd_fn)
            self._actor_q_only_compiled = maybe_compile(self._actor_q_only_fn)
            if args.nonlocal_pull:
                self._nl_pt_compiled = maybe_compile(self._nl_pt_combine_fn)

        # 3. Actor H_aa-BNG Optimizer + Static Curvature Buffers
        self.bng = StreamingActorHAABNGOptimizer(self.layout, self.mu, args, device)
        self._curv_x = torch.zeros(B, self.obs_dim, **f32)
        self._curv_fzs = torch.zeros(B, args.zs_dim, **f32)

        # 4. Build Step & Block Callables + Capture Update & Curvature CUDA Graphs
        self._step_critic = self._make_streaming_single_step(update_actor=False)
        self._step_both = self._make_streaming_single_step(update_actor=True)
        self._step_block = self._make_streaming_block_step(self.graph_block_size)

        if args.use_cuda_graphs:
            state_tensors = [
                self.replay.priority,
                self.replay.max_priority,
                self.running_max,
                self.running_min,
                self.tau_a,
                self.metrics,
                self._curv_x,
                self._curv_fzs,
                *self.bng.state_tensors(),
            ]
            step_fns = [self._step_critic, self._step_both]
            if self.graph_block_size > 1:
                step_fns.append(self._step_block)
            self._graphs = _capture_hybrid_graphs(step_fns, custom_objs, torch_opts, state_tensors, warmup=3)
            self._replay_window = ReplayWindow(depth=2) if torch.version.hip else None
        else:
            self._graphs = None
            self._replay_window = None

        self.curv_graph_captured = False
        if args.use_cuda_graphs and args.use_curv_graph:
            self.curv_graph_captured = self.bng.capture_curvature_graph(
                self._curv_x, self._curv_fzs, self.critic, self.fixed_encoder
            )

    # ---- FastLNSiTUGLU Precompute & Actor Step ----------------------------

    def _precompute_fast_ln_part_a(
        self,
        s_raw: torch.Tensor,
        a: torch.Tensor,
        s_next_raw: torch.Tensor,
        next_a_rep: torch.Tensor,
        noise_1: torch.Tensor,
        noise_2: torch.Tensor,
    ):
        args = self.args
        x = transform_obs_torch(s_raw, self.obs_mean, self.obs_inv_std, args.obs_lift)
        x_next = transform_obs_torch(s_next_raw, self.obs_mean, self.obs_inv_std, args.obs_lift)

        with torch.autocast("cuda", dtype=torch.float16):
            ft_zs = self.fixed_encoder_target.zs(x_next)
            f_zs = self.fixed_encoder.zs(x)
            f_zsa = self.fixed_encoder.zsa(f_zs, a)

            next_mu = self.actor_target_eval(x_next)
            eps_1 = (noise_1 * args.target_policy_noise).clamp(-args.noise_clip, args.noise_clip)
            next_a_mu = (next_mu + eps_1).clamp(-1.0, 1.0)
            if args.traj_max_backup:
                eps_2 = (noise_2 * args.target_policy_noise).clamp(-args.noise_clip, args.noise_clip)
                next_a_r = (next_a_rep + eps_2).clamp(-1.0, 1.0)
                n_rows = x_next.shape[0]
                ft_zsa_both = self.fixed_encoder_target.zsa(
                    torch.cat([ft_zs, ft_zs], dim=0), torch.cat([next_a_mu, next_a_r], dim=0)
                ).view(2, n_rows, 256)
                a_cand_bf = torch.stack([next_a_mu, next_a_r], dim=0).clamp(-65000.0, 65000.0).half().contiguous()
                ft_zsa_cand_bf = ft_zsa_both.clamp(-65000.0, 65000.0).half().contiguous()
            else:
                a_cand_bf = next_a_mu.clamp(-65000.0, 65000.0).half().contiguous()
                ft_zsa_cand_bf = self.fixed_encoder_target.zsa(ft_zs, next_a_mu).clamp(-65000.0, 65000.0).half().contiguous()

        x_bf = x.clamp(-65000.0, 65000.0).half().contiguous()
        a_bf = a.clamp(-65000.0, 65000.0).half().contiguous()
        xn_bf = x_next.clamp(-65000.0, 65000.0).half().contiguous()
        ft_zs_bf = ft_zs.clamp(-65000.0, 65000.0).half().contiguous()
        f_zs_bf = f_zs.clamp(-65000.0, 65000.0).half().contiguous()
        f_zsa_bf = f_zsa.clamp(-65000.0, 65000.0).half().contiguous()
        sa_emb = torch.cat([x_bf, a_bf, f_zsa_bf, f_zs_bf], dim=-1)
        oano = torch.cat([x_bf, a_bf, xn_bf], dim=-1)
        return sa_emb, oano, x, x_bf, a.contiguous(), f_zs_bf, f_zsa_bf, xn_bf, a_cand_bf, ft_zsa_cand_bf, ft_zs_bf

    def _precompute_fast_ln_part_c(
        self,
        q_cand: torch.Tensor,
        r: torch.Tensor,
        not_done: torch.Tensor,
        has_next_a: torch.Tensor,
        min_target: torch.Tensor,
        max_target: torch.Tensor,
    ):
        args = self.args
        if args.traj_max_backup:
            q_next_mu, q_next_rep = q_cand[0], q_cand[1]
            valid = has_next_a > 0.5
            q_next = torch.where(valid, torch.maximum(q_next_mu, q_next_rep), q_next_mu)
            valid_f = valid.float()
            replay_max_frac = ((q_next_rep > q_next_mu).float() * valid_f).sum() / valid_f.sum().clamp_min(1.0)
        else:
            q_next = q_cand
            replay_max_frac = torch.zeros((), device=q_cand.device, dtype=torch.float32)
        q_targ_next = q_next.clamp(min_target, max_target)
        q_targ = (r + args.gamma * not_done * q_targ_next).squeeze(-1)
        return q_targ, replay_max_frac, q_targ.max(), q_targ.min()

    def _run_actor_half_a_fwd(self, x_sl: torch.Tensor) -> None:
        B, L, S, A = self._B, self.layout, self.obs_dim, self.act_dim
        sit_blk = 32 if (B % 32 == 0) else 16
        sl = L.slices
        _situglu_batched_fwd_kernel[(1, B // sit_blk)](
            x_sl, self.mu, self._aa_g1, self._aa_u1, self._aa_a1, self._aa_h1,
            self._aa_g2, self._aa_u2, self._aa_a2, self._aa_h2, self._aa_u, self._aa_a,
            IS_PROJ_BOX=True, B=B, P_DIM=L.total_params, S_DIM=S, S_PAD=self._S_PAD,
            H_DIM=L.hidden_dim, H_PAD=self._H_PAD, M_DIM=L.branch_hidden, M_PAD=self._M_PAD,
            A_DIM=A, A_PAD=self._A_PAD, OFF_G1=sl["g1"].start, OFF_U1=sl["u1"].start, OFF_D1=sl["d1"].start,
            OFF_G2=sl["g2"].start, OFF_U2=sl["u2"].start, OFF_D2=sl["d2"].start,
            OFF_W3=sl["w3"].start, OFF_B3=sl["b3"].start, BLOCK_B=sit_blk, num_warps=4,
        )

    def _run_actor_half_a_bwd_and_bng(
        self, x_sl: torch.Tensor, fzs_bf_sl: torch.Tensor, da_in: torch.Tensor, *, record_metrics: bool
    ) -> None:
        B, L, S, A = self._B, self.layout, self.obs_dim, self.act_dim
        sit_blk = 32 if (B % 32 == 0) else 16
        sl = L.slices
        _situglu_batched_bwd_dx_kernel[(1, B // sit_blk)](
            da_in, self._aa_u, self._aa_a, self._aa_g2, self._aa_u2, self._aa_g1, self._aa_u1,
            self.mu, self._aa_du, self._aa_dh2, self._aa_dg2, self._aa_du2, self._aa_dh1, self._aa_dg1,
            self._aa_du1, self._act_sqnorm, IS_PROJ_BOX=True, B=B, P_DIM=L.total_params,
            H_DIM=L.hidden_dim, H_PAD=self._H_PAD, M_DIM=L.branch_hidden, M_PAD=self._M_PAD,
            A_DIM=A, A_PAD=self._A_PAD, OFF_D1=sl["d1"].start, OFF_G2=sl["g2"].start, OFF_U2=sl["u2"].start,
            OFF_D2=sl["d2"].start, OFF_W3=sl["w3"].start, BLOCK_B=sit_blk, num_warps=4,
        )
        _situglu_batched_dw_sqnorm_kernel[(1, 7)](
            x_sl, self._aa_a1, self._aa_h1, self._aa_a2, self._aa_h2, self._aa_dg1, self._aa_du1, self._aa_dh1,
            self._aa_dg2, self._aa_du2, self._aa_dh2, self._aa_du, self._act_grad_buf, self._act_sqnorm,
            B=B, DW_K=self._DW_K, P_DIM=L.total_params, S_DIM=S, S_PAD=self._S_PAD,
            H_DIM=L.hidden_dim, H_PAD=self._H_PAD, M_DIM=L.branch_hidden, M_PAD=self._M_PAD,
            A_DIM=A, A_PAD=self._A_PAD, OFF_G1=sl["g1"].start, OFF_U1=sl["u1"].start, OFF_D1=sl["d1"].start,
            OFF_G2=sl["g2"].start, OFF_U2=sl["u2"].start, OFF_D2=sl["d2"].start,
            OFF_W3=sl["w3"].start, OFF_B3=sl["b3"].start, num_warps=4,
        )
        self.bng.apply_mean_step(self._act_grad_buf)
        if record_metrics:
            self._curv_x.copy_(x_sl)
            self._curv_fzs.copy_(fzs_bf_sl.float())

    def _run_actor_step_legacy_triton(
        self, x_sl, x_bf_sl, a_rep_sl, fzs_bf_sl, fzsa_bf_sl, zsa1_base_sl, *, record_metrics: bool
    ) -> None:
        args, B, S, A = self.args, self._B, self.obs_dim, self.act_dim
        n_blk_b, SA = B // 16, S + A
        cv, cm = self.critic_opt.shadow_views, self.critic_opt.master_views

        self._run_actor_half_a_fwd(x_sl)
        _actor_state_precomp_kernel[(n_blk_b,)](
            x_bf_sl, fzs_bf_sl, cv["q0.weight"], cv["q0.bias"], cv["q1.weight"], cv["q1.bias"],
            self._dummy_f16, self._dummy_f16, self._ab_q0x, self._ab_q1zs, self._dummy_f32, self.metrics,
            HAS_EPINET=False, USE_PHI=False, RECORD_METRICS=record_metrics,
            B=B, S_DIM=S, S_PAD=self._S_PAD, SA_DIM=SA, EPI_IN_DIM=SA, BLOCK_B=16, num_warps=8,
        )
        _actor_zsa_fwd_kernel[(n_blk_b,)](
            self._aa_a, zsa1_base_sl, self._fenc_zsa1w_bf, self._fenc_zsa2w_bf, self._fenc_zsa2b_bf,
            self._fenc_zsa3w_bf, self._fenc_zsa3b_bf, self._ab_zp1, self._ab_zh1, self._ab_zp2,
            self._ab_zh2, self._ab_zsa, B=B, A_DIM=A, A_PAD=self._A_PAD, ZSA_IN_DIM=self._ZSA_IN_DIM,
            BLOCK_B=16, num_warps=8,
        )
        _actor_critic_fwd_kernel[(2, n_blk_b)](
            self._aa_a, self._ab_zsa, self._ab_q0x, self._ab_q1zs, cv["q0.weight"], cv["q1.weight"],
            cv["q2.weight"], cv["q2.bias"], cm["q3.weight"], cm["q3.bias"], self._ab_p0, self._ab_d0i,
            self._ab_h0, self._ab_p1, self._ab_h1, self._ab_p2, self._ab_h2, self._ab_q,
            N=B, B=B, S_DIM=S, A_DIM=A, A_PAD=self._A_PAD, SA_DIM=SA, BLOCK_B=16, num_warps=8, num_stages=2,
        )
        _actor_obj_grad_kernel[(n_blk_b,)](
            self._ab_q, self._dummy_f32, self._aa_a, self._dummy_f32, self._dummy_f32, self._dummy_f32,
            self._ab_dq, self._dummy_f32, self._dummy_f32, self.metrics, 0.0, 1.0, 0.0,
            MODE=0, K_MODES=1, RECORD_METRICS=record_metrics, B=B, A_DIM=A, A_PAD=self._A_PAD,
            DZ=1, DZ_PAD=16, BLOCK_B=16, num_warps=4,
        )
        _actor_critic_bwd_kernel[(2, n_blk_b)](
            cv["q0.weight"], cv["q1.weight"], cv["q2.weight"], cm["q3.weight"], self._ab_p0, self._ab_d0i,
            self._ab_h0, self._ab_p1, self._ab_p2, self._ab_dq, self._ab_dp2, self._ab_dp1, self._ab_dp0,
            self._ab_dzsa, self._ab_daq, N=B, B=B, S_DIM=S, A_DIM=A, A_PAD=self._A_PAD, SA_DIM=SA,
            BLOCK_B=16, num_warps=8, num_stages=2,
        )
        _actor_zsa_bwd_kernel[(n_blk_b,)](
            self._fenc_zsa3w_bf, self._fenc_zsa2w_bf, self._fenc_zsa1w_bf, self._ab_zp2, self._ab_zp1,
            self._ab_dzsa, self._ab_daq, self._ab_dzp2, self._ab_dzp1, self._ab_da_all, SUM_WITH_Q=True,
            N=B, B=B, A_DIM=A, A_PAD=self._A_PAD, ZSA_IN_DIM=self._ZSA_IN_DIM, BLOCK_B=16, num_warps=8, num_stages=2,
        )
        self.bng.update_tau_a_from_da(self._ab_da_all)
        if args.nonlocal_pull:
            _actor_critic_fwd_kernel[(2, n_blk_b)](
                a_rep_sl, fzsa_bf_sl, self._ab_q0x, self._ab_q1zs, cv["q0.weight"], cv["q1.weight"],
                cv["q2.weight"], cv["q2.bias"], cm["q3.weight"], cm["q3.bias"], self._ab_p0, self._ab_d0i,
                self._ab_h0, self._ab_p1, self._ab_h1, self._ab_p2, self._ab_h2, self._ab_q_rep,
                N=B, B=B, S_DIM=S, A_DIM=A, A_PAD=self._A_PAD, SA_DIM=SA, BLOCK_B=16, num_warps=8, num_stages=2,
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
        self._run_actor_half_a_bwd_and_bng(x_sl, fzs_bf_sl, self._ab_da_all, record_metrics=record_metrics)

    def _run_actor_step_fast_lnsituglu(
        self, x_sl, x_bf_sl, a_rep_sl, fzs_bf_sl, fzsa_bf_sl, *, record_metrics: bool
    ) -> None:
        self._run_actor_half_a_fwd(x_sl)
        q_0, da_q = self.fast_lnsituglu.actor_half_b(
            x_bf_sl, self._aa_a, fzs_bf_sl, zsa1_base=None, metrics=self.metrics, record_metrics=record_metrics
        )
        self.bng.update_tau_a_from_da(da_q)
        if self.args.nonlocal_pull:
            q_rep = self.fast_lnsituglu.actor_eval_q_reuse_state(a_rep_sl, fzsa_bf_sl)
            da_total, new_tau, loss_nl, jump_frac, w_mean, grad_ratio = self._nl_triton_compiled(
                q_rep, q_0, self._aa_a, a_rep_sl, da_q, self.tau_a
            )
            self.tau_a.copy_(new_tau)
            self._ab_da_all.copy_(da_total)
            da_use = self._ab_da_all
            if record_metrics:
                self.metrics[6].add_(loss_nl)
                self.metrics[9].copy_(jump_frac)
                self.metrics[10].copy_(w_mean)
                self.metrics[11].copy_(grad_ratio)
        else:
            da_use = da_q
        self._run_actor_half_a_bwd_and_bng(x_sl, fzs_bf_sl, da_use, record_metrics=record_metrics)

    def _run_pt_online_step(self, ind, x, a, f_zs, f_zsa, q_targ, update_actor: bool, record_metrics: bool) -> None:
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
            a_0 = self._actor_fwd_compiled(x)
            a_leaf = a_0.detach().requires_grad_(True)
            loss_q, q_bar_0 = self._actor_q_only_compiled(a_leaf, x, f_zs)
            (da_q,) = torch.autograd.grad(loss_q, (a_leaf,))
            self.bng.update_tau_a_from_da(da_q)
            if args.nonlocal_pull:
                with torch.no_grad():
                    da_total, new_tau, loss_nl, jf, wm, gr = self._nl_pt_compiled(
                        x, a, f_zsa, f_zs, a_0.detach(), q_bar_0, da_q, self.tau_a
                    )
                    self.tau_a.copy_(new_tau)
                    if record_metrics:
                        self.metrics[6].copy_(loss_q.detach() + loss_nl)
                        self.metrics[9].copy_(jf)
                        self.metrics[10].copy_(wm)
                        self.metrics[11].copy_(gr)
            else:
                da_total = da_q
                if record_metrics:
                    self.metrics[6].copy_(loss_q.detach())
            (g_flat,) = torch.autograd.grad(a_0, (self.mu,), grad_outputs=(da_total,))
            self.bng.apply_mean_step(g_flat)
            if record_metrics:
                self._curv_x.copy_(x)
                self._curv_fzs.copy_(f_zs)

    # ---- Step & Block Builders (CUDA-Graph Capturable) --------------------

    def _make_streaming_single_step(self, update_actor: bool):
        B = self.args.batch_size
        args = self.args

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
                        self._run_actor_step_legacy_triton(
                            x, x_bf, a_c, fzs_bf, fzsa_bf, zsa1_base, record_metrics=True
                        )
            elif self.use_fast_lnsituglu:
                with torch.no_grad():
                    sa_emb, oano, x, x_bf, a_c, fzs_bf, fzsa_bf, xn_bf, a_cand_bf, ft_zsa_bf, ft_zs_bf = (
                        self._pre_fast_a_single(s_raw, a, s_next_raw, next_a, n1, n2)
                    )
                    q_cand = self.fast_lnsituglu.precompute_target_qmin(xn_bf, a_cand_bf, ft_zsa_bf, ft_zs_bf)
                    qt, rmax_frac, qt_max, qt_min = self._pre_fast_c_single(
                        q_cand, r, nd, has_next_a, self.min_target, self.max_target
                    )
                    torch.maximum(self.running_max, qt_max, out=self.running_max)
                    torch.minimum(self.running_min, qt_min, out=self.running_min)
                    self.metrics[8].copy_(rmax_frac)
                    self._run_enc_step_triton(oano, 1, log_loss=True)
                    self.encoder_opt.advance_step(1)
                    self.fast_lnsituglu.critic_step(
                        sa_emb, qt, 1,
                        ind=ind, priority=self.replay.priority, max_priority=self.replay.max_priority,
                        metrics=self.metrics, min_priority=args.min_priority, lap_alpha=args.lap_alpha,
                        record_metrics=True,
                    )
                    self.fast_lnsituglu.advance_step(1)
                    if update_actor:
                        self._run_actor_step_fast_lnsituglu(x, x_bf, a_c, fzs_bf, fzsa_bf, record_metrics=True)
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

    def _make_streaming_block_step(self, block_size: int):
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
                            self._run_actor_step_legacy_triton(
                                x_all[sl], x_bf_all[sl], a_c_all[sl],
                                fzs_bf_all[sl], fzsa_bf_all[sl], zsa1_base_all[sl],
                                record_metrics=(act_idx == n_act_steps),
                            )

                    self.critic_opt.advance_step(block_size)
                    cur.wait_event(self._enc_join_evt)
                    del oano_all
            elif self.use_fast_lnsituglu:
                with torch.no_grad():
                    sa_emb_all, oano_all, x_all, x_bf_all, a_c_all, fzs_bf_all, fzsa_bf_all, xn_bf, a_cand_bf, ft_zsa_bf, ft_zs_bf = (
                        self._pre_fast_a_block(s_raw, a_all, s_next_raw, next_a_all, n1_all, n2_all)
                    )
                    q_cand = self.fast_lnsituglu.precompute_target_qmin(xn_bf, a_cand_bf, ft_zsa_bf, ft_zs_bf)
                    qt_all, rmax_frac, qt_max, qt_min = self._pre_fast_c_block(
                        q_cand, r_all, nd_all, has_na_all, self.min_target, self.max_target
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
                        self.fast_lnsituglu.critic_step(
                            sa_emb_all[sl], qt_all[sl], i + 1,
                            ind=ind_all[sl], priority=self.replay.priority, max_priority=self.replay.max_priority,
                            metrics=self.metrics, min_priority=args.min_priority, lap_alpha=args.lap_alpha,
                            record_metrics=(i == block_size - 1),
                        )
                        if (i + 1) % pf == 0:
                            act_idx += 1
                            self._run_actor_step_fast_lnsituglu(
                                x_all[sl], x_bf_all[sl], a_c_all[sl], fzs_bf_all[sl], fzsa_bf_all[sl],
                                record_metrics=(act_idx == n_act_steps),
                            )

                    self.fast_lnsituglu.advance_step(block_size)
                    cur.wait_event(self._enc_join_evt)
                    del oano_all
            else:
                with torch.no_grad():
                    qt_all, rmax_frac, oano_all, x_all, x_next_all, a_c_all, fzs_all, fzsa_all, qt_max, qt_min = (
                        self._precompute_block(
                            s_raw, a_all, s_next_raw, r_all, nd_all, next_a_all, has_na_all,
                            n1_all, n2_all, self.min_target, self.max_target,
                        )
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

    # ---- Hard Update, Pre-Fit EV, Diagnostics & Streaming Update Runner ---

    @torch.no_grad()
    def sync_all_shadows(self) -> None:
        if self.use_triton_encoder:
            self.encoder_opt.sync_shadow_from_master()
        if self.use_triton_critic:
            self.critic_opt.sync_shadow_from_master()
            self._sync_fixed_encoder_shadows()
        elif self.use_fast_lnsituglu:
            self.fast_lnsituglu.sync_all_shadows()

    @torch.no_grad()
    def hard_update(self) -> None:
        for dst, src in self._hard_updates:
            torch._foreach_copy_(dst, src)
        if self.use_triton_critic:
            self._sync_fixed_encoder_shadows()
        elif self.use_fast_lnsituglu:
            self.fast_lnsituglu.target_shadow.sync_from_module()
            self.fast_lnsituglu.fenc_shadow.sync_from_module()
        self.actor_target_w.copy_(self.mu.detach())
        self.replay.max_priority.copy_(self.replay.priority.max().clamp_min(1.0))
        self.max_target.copy_(self.running_max)
        self.min_target.copy_(self.running_min)

    def _compute_prefit_pair_fn(
        self,
        s_raw: torch.Tensor,
        actions: torch.Tensor,
        s_next_raw: torch.Tensor,
        rewards: torch.Tensor,
        terminations: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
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
        return q_pred, q_targ

    @torch.no_grad()
    def compute_prefit_pair(
        self,
        s_raw: torch.Tensor,
        actions: torch.Tensor,
        s_next_raw: torch.Tensor,
        rewards: torch.Tensor,
        terminations: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return self._prefit_pair_compiled(s_raw, actions, s_next_raw, rewards, terminations)

    @torch.no_grad()
    def compute_diagnostics(self, num_states: int = 512) -> dict[str, torch.Tensor]:
        n = min(num_states, max(1, self.replay.size))
        idx = torch.randint(0, max(1, self.replay.size), (n,), device=self.device)
        batch = self.replay.storage.index_select(0, idx)
        s_raw, a_rep, _, _, _, _, _ = self.replay.split(batch)
        x = transform_obs_torch(s_raw, self.obs_mean, self.obs_inv_std, self.args.obs_lift)
        zs = self.fixed_encoder.zs(x)
        zsa = self.fixed_encoder.zsa(zs, a_rep)
        return inspect_streaming_critic_health(self.critic, x, a_rep, zsa, zs)

    def ensure_initial_curvature(self) -> None:
        if self.bng.curv_step == 0 and self.replay.size >= self.args.batch_size:
            with torch.no_grad():
                s_raw = self.replay.split(self.replay.sample_graph_safe(self.args.batch_size)[1])[0]
                x = transform_obs_torch(s_raw, self.obs_mean, self.obs_inv_std, self.args.obs_lift)
                f_zs = self.fixed_encoder.zs(x)
                self._curv_x.copy_(x)
                self._curv_fzs.copy_(f_zs)
            self.bng.run_curvature_step(self._curv_x, self._curv_fzs, self.critic, self.fixed_encoder)

    def run_updates(self, num_updates: int) -> bool:
        """Run `num_updates` critic/encoder steps + aligned actor BNG & curvature steps.

        Returns True iff curvature was updated during this call.
        """
        curv_updated = False
        if self.bng.curv_step == 0 and self.replay.size >= self.args.batch_size:
            self.ensure_initial_curvature()
            curv_updated = True

        remaining = int(num_updates)
        rate = self.args.target_update_rate
        pf = self.args.policy_freq
        cf = self.args.curv_freq
        bs = self.graph_block_size
        act_per_blk = bs // pf

        while remaining > 0:
            until_hard = rate - (self.training_steps % rate)
            until_curv = cf - self._actor_steps_since_curv
            can_block = (
                bs > 1
                and remaining >= bs
                and until_hard >= bs
                and (self.training_steps % pf == 0)
                and act_per_blk <= until_curv
            )
            if can_block:
                if self._graphs is not None:
                    self._replay_graph(self._graphs[2])
                else:
                    self._step_block()
                self.training_steps += bs
                remaining -= bs
                self._actor_steps_since_curv += act_per_blk
            else:
                self.training_steps += 1
                do_actor = (self.training_steps % pf == 0)
                if self._graphs is not None:
                    self._replay_graph(self._graphs[int(do_actor)])
                else:
                    (self._step_both if do_actor else self._step_critic)()
                remaining -= 1
                if do_actor:
                    self._actor_steps_since_curv += 1

            if self._actor_steps_since_curv >= cf:
                self.bng.run_curvature_step(self._curv_x, self._curv_fzs, self.critic, self.fixed_encoder)
                self._actor_steps_since_curv = 0
                curv_updated = True

            if self.training_steps % rate == 0:
                self.hard_update()

        return curv_updated


# ---------------------------------------------------------------------------
# Streaming Per-Tick Training Loop
# ---------------------------------------------------------------------------


def train(args: Args) -> dict:
    configure_runtime()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for streaming_haa_bng_v1")
    device = torch.device("cuda")
    if args.actor_update_freq > 0:
        args.policy_freq = int(args.actor_update_freq)

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    rng = np.random.default_rng(args.seed)

    run_name = f"{args.env_id}__{args.exp_name}__{args.seed}__{int(time.time())}"
    run_dir = Path(args.run_dir) if args.run_dir else Path("runs") / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    writer = SummaryWriter(str(run_dir))
    writer.add_text("hyperparameters", "|param|value|\n|-|-|\n%s" % ("\n".join(f"|{k}|{v}|" for k, v in vars(args).items())))

    stopping, old_handlers = {"signal": None}, {}
    for sig in (signal.SIGTERM, signal.SIGINT):
        try:
            old_handlers[sig] = signal.getsignal(sig)
            signal.signal(sig, lambda s, _f: stopping.__setitem__("signal", s))
        except ValueError:
            pass

    summary: dict = {"run_dir": str(run_dir), "eval_returns": [], "checkpoints": []}
    with ExitStack() as resources:
        resources.callback(writer.close)
        for sig, prev in old_handlers.items():
            resources.callback(signal.signal, sig, prev)

        envs = make_mujoco_vector_env(
            args.env_id, args.num_envs, backend=args.env_backend,
            num_threads=args.env_threads, capture_video=args.capture_video, run_name=run_name,
        )
        eval_envs = make_mujoco_vector_env(
            args.env_id, args.eval_eps, backend=args.env_backend,
            num_threads=min(args.env_threads, max(1, args.eval_eps)), capture_video=False, run_name="",
        )
        resources.callback(envs.close)
        resources.callback(eval_envs.close)
        rollout_step = make_rollout_step(envs)

        assert isinstance(envs.single_action_space, gym.spaces.Box), "continuous Box action space required"
        raw_obs_shape = tuple(envs.single_observation_space.shape)
        raw_obs_dim = int(np.prod(raw_obs_shape))
        act_dim = int(np.prod(envs.single_action_space.shape))
        act_low = np.asarray(envs.single_action_space.low, dtype=np.float32).reshape(-1)
        act_high = np.asarray(envs.single_action_space.high, dtype=np.float32).reshape(-1)
        act_mid, act_half = 0.5 * (act_low + act_high), 0.5 * (act_high - act_low)
        unit_box = bool(np.allclose(act_low, -1.0) and np.allclose(act_high, 1.0))

        obs_norm = TrackingPooledObsNorm(args.num_envs, raw_obs_shape, clip=None)
        agent = StreamingActorHAABNGAgent(raw_obs_dim, act_dim, args, device)
        gpu_policy = StreamingGPUActorBNGPolicy(agent, args.num_envs, seed=args.seed)
        replay_linker = StreamingReplayLinker(agent.replay, args.num_envs)

        tick_transfer = StreamingTickTransfer(args.num_envs, raw_obs_dim, act_dim, device)
        action_transfer = ActionTransfer((args.num_envs, act_dim), device)
        resources.callback(tick_transfer.close)
        resources.callback(action_transfer.close)

        timer, start_time = PhaseTimer(), time.perf_counter()
        suppress = np.zeros(args.num_envs, dtype=bool)
        if args.stagger_phases:
            horizon = episode_horizon(args.env_id)
            phases = compute_phase_offsets(args.num_envs, horizon, args.seed)
            writer.add_text("initial_phase_offsets", ",".join(map(str, phases)))
            warm = run_phase_warmup(
                envs, obs_norm=obs_norm,
                act_fn=lambda _o: np.ascontiguousarray(
                    act_mid + act_half * rng.uniform(-1.0, 1.0, (args.num_envs, act_dim)).astype(np.float32)
                ),
                horizon=horizon, phase_offsets=phases, seed=args.seed, rew_norm=None,
            )
            global_step, suppress = warm.transitions, warm.suppress_mask
        else:
            raw_obs, _ = envs.reset(seed=args.seed)
            obs_norm.normalize(raw_obs)
            global_step = 0

        # Seed initial GPU state & obs normalization stats
        gpu_policy.s_curr_gpu.copy_(torch.from_numpy(obs_norm.raw), non_blocking=False)
        for _ in range(gpu_policy._probe_slots):
            gpu_policy.record_probe_state(gpu_policy.s_curr_gpu)
        agent.sync_obs_stats(obs_norm)
        writer.add_scalar("timing/warmup_s", time.perf_counter() - start_time, global_step)

        num_ticks = max(0, (args.total_timesteps - global_step) // args.num_envs)
        next_eval_step = args.eval_freq if args.eval_freq > 0 else 0
        next_ckpt_step = args.checkpoint_interval if args.checkpoint_interval > 0 else 0
        last_saved_step = -1
        last_logged: dict[str, float] = {}

        # Honest pre-fit EV ring (filled ONLY on the prefit_window_ticks right before logging)
        pw = max(1, min(int(args.prefit_window_ticks), max(1, int(args.log_interval_ticks))))
        prefit_q_buf = torch.zeros((pw, args.num_envs), device=device, dtype=torch.float32)
        prefit_t_buf = torch.zeros((pw, args.num_envs), device=device, dtype=torch.float32)
        prefit_count = 0

        train_start_time, train_start_step = time.perf_counter(), global_step
        steady_start_time: float | None = None
        steady_start_step = global_step
        eval_time_s = 0.0

        eps_norm = obs_norm.epsilon
        log_int = max(1, int(args.log_interval_ticks))
        diag_int = max(1, int(args.diag_interval_ticks))
        cal_int = int(args.cal_freq_ticks)

        for tick in range(1, num_ticks + 1):
            if stopping["signal"] is not None:
                break

            allow_policy = agent.replay.size >= args.learning_starts

            # 1. Live GPU per-env belief action selection (384 B D2H)
            if allow_policy:
                with timer.span("rollout", use_cuda=False):
                    a_gpu = gpu_policy.act_tick()
                    action_transfer.submit(a_gpu)
                    policy_action_np = action_transfer.wait()
                rand_act_upload = None
                env_action = policy_action_np if unit_box else np.ascontiguousarray(act_mid + act_half * policy_action_np, dtype=np.float32)
            else:
                policy_action_np = rng.uniform(-1.0, 1.0, size=(args.num_envs, act_dim)).astype(np.float32)
                rand_act_upload = policy_action_np
                env_action = policy_action_np if unit_box else np.ascontiguousarray(act_mid + act_half * policy_action_np, dtype=np.float32)

            # 2. Step 16 MuJoCo envs on CPU + exact VectorObsNorm update
            with timer.span("env", use_cuda=False):
                raw_next_obs, raw_reward, terms, truncs, infos = rollout_step(env_action)
                obs_norm.normalize_step(raw_next_obs, terms, truncs, infos)
                mean_f32 = obs_norm.means[0].astype(np.float32, copy=False)
                inv_std_f32 = (1.0 / np.sqrt(obs_norm.variances[0] + eps_norm)).astype(np.float32, copy=False)

            global_step += args.num_envs

            # 3. Single packed ~2.8 KB H2D + immediate GPU replay push with exact next_a linking
            with timer.span("rollout", use_cuda=False):
                tick_transfer.upload(
                    obs_norm.raw_transition,
                    obs_norm.raw,
                    raw_reward,
                    terms,
                    truncs,
                    mean_f32,
                    inv_std_f32,
                    rand_act=rand_act_upload,
                )
                agent.obs_mean.copy_(tick_transfer.dev_obs_mean)
                agent.obs_inv_std.copy_(tick_transfer.dev_obs_inv_std)
                a_push = gpu_policy.act_gpu if allow_policy else tick_transfer.dev_rand_act

                # Honest pre-fit EV collection strictly on the pw ticks leading up to a log point
                until_log = (log_int - (tick % log_int)) % log_int
                if allow_policy and until_log < pw:
                    qp, qt = agent.compute_prefit_pair(
                        gpu_policy.s_curr_gpu, a_push, tick_transfer.dev_s_trans,
                        tick_transfer.dev_rew, tick_transfer.dev_term,
                    )
                    slot = prefit_count % pw
                    prefit_q_buf[slot].copy_(qp)
                    prefit_t_buf[slot].copy_(qt)
                    prefit_count += 1

                replay_linker.push_tick(
                    gpu_policy.s_curr_gpu,
                    a_push,
                    tick_transfer.dev_s_trans,
                    tick_transfer.dev_rew,
                    tick_transfer.dev_term,
                    tick_transfer.dev_trunc,
                )
                gpu_policy.s_curr_gpu.copy_(tick_transfer.dev_s_next_pol)
                gpu_policy.record_probe_state(tick_transfer.dev_s_next_pol)

            # 4. Handle episode boundaries: resample persistent Z_e ONLY for resetting envs e > 0
            if np.count_nonzero(terms) or np.count_nonzero(truncs):
                boundaries = np.flatnonzero(np.logical_or(terms, truncs))
                gpu_policy.on_resets(boundaries)
                final_infos = infos.get("final_info", ())
                for idx_i in map(int, boundaries):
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

            # 5. Immediate per-tick CUDA-graphed critic + actor BNG + curvature updates + GPU c_exp calibration
            did_update = agent.replay.size >= args.learning_starts
            if did_update:
                if steady_start_time is None:
                    torch.cuda.synchronize(device)
                    steady_start_time = time.perf_counter()
                    steady_start_step = global_step - args.num_envs
                with timer.span("update", use_cuda=True):
                    agent.run_updates(args.updates_per_tick)
                    if not gpu_policy._did_initial_cal:
                        gpu_policy.calibrate_c_exp_gpu(initial=True)
                    elif cal_int > 0 and (tick % cal_int == 0):
                        gpu_policy.calibrate_c_exp_gpu(initial=False)

            # 6. Logging (single gather_metrics sync at log_interval_ticks; ZERO .item() inside tick loop)
            should_log = did_update and (tick % log_int == 0 or tick == num_ticks)
            should_diag = did_update and (tick % diag_int == 0 or tick == num_ticks)
            if should_log or should_diag:
                if prefit_count > 0:
                    n_pf = min(prefit_count, pw)
                    prefit_ev = explained_variance(
                        prefit_q_buf[:n_pf].reshape(-1), prefit_t_buf[:n_pf].reshape(-1)
                    )
                    prefit_count = 0
                else:
                    prefit_ev = torch.zeros((), device=device, dtype=torch.float32)

                act_std_t = gpu_policy.consume_act_std_tensor()
                mt = {
                    "critic/encoder_loss": agent.metrics[0],
                    "critic/loss": agent.metrics[1],
                    "critic/q_mean": agent.metrics[2],
                    "critic/absolute_td": agent.metrics[3],
                    "critic/priority_floor_fraction": agent.metrics[4],
                    "actor/loss": agent.metrics[6],
                    "critic/prefit_ev": prefit_ev,
                    "bng/tau_a": agent.bng.tau_a,
                    "bng/act_std": act_std_t,
                    "bng/c_exp": gpu_policy.c_exp_t,
                    "bng/hessian_align": agent.bng.metrics[0],
                    "bng/quad_norm": agent.bng.metrics[1],
                    "bng/tr_scale": agent.bng.metrics[2],
                    "bng/max_cond": agent.bng.compute_max_cond(),
                }
                if args.traj_max_backup:
                    mt["leap/replay_max_frac"] = agent.metrics[8]
                if args.nonlocal_pull:
                    mt.update({
                        "leap/nl_jump_frac": agent.metrics[9],
                        "leap/nl_w_mean": agent.metrics[10],
                        "leap/nl_grad_ratio": agent.metrics[11],
                    })
                if should_diag:
                    mt.update(agent.compute_diagnostics())

                gathered = gather_metrics(mt)
                for k, v in gathered.items():
                    if k != "critic/prefit_ev" and not math.isfinite(v):
                        raise FloatingPointError(f"nonfinite metric {k}: {v}")
                    writer.add_scalar(k, v, global_step)
                last_logged = gathered

                sps = (global_step - train_start_step) / max(time.perf_counter() - train_start_time, 1e-6)
                writer.add_scalar("charts/SPS", sps, global_step)
                writer.add_scalar("training/replay_size", agent.replay.size, global_step)
                writer.add_scalar("training/updates", agent.training_steps, global_step)
                for phase_name, st in timer.summary().items():
                    writer.add_scalar(f"timing/{phase_name}_s", st["total_s"], global_step)
                timer.reset()

            # 7. Strictly 1-pass deterministic mu(s) evaluation
            if args.eval_freq > 0 and global_step >= next_eval_step:
                t_ev0 = time.perf_counter()
                with timer.span("eval", use_cuda=False):
                    gpu_policy.sync_eval_weights()
                    em = evaluate_with_q_telemetry(
                        agent, gpu_policy, obs_norm, eval_envs, args.obs_lift,
                        act_mid, act_half, eval_seed=args.seed + 1000, gamma=args.gamma,
                    )
                if steady_start_time is not None:
                    eval_time_s += time.perf_counter() - t_ev0
                for k, v in em.items():
                    writer.add_scalar(k, v, global_step)
                summary["eval_returns"].append((global_step, em["eval/episodic_return"], em["eval/episodic_length"]))
                sps = (global_step - train_start_step) / max(time.perf_counter() - train_start_time, 1e-6)
                print(
                    f"[stream_bng|{args.critic_arch}|{args.explore_mode}|u={args.updates_per_tick}] "
                    f"step={global_step} eval_ret={em['eval/episodic_return']:.1f} "
                    f"overest={em['eval/q_overest_ratio']:.3f} SPS={int(sps)} "
                    f"tau_a={last_logged.get('bng/tau_a', 0.0):.2f} "
                    f"align={last_logged.get('bng/hessian_align', 1.0):.3f} "
                    f"act_std={last_logged.get('bng/act_std', 0.0):.3f} "
                    f"c_exp={last_logged.get('bng/c_exp', args.c_exp):.3f}",
                    flush=True,
                )
                while next_eval_step <= global_step:
                    next_eval_step += args.eval_freq

            if args.save_model and ((args.checkpoint_interval > 0 and global_step >= next_ckpt_step) or stopping["signal"] is not None):
                tag = "signal" if stopping["signal"] is not None else f"step_{global_step}"
                summary["checkpoints"].append(
                    str(save_checkpoint(run_dir, agent.checkpoint_state(obs_norm, global_step, tick), tag))
                )
                last_saved_step = global_step
                while args.checkpoint_interval > 0 and next_ckpt_step <= global_step:
                    next_ckpt_step += args.checkpoint_interval

        if args.save_model and global_step != last_saved_step:
            tag = "signal" if stopping["signal"] is not None else "final"
            summary["checkpoints"].append(
                str(save_checkpoint(run_dir, agent.checkpoint_state(obs_norm, global_step, num_ticks), tag))
            )

        torch.cuda.synchronize(device)
        total_elapsed = max(time.perf_counter() - train_start_time, 1e-6)
        if steady_start_time is not None:
            steady_elapsed = max(time.perf_counter() - steady_start_time - eval_time_s, 1e-6)
        else:
            steady_elapsed = total_elapsed
        steady_sps = (global_step - steady_start_step) / steady_elapsed
        phase_summary = timer.summary()

        summary.update(
            global_step=global_step,
            training_steps=agent.training_steps,
            replay_size=agent.replay.size,
            last_logged=last_logged,
            sps=(global_step - train_start_step) / total_elapsed,
            steady_sps=steady_sps,
            phase_summary=phase_summary,
            agent=agent,
            gpu_policy=gpu_policy,
            obs_norm=obs_norm,
        )
    return summary


if __name__ == "__main__":
    train(tyro.cli(Args))

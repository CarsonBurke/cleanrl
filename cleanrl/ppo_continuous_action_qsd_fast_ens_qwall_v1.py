# qsd_fast_ens_qwall_v1: Q(w_all, activations_all) on top of qsd_fast_ens_v7.
#
# Idea:
#   Replace Q(s, a, zsa, zs) with a packed K-head ensemble critic that sees NO raw observation s
#   and NO raw action a directly. Instead it reads:
#     - w_code: per-module fixed Rademacher signed projections + smooth soft-RMS over 100% of the
#       acting model's parameters (actor.stem, actor.trunk, actor.head, actor.index,
#       actor_encoder.zs, actor_encoder.zsa) — NO slow/fast weight split. Optionally appends a
#       detached projection of the critic's own weights (--include-critic-weights).
#     - activations_all: actor hidden activations (stem_h, trunk_h, logits) and encoder
#       activations (zs, zsa; zsa carries action sensitivity for pathwise gradients).
#
# Key design choices:
#   - Historical weight conditioning (--w-source hist, default): the replay buffer tracks which
#     rollout slot each row came from and keeps that slot's exact actor + actor_encoder snapshot
#     (only history_span copies). Targets evaluate a' ~ pi_{w_hist}(s') and act'(s'; w_hist), so
#     each historical rollout is strictly on-policy for its own weights w_hist, and the critic
#     learns across multiple distinct policies/weights instead of seeing a single constant w.
#   - Direct weight/activation gradient control (--w-grad, --act-grad): "detach" restricts the
#     actor update to the action path (via zsa); "attach" differentiates through w_code and/or
#     (stem_h, trunk_h, logits) inside the exact same Beta-Fisher KL trust region. HindsightTrust
#     (rho = G_real / G_hat) and separate gradient-norm logs immediately expose any wireheading.
#   - Reuses qsd_fast_ens_v7's fast fused C indexed rollout, Triton SALE encoder + LAP sampling +
#     priority update kernels, Kalman hindsight trust radius, and analytic Beta-Fisher CG engine.
#   - Critic MLP (K=8 heads, bf16 matmuls, fp32 readout/master/Adam) runs inside a CUDA graph via
#     explicit analytical backward (tested against PyTorch autograd).
#
# Modes (--critic-input):
#   - w_act:    Q(w_all, stem_h, trunk_h, logits, zsa, zs)  [user's method; zero raw s, zero raw a]
#   - act_only: Q(stem_h, trunk_h, logits, zsa, zs)         [isolates activations vs weights+act]
#   - w_only:   Q(w_all)                                    [pure weight-only diagnostic]
#   - sa:       Q(s, a, zsa, zs)                            [matched bmm control for fast_ens_v7]
#
# TD7 components retain the Scott Fujimoto MIT notice in the root LICENSE.
import copy
import math
import random
import signal
import time
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import tyro
from torch.distributions import Beta
from torch.utils.tensorboard import SummaryWriter

from cleanrl.ppo_continuous_action_q_sale_delight_fast_v4 import (
    _add_step_kernel,
    _base_validate_args,
    _enc_bwd_dx_fused_kernel,
    _enc_zs_fwd_fused_kernel,
    _enc_zsa_fwd_fused_kernel,
    _recompute_block_sums_kernel,
    _sample_block_tree_kernel,
)
from cleanrl.ppo_continuous_action_q_sale_delight_v1 import rank_option
from cleanrl.ppo_continuous_action_q_sale_matched_actor_precision_v46 import (
    TrackingObsNorm,
    avg_l1_norm,
    beta_shapes,
    canonical_observation_pairs,
    exact_beta_kl_dimensions,
    flat_actor,
    lap_huber,
    make_gae_fn,
    make_training_env,
    normalize_rows,
    normalized_gae_inputs,
    raw_transition_observations,
    split_actor,
)
from cleanrl.ppo_continuous_action_q_sale_stream_v1 import PacedGraph
from cleanrl.ppo_continuous_action_qsd_fast_ens_v7 import (
    Args as V7Args,
    FastEnsActorV1,
    FastEnsAgent,
    HindsightTrust,
    _enc_dw_adam_fused_kernel,
    _ens_update_priorities_kernel,
    _indexed_fv_fp16_scaled,
    _indexed_fv_fp32_exact,
    continuous_span_weights,
    draws_per_chunk,
    indexed_logits,
    physical_mean_action,
    sample_centered_gaussian_z,
)
from cleanrl.q_sale_hist.ppo_continuous_action_q_sale_hist_v1 import RecencyLAPBuffer
from cleanrl.shared.fast_fused_rollout import FusedCheetahRollout
from cleanrl.shared.fast_fused_rollout_indexed_v2 import FusedCheetahRolloutIndexed
from cleanrl.shared.fast_zs_host_actor import FastZsHostActor
from cleanrl.shared.graph_step import capture_steps
from cleanrl.shared.ppo_loop import explained_variance, gather_metrics
from cleanrl.shared.q_sale_fast_actor import _logit_metric
from cleanrl.shared.rollout_graph import graph_compile
from cleanrl.shared.rollout_transfer import RolloutTransfer
from cleanrl.shared.runtime import configure_runtime
from cleanrl.shared.staggered_envs import compute_phase_offsets, episode_horizon, run_phase_warmup
from cleanrl.shared.timing import PhaseTimer
from cleanrl.shared.vector_norm import VectorRewardNorm


@dataclass
class Args(V7Args):
    exp_name: str = Path(__file__).stem
    critic_input: Literal["w_act", "act_only", "w_only", "sa"] = "w_act"
    """critic input mode: w_act = Q(w_all, activations_all), no raw s/a"""
    w_source: Literal["hist", "current"] = "hist"
    """hist: replay rows carry their rollout's exact w_all snapshot (on-policy per slot)"""
    w_grad: Literal["detach", "attach"] = "detach"
    """whether actor updates differentiate directly through w_code into actor weights"""
    act_grad: Literal["detach", "attach"] = "detach"
    """whether actor updates differentiate directly through stem_h/trunk_h/logits"""
    include_critic_weights: bool = False
    """append a detached signed projection of critic parameters to w_code"""
    critic_weight_dim: int = 64
    """projection dims for critic weights when include_critic_weights=True"""
    critic_graph_block_size: int = 16
    critic_max_grad_norm: float = 0.0
    """optional global grad clip on critic (0 = disabled, matches v7)"""


def soft_rms(x: torch.Tensor) -> torch.Tensor:
    """Smooth bounded scaling: identity near 0, unit-RMS when large, finite grad everywhere."""
    return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1.0)


def actor_forward_with_acts(
    actor: nn.Module,
    observations: torch.Tensor,
    zs: torch.Tensor,
    z: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return (logits, stem_h, trunk_h, joint) matching IndexedZsActor.forward exactly."""
    stem_h = actor.stem(observations)
    joint = torch.cat((stem_h, zs), -1)
    trunk_h = actor.trunk(joint)
    logits = actor.head(trunk_h)
    if z is not None and hasattr(actor, "index"):
        logits = logits + actor.index(joint, z)
    return logits, stem_h, trunk_h, joint


def _rademacher_proj(rows: int, cols: int, generator: torch.Generator, device: torch.device) -> torch.Tensor:
    """Fixed ±1 / sqrt(cols) signed projection matrix."""
    signs = torch.randint(0, 2, (rows, cols), generator=generator, dtype=torch.int8).float() * 2.0 - 1.0
    return (signs / math.sqrt(float(cols))).to(device)


class WeightReader(nn.Module):
    """Per-module fixed Rademacher signed projection over 100% of acting-model weights.

    No slow/fast split and no trainable reader parameters. Every module group gets its own
    normalized slice so tiny critical layers (e.g. head: 3k params) are never drowned out by
    large layers (e.g. trunk: 131k params). Uses soft_rms so zero-init layers (head, index.out)
    map cleanly to 0 with unit-slope gradient instead of LayerNorm's 1/sqrt(eps) spike.
    """

    # (group_name, out_dim) summing to 256 for the acting model
    ACTING_GROUPS: tuple[tuple[str, int], ...] = (
        ("actor_stem", 48),
        ("actor_trunk", 64),
        ("actor_head", 48),
        ("actor_index", 32),
        ("enc_zs", 32),
        ("enc_zsa", 32),
    )

    def __init__(
        self,
        agent: FastEnsAgent,
        *,
        seed: int,
        include_critic: bool = False,
        critic_dim: int = 64,
        device: torch.device,
    ):
        super().__init__()
        self.include_critic = bool(include_critic)
        self.actor_dim = sum(d for _, d in self.ACTING_GROUPS)
        self.critic_dim = int(critic_dim) if self.include_critic else 0
        self.total_dim = self.actor_dim + self.critic_dim

        self._group_names: list[str] = []
        self._group_dims: list[int] = []
        self._group_scales: list[float] = []
        self._critic_slices: list[tuple[str, int]] = []

        gen = torch.Generator(device="cpu").manual_seed(int(seed) + 200011)
        acting_modules = self._acting_param_groups(agent.actor, agent.actor_encoder)
        for name, out_dim in self.ACTING_GROUPS:
            params = acting_modules[name]
            n_el = sum(p.numel() for p in params)
            if n_el == 0:
                continue
            with torch.no_grad():
                flat = torch.cat([p.detach().float().reshape(-1) for p in params])
                init_rms = float(flat.square().mean().sqrt().item())
            scale = max(init_rms, 0.05)
            proj = _rademacher_proj(out_dim, n_el, gen, device)
            self.register_buffer(f"proj_{name}", proj, persistent=False)
            self._group_names.append(name)
            self._group_dims.append(out_dim)
            self._group_scales.append(scale)

        if self.include_critic:
            c_params = list(agent.critic.parameters())
            n_c = sum(p.numel() for p in c_params)
            with torch.no_grad():
                flat_c = torch.cat([p.detach().float().reshape(-1) for p in c_params])
                init_rms_c = float(flat_c.square().mean().sqrt().item())
            self._critic_scale = max(init_rms_c, 0.05)
            self.register_buffer("proj_critic", _rademacher_proj(self.critic_dim, n_c, gen, device), persistent=False)
        else:
            self._critic_scale = 1.0

    @staticmethod
    def _acting_param_groups(actor: nn.Module, encoder: nn.Module) -> dict[str, list[nn.Parameter]]:
        return {
            "actor_stem": list(actor.stem.parameters()),
            "actor_trunk": list(actor.trunk.parameters()),
            "actor_head": list(actor.head.parameters()),
            "actor_index": list(actor.index.parameters()) if hasattr(actor, "index") else [],
            "enc_zs": [encoder.zs1.weight, encoder.zs1.bias, encoder.zs2.weight, encoder.zs2.bias, encoder.zs3.weight, encoder.zs3.bias],
            "enc_zsa": [encoder.zsa1.weight, encoder.zsa1.bias, encoder.zsa2.weight, encoder.zsa2.bias, encoder.zsa3.weight, encoder.zsa3.bias],
        }

    def encode_acting(
        self,
        actor: nn.Module,
        encoder: nn.Module,
        *,
        detach_actor: bool = False,
        detach_encoder: bool = True,
    ) -> torch.Tensor:
        """Return [total_dim_actor] fp32 weight code covering 100% of actor + actor_encoder."""
        groups = self._acting_param_groups(actor, encoder)
        chunks = []
        for name, scale in zip(self._group_names, self._group_scales):
            is_actor = name.startswith("actor_")
            detach = detach_actor if is_actor else detach_encoder
            params = groups[name]
            flat = torch.cat([(p.detach() if detach else p).float().reshape(-1) for p in params])
            proj = getattr(self, f"proj_{name}")
            u = (proj @ flat) * (1.0 / scale)
            chunks.append(soft_rms(u))
        return torch.cat(chunks, dim=-1)

    @torch.no_grad()
    def encode_critic_detached(self, critic: nn.Module) -> torch.Tensor:
        if not self.include_critic:
            return torch.empty(0, device=next(critic.parameters()).device, dtype=torch.float32)
        flat = torch.cat([p.detach().float().reshape(-1) for p in critic.parameters()])
        u = (self.proj_critic @ flat) * (1.0 / self._critic_scale)
        return soft_rms(u)

    def encode(
        self,
        actor: nn.Module,
        encoder: nn.Module,
        critic: nn.Module | None = None,
        *,
        detach_actor: bool = False,
        detach_encoder: bool = True,
    ) -> torch.Tensor:
        w_act = self.encode_acting(actor, encoder, detach_actor=detach_actor, detach_encoder=detach_encoder)
        if not self.include_critic:
            return w_act
        if critic is None:
            raise ValueError("critic must be passed when include_critic_weights=True")
        return torch.cat((w_act, self.encode_critic_detached(critic)), dim=-1)


class PackedQWallCritic(nn.Module):
    """K-head packed ensemble critic with configurable input mode (zero raw s/a in w_act/act_only/w_only).

    Architecture mirrors PackedEnsembleCritic (TD7):
      h0 = avg_l1_norm(q0_in @ q0_w + q0_b)     [K, N, hdim]
      in1 = [h0, zsa, zs] (or [h0] in w_only)   [K, N, in1_dim]
      h1 = elu(in1 @ q1_w + q1_b)               [K, N, hdim]
      h2 = elu(h1 @ q2_w + q2_b)                [K, N, hdim]
      q  = (h2.float() @ q3_w.float() + q3_b.float()) + prior_scale * prior   [N, K] (fp32 readout)
    """

    def __init__(
        self,
        *,
        q0_in_dim: int,
        use_emb: bool,
        zs_dim: int,
        hdim: int,
        heads: int,
        prior_in_dim: int,
        prior_act_dim: int,
        prior_coef: float,
        prior_width: int,
        seed: int,
        device: torch.device,
    ):
        super().__init__()
        self.heads = int(heads)
        self.q0_in_dim = int(q0_in_dim)
        self.use_emb = bool(use_emb)
        self.zs_dim = int(zs_dim)
        self.hdim = int(hdim)
        self.in1_dim = hdim + (2 * zs_dim if use_emb else 0)
        self.prior_coef = float(prior_coef)
        self.prior_in_dim = int(prior_in_dim)
        self.prior_act_dim = int(prior_act_dim)

        with torch.random.fork_rng(devices=[]), torch.no_grad():
            torch.random.default_generator.manual_seed(int(seed) + 100043)
            layers = [
                (nn.Linear(q0_in_dim, hdim), nn.Linear(self.in1_dim, hdim), nn.Linear(hdim, hdim), nn.Linear(hdim, 1))
                for _ in range(heads)
            ]
            for i, name in enumerate(("q0", "q1", "q2", "q3")):
                w = torch.stack([lyr[i].weight.T.contiguous() for lyr in layers]).to(device)
                b = torch.stack([lyr[i].bias.unsqueeze(0).contiguous() for lyr in layers]).to(device)
                setattr(self, f"{name}_w", nn.Parameter(w))
                setattr(self, f"{name}_b", nn.Parameter(b))

            width = int(prior_width)
            self.register_buffer("prior_x", (torch.randn(width, prior_in_dim) / math.sqrt(max(1, prior_in_dim))).to(device))
            if prior_act_dim > 0:
                self.register_buffer("prior_a", (torch.randn(width, prior_act_dim) / math.sqrt(prior_act_dim)).to(device))
                self.register_buffer("prior_mx", (torch.randn(width, prior_in_dim) / math.sqrt(max(1, prior_in_dim))).to(device))
                self.register_buffer("prior_ma", (torch.randn(width, prior_act_dim) / math.sqrt(prior_act_dim)).to(device))
            else:
                self.register_buffer("prior_a", torch.empty(width, 0, device=device))
                self.register_buffer("prior_mx", torch.empty(width, 0, device=device))
                self.register_buffer("prior_ma", torch.empty(width, 0, device=device))
            readout = torch.randn(heads, width)
            readout -= readout.mean(0)
            self.register_buffer("prior_readout", readout.to(device))
            probe_x = torch.randn(4096, prior_in_dim, device=device)
            probe_a = torch.randn(4096, prior_act_dim, device=device) if prior_act_dim > 0 else None
            probe = self.prior(probe_x, probe_a)
            self.prior_readout /= probe.square().mean().sqrt().clamp_min(1e-12)
        self.register_buffer("td_ms", torch.zeros((), device=device))

    def prior(self, x: torch.Tensor, a: torch.Tensor | None = None) -> torch.Tensor:
        """Unit-RMS frozen zero-sum p_k(x, a): (..., K)."""
        if self.prior_act_dim > 0 and a is not None:
            mixed = (x @ self.prior_x.T + a @ self.prior_a.T) * (2**-0.5) + (x @ self.prior_mx.T) * (a @ self.prior_ma.T)
        else:
            mixed = x @ self.prior_x.T
        p = torch.tanh(mixed) @ self.prior_readout.T
        return p - p.mean(-1, keepdim=True)

    def prior_scale(self) -> torch.Tensor:
        return self.prior_coef * self.td_ms.sqrt()

    def forward_raw(
        self,
        q0_in: torch.Tensor,
        zsa: torch.Tensor | None = None,
        zs: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """FP32 reference without prior: [N, K]."""
        k = self.heads
        x0 = q0_in.unsqueeze(0).expand(k, -1, -1)
        h0 = avg_l1_norm(torch.baddbmm(self.q0_b, x0, self.q0_w))
        if self.use_emb:
            emb = torch.cat((zsa, zs), -1).unsqueeze(0).expand(k, -1, -1)
            in1 = torch.cat((h0, emb), -1)
        else:
            in1 = h0
        h1 = F.elu(torch.baddbmm(self.q1_b, in1, self.q1_w))
        h2 = F.elu(torch.baddbmm(self.q2_b, h1, self.q2_w))
        return torch.baddbmm(self.q3_b, h2, self.q3_w).squeeze(-1).T

    def forward(
        self,
        q0_in: torch.Tensor,
        zsa: torch.Tensor | None = None,
        zs: torch.Tensor | None = None,
        prior_x: torch.Tensor | None = None,
        prior_a: torch.Tensor | None = None,
    ) -> torch.Tensor:
        q = self.forward_raw(q0_in, zsa, zs)
        if self.prior_coef and prior_x is not None:
            q = q + self.prior_scale() * self.prior(prior_x, prior_a)
        return q


def critic_dims(args: Args, state_dim: int, action_dim: int, w_dim: int) -> tuple[int, bool, int, int]:
    """Return (q0_in_dim, use_emb, prior_in_dim, prior_act_dim)."""
    act_dim_all = args.actor_width + args.actor_width + 2 * action_dim  # stem_h + trunk_h + logits
    if args.critic_input == "w_act":
        return w_dim + act_dim_all, True, w_dim + act_dim_all, args.zs_dim  # prior reads (w+acts, zsa); NO raw s/a
    if args.critic_input == "act_only":
        return act_dim_all, True, act_dim_all, args.zs_dim  # prior reads (acts, zsa); NO raw s/a
    if args.critic_input == "w_only":
        return w_dim, False, w_dim, 0  # pure Q(w_all)
    if args.critic_input == "sa":
        return state_dim + action_dim, True, state_dim, action_dim  # exact v7 parity control
    raise ValueError(f"unknown critic_input={args.critic_input!r}")


def pack_q0_in(
    mode: str,
    *,
    w_code: torch.Tensor | None,
    stem_h: torch.Tensor | None,
    trunk_h: torch.Tensor | None,
    logits: torch.Tensor | None,
    obs: torch.Tensor | None,
    action: torch.Tensor | None,
) -> torch.Tensor:
    """Pack critic q0 input tensor matching `critic_dims` layout."""
    if mode == "w_act":
        return torch.cat((w_code, stem_h, trunk_h, logits), dim=-1)
    if mode == "act_only":
        return torch.cat((stem_h, trunk_h, logits), dim=-1)
    if mode == "w_only":
        return w_code
    if mode == "sa":
        return torch.cat((obs, action), dim=-1)
    raise ValueError(f"unknown critic_input={mode!r}")


class QWallAgent(FastEnsAgent):
    """FastEnsAgent with PackedQWallCritic and WeightReader (no slow/fast weight split)."""

    def __init__(self, envs, args: Args, device: torch.device):
        super().__init__(envs, args)
        actor_w_dim = sum(d for _, d in WeightReader.ACTING_GROUPS)
        critic_w_dim = int(args.critic_weight_dim) if args.include_critic_weights else 0
        # Build PackedQWallCritic first so WeightReader(include_critic=True) projects the real critic.
        q0_in_dim, use_emb, prior_in_dim, prior_act_dim = critic_dims(
            args, self.state_dim, self.action_dim, actor_w_dim + critic_w_dim
        )
        self.q_critic = PackedQWallCritic(
            q0_in_dim=q0_in_dim,
            use_emb=use_emb,
            zs_dim=args.zs_dim,
            hdim=args.hidden_dim,
            heads=args.ensemble_heads,
            prior_in_dim=prior_in_dim,
            prior_act_dim=prior_act_dim,
            prior_coef=args.prior_coef,
            prior_width=args.prior_width,
            seed=args.seed,
            device=device,
        )
        self.q_critic_target = copy.deepcopy(self.q_critic).requires_grad_(False)
        self.critic = self.q_critic
        self.critic_target = self.q_critic_target
        self.weight_reader = WeightReader(
            self,
            seed=args.seed,
            include_critic=args.include_critic_weights,
            critic_dim=args.critic_weight_dim,
            device=device,
        )


def eval_qwall_heads_from_terms(
    encoder: nn.Module,
    critic: PackedQWallCritic,
    actions_k: torch.Tensor,
    zsa1_base: torch.Tensor,
    q1_base: torch.Tensor,
    *,
    zs_dim: int,
    dtype: torch.dtype,
    return_zsa: bool = False,
):
    """Evaluate all K heads [D, N, K] (no prior) from precomputed per-state q1_base = h0@q1w_0 + zs@q1w_2 + q1b."""
    D, N, _ = actions_k.shape
    H = q1_base.shape[0]
    a_dt = actions_k.to(dtype)
    if critic.use_emb:
        zsa1_w_a = encoder.zsa1.weight[:, zs_dim:].to(dtype)
        hz1 = F.elu(zsa1_base.unsqueeze(0) + F.linear(a_dt, zsa1_w_a)).reshape(D * N, -1)
        hz2 = F.elu(F.linear(hz1, encoder.zsa2.weight.to(dtype), encoder.zsa2.bias.to(dtype)))
        zsa = F.linear(hz2, encoder.zsa3.weight.to(dtype), encoder.zsa3.bias.to(dtype))  # [D*N, zs_dim]
        h1_zsa = torch.bmm(
            zsa.unsqueeze(0).expand(H, -1, -1),
            critic.q1_w[:, zs_dim : 2 * zs_dim, :].to(dtype),
        ).view(H, D, N, -1)
        h1 = F.elu(q1_base.unsqueeze(1) + h1_zsa).reshape(H, D * N, -1)
    else:
        zsa = None
        h1 = F.elu(q1_base.unsqueeze(1).expand(H, D, N, -1)).reshape(H, D * N, -1)
    h2 = F.elu(torch.bmm(h1, critic.q2_w.to(dtype)) + critic.q2_b.to(dtype))
    # fp32 readout: avoids fp16 ULP 1 quantization erasing paired per-head gains past |Q| >= 1024
    out = (torch.bmm(h2.float(), critic.q3_w.float()) + critic.q3_b.float()).squeeze(-1)
    q = out.view(H, D, N).permute(1, 2, 0)
    if return_zsa:
        return q, (zsa.view(D, N, -1) if zsa is not None else None)
    return q


def precompute_qwall_state_terms(
    encoder: nn.Module,
    critic: PackedQWallCritic,
    *,
    states: torch.Tensor,
    zs: torch.Tensor,
    q0_in_static: torch.Tensor,
    mode: str,
    state_dim: int,
    zs_dim: int,
    dtype: torch.dtype,
):
    """Precompute state-side terms for action-only pathwise / target evaluation.

    Returns (zsa1_base, q1_base, q0_s_or_none) where:
      - In w_act / act_only / w_only modes: q0_in_static is completely action-independent, so
        h0 and q1_base are computed once per state!
      - In sa mode: q0_in_static is `states` [N, state_dim], so q0_s is returned and h0 waits for actions.
    """
    H = critic.heads
    zs_dt = zs.to(dtype)
    zsa1_base = F.linear(zs_dt, encoder.zsa1.weight[:, :zs_dim].to(dtype), encoder.zsa1.bias.to(dtype))
    if mode == "sa":
        s_dt = states.to(dtype)
        q0_s = torch.bmm(s_dt.unsqueeze(0).expand(H, -1, -1), critic.q0_w[:, :state_dim, :].to(dtype)) + critic.q0_b.to(dtype)
        q1_zs = torch.bmm(zs_dt.unsqueeze(0).expand(H, -1, -1), critic.q1_w[:, 2 * zs_dim :, :].to(dtype)) + critic.q1_b.to(dtype)
        return zsa1_base, q1_zs, q0_s
    q0_dt = q0_in_static.to(dtype)
    p0 = torch.bmm(q0_dt.unsqueeze(0).expand(H, -1, -1), critic.q0_w.to(dtype)) + critic.q0_b.to(dtype)
    p0_f = p0.float()
    h0 = (p0_f / p0_f.abs().mean(-1, keepdim=True).clamp_min(1e-8)).to(dtype)
    if critic.use_emb:
        q1_base = (
            torch.bmm(h0, critic.q1_w[:, :zs_dim, :].to(dtype))
            + torch.bmm(zs_dt.unsqueeze(0).expand(H, -1, -1), critic.q1_w[:, 2 * zs_dim :, :].to(dtype))
            + critic.q1_b.to(dtype)
        )
    else:
        q1_base = torch.bmm(h0, critic.q1_w.to(dtype)) + critic.q1_b.to(dtype)
    return zsa1_base, q1_base, None


def eval_sa_heads_from_terms(encoder, critic, actions_k, zsa1_base, q0_s, q1_zs, *, state_dim, zs_dim, dtype):
    """Exact fast_ens_v7 SA-mode evaluation [D, N, K] (no prior)."""
    D, N, d = actions_k.shape
    H = q0_s.shape[0]
    a_dt = actions_k.to(dtype)
    zsa1_w_a = encoder.zsa1.weight[:, zs_dim:].to(dtype)
    hz1 = F.elu(zsa1_base.unsqueeze(0) + F.linear(a_dt, zsa1_w_a)).reshape(D * N, -1)
    hz2 = F.elu(F.linear(hz1, encoder.zsa2.weight.to(dtype), encoder.zsa2.bias.to(dtype)))
    zsa = F.linear(hz2, encoder.zsa3.weight.to(dtype), encoder.zsa3.bias.to(dtype))
    aH = a_dt.reshape(D * N, d).unsqueeze(0).expand(H, -1, -1)
    h0_a = torch.bmm(aH, critic.q0_w[:, state_dim:, :].to(dtype)).view(H, D, N, -1)
    h0_f = (q0_s.unsqueeze(1) + h0_a).reshape(H, D * N, -1).float()
    h0 = (h0_f / h0_f.abs().mean(-1, keepdim=True).clamp_min(1e-8)).to(dtype)
    q1_w = critic.q1_w
    h1_part = (
        torch.bmm(h0, q1_w[:, :zs_dim, :].to(dtype))
        + torch.bmm(zsa.unsqueeze(0).expand(H, -1, -1), q1_w[:, zs_dim : 2 * zs_dim, :].to(dtype))
    ).view(H, D, N, -1)
    h1 = F.elu(q1_zs.unsqueeze(1) + h1_part).reshape(H, D * N, -1)
    h2 = F.elu(torch.bmm(h1, critic.q2_w.to(dtype)) + critic.q2_b.to(dtype))
    out = (torch.bmm(h2.float(), critic.q3_w.float()) + critic.q3_b.float()).squeeze(-1)
    return out.view(H, D, N).permute(1, 2, 0)


def _avg_l1_norm_bwd(dout: torch.Tensor, p: torch.Tensor, d_inv: torch.Tensor) -> torch.Tensor:
    """Exact backward of y = p / mean(|p|) with p in fp32 and d_inv = 1 / max(mean(|p|), 1e-8)."""
    inv_d = 1.0 / float(p.shape[-1])
    mean_abs = (1.0 / d_inv).unsqueeze(-1)
    active = (mean_abs > 1e-8).to(p.dtype)
    dot = (dout * p).sum(-1, keepdim=True)
    return dout * d_inv.unsqueeze(-1) - active * (dot * d_inv.square().unsqueeze(-1) * inv_d) * p.sign()


def _elu_bwd(dy: torch.Tensor, pre: torch.Tensor, post: torch.Tensor) -> torch.Tensor:
    return torch.where(pre > 0.0, dy, dy * (post + 1.0))


class FlatFP32MasterBF16Shadow:
    """Packed FP32 master + BF16 shadow + FP32 Adam moments for the PyTorch bmm critic."""

    def __init__(self, module: PackedQWallCritic, lr: float, beta1: float, beta2: float, eps: float = 1e-8):
        self.params = [module.q0_w, module.q0_b, module.q1_w, module.q1_b, module.q2_w, module.q2_b, module.q3_w, module.q3_b]
        # Keep readout (q3_w, q3_b) in fp32 so paired per-head gains never quantize at |Q| >= 1024.
        self.shadow_dtypes = [torch.bfloat16] * 6 + [torch.float32, torch.float32]
        self.lr, self.beta1, self.beta2, self.eps = float(lr), float(beta1), float(beta2), float(eps)
        device = self.params[0].device
        self.masters = [p.detach().float().clone() for p in self.params]
        self.shadows = [m.to(dt).clone() for m, dt in zip(self.masters, self.shadow_dtypes)]
        self.ms = [torch.zeros_like(m) for m in self.masters]
        self.vs = [torch.zeros_like(m) for m in self.masters]
        self.step_t = torch.zeros((), device=device, dtype=torch.int64)
        with torch.no_grad():
            for p, sh in zip(self.params, self.shadows):
                p.data = sh

    def step_with_grads(self, grads_f32: list[torch.Tensor], step_off: int, max_norm: float = 0.0):
        """Fused-friendly in-place FP32 Adam update + shadow sync (zero host sync)."""
        t = self.step_t.float() + float(step_off)
        bc1 = 1.0 - torch.pow(self.beta1, t)
        bc2 = 1.0 - torch.pow(self.beta2, t)
        step_size = self.lr * torch.sqrt(bc2) / bc1
        if max_norm > 0.0:
            sq = sum(g.square().sum() for g in grads_f32)
            scale = (max_norm / sq.sqrt().clamp_min(1e-12)).clamp_max(1.0)
            grads_f32 = [g * scale for g in grads_f32]
        b1, b2, eps = self.beta1, self.beta2, self.eps
        neg_step = -step_size
        for master, shadow, dt, m, v, g in zip(self.masters, self.shadows, self.shadow_dtypes, self.ms, self.vs, grads_f32):
            m.mul_(b1).add_(g, alpha=1.0 - b1)
            v.mul_(b2).addcmul_(g, g, value=1.0 - b2)
            master.add_(m / v.sqrt().add_(eps) * neg_step)
            shadow.copy_(master.to(dt))

    def advance_step(self, delta: int):
        _add_step_kernel[(1,)](self.step_t, delta)

    @torch.no_grad()
    def copy_master_to_module(self, target_module: PackedQWallCritic):
        tgt_params = [
            target_module.q0_w, target_module.q0_b, target_module.q1_w, target_module.q1_b,
            target_module.q2_w, target_module.q2_b, target_module.q3_w, target_module.q3_b,
        ]
        for pt, m in zip(tgt_params, self.masters):
            pt.copy_(m.to(pt.dtype))

    @torch.no_grad()
    def snapshot_state(self):
        return (
            [m.clone() for m in self.masters],
            [s.clone() for s in self.shadows],
            [m.clone() for m in self.ms],
            [v.clone() for v in self.vs],
            self.step_t.clone(),
        )

    @torch.no_grad()
    def restore_state(self, snap):
        masters, shadows, ms, vs, step_t = snap
        for dst, src in zip(self.masters, masters):
            dst.copy_(src)
        for dst, src in zip(self.shadows, shadows):
            dst.copy_(src)
        for dst, src in zip(self.ms, ms):
            dst.copy_(src)
        for dst, src in zip(self.vs, vs):
            dst.copy_(src)
        self.step_t.copy_(step_t)


class QWallCriticTrainer:
    """Fast CUDA-graphed K-head critic trainer with Triton SALE encoder + LAP kernels."""

    metric_names = (
        "encoder_loss",
        "critic_loss",
        "q_mean",
        "target_mean",
        "absolute_td",
        "priority_floor_fraction",
        "huber_linear_fraction",
        "target_clip_fraction",
        "encoder_pre_norm",
        "critic_pre_norm",
        "rank_reversal",
        "rank_option",
        "rank_option_after_clip",
        "pess_sigma",
        "pess_beta",
        "pess_gate",
        "td_rms",
        "head_pred_std",
        "twin_gap",
    )

    def __init__(self, agent: QWallAgent, buffer: RecencyLAPBuffer, args: Args, device: torch.device):
        if args.critic_batch_size != 256 or args.zs_dim != 256 or agent.q_critic.hdim != 256:
            raise ValueError("QWallCriticTrainer requires critic_batch_size=256, zs_dim=256, hidden_dim=256")
        cap = buffer.capacity
        if cap % 256 != 0 or ((cap // 256) & ((cap // 256) - 1)) != 0:
            raise ValueError("block-sum tree requires buffer.capacity = 256 * power_of_2")
        self.agent, self.buffer, self.args, self.device = agent, buffer, args, device
        self.mode = args.critic_input
        self.heads = K = agent.q_critic.heads
        self.s_dim, self.a_dim, self.z_dim = agent.state_dim, agent.action_dim, args.zs_dim
        self.w_dim = agent.weight_reader.total_dim
        self.q0_in_dim = agent.q_critic.q0_in_dim
        self.use_emb = agent.q_critic.use_emb
        self.sa_dim = self.s_dim + self.a_dim
        self.oano_dim = 2 * self.s_dim + self.a_dim
        self.zsa_in_dim = self.z_dim + self.a_dim
        self.n_blocks = cap // 256
        self.history_span = args.history_span

        self.critic_opt = FlatFP32MasterBF16Shadow(
            agent.q_critic, lr=args.critic_lr, beta1=args.critic_adam_beta1, beta2=args.critic_adam_beta2, eps=1e-8
        )
        # Encoder still runs on v7's Triton kernels — needs FlatMasterShadowState layout.
        from cleanrl.ppo_continuous_action_qsd_fast_ens_v7 import FlatMasterShadowState
        self.encoder_opt = FlatMasterShadowState(
            agent.encoder, lr=args.encoder_lr, beta1=args.critic_adam_beta1, beta2=args.critic_adam_beta2, eps=1e-8
        )

        self.obs_means = torch.zeros(args.num_envs, self.s_dim, device=device)
        self.obs_scales = torch.ones_like(self.obs_means)
        self.reward_scales = torch.ones(args.num_envs, device=device)
        self.min_target = torch.zeros((), device=device)
        self.max_target = torch.zeros((), device=device)
        self.running_min = torch.full((), 1e8, device=device)
        self.running_max = torch.full((), -1e8, device=device)

        self.metrics = torch.zeros(len(self.metric_names), device=device)
        self.metrics_accumulator = torch.zeros_like(self.metrics)
        self.enc_loss_acc = torch.zeros((), device=device)
        self.enc_loss_count = 0
        self.last_enc_norm = torch.zeros((), device=device)
        self.last_crit_norm = torch.zeros((), device=device)

        self.sampled_examples = 0
        self.updates = 0
        self.target_version = 0
        self._cached_enc_version = -1
        self.next_target_update = args.target_update_samples
        self.cache_generation = 0

        # Replay cache tensors
        self.cached_oano = torch.empty(cap, self.oano_dim, device=device, dtype=torch.bfloat16)
        self.cached_q0_in = torch.empty(cap, self.q0_in_dim, device=device, dtype=torch.bfloat16)
        self.cached_emb = torch.empty(cap, 2 * self.z_dim, device=device, dtype=torch.bfloat16)
        self.cached_target_zs = torch.empty(cap, self.z_dim, device=device, dtype=torch.bfloat16)
        self.cached_alpha = torch.empty(cap, self.a_dim, device=device, dtype=torch.float32)
        self.cached_beta = torch.empty(cap, self.a_dim, device=device, dtype=torch.float32)
        self.cached_rew = torch.empty(cap, 1, device=device, dtype=torch.float32)
        self.cached_term = torch.empty(cap, 1, device=device, dtype=torch.float32)
        self.cached_targets = torch.zeros(cap, device=device, dtype=torch.float32)
        self.cached_prior = torch.zeros(cap, K, device=device, dtype=torch.float32)

        # Rollout-slot weight snapshots (NO slow/fast split: exact full actor + actor_encoder!)
        self._actor_snaps: list[tuple[torch.Tensor, ...]] = [
            tuple(p.detach().clone() for p in agent.actor.parameters()) for _ in range(self.history_span)
        ]
        self._enc_snaps: list[tuple[torch.Tensor, ...]] = [
            tuple(p.detach().clone() for p in agent.actor_encoder.parameters()) for _ in range(self.history_span)
        ]
        self._w_code_snaps = torch.zeros(self.history_span, self.w_dim, device=device, dtype=torch.float32)
        self._slot_valid = [False] * self.history_span
        self._write_slot = 0
        self._scratch_actor = copy.deepcopy(agent.actor).requires_grad_(False)
        self._scratch_enc = copy.deepcopy(agent.actor_encoder).requires_grad_(False)

        self.pess_beta = torch.zeros((), device=device)
        self.pess_gate = torch.zeros((), device=device)

        self.block_sums = torch.zeros(self.n_blocks, device=device, dtype=torch.float32)
        self.raw_i32 = buffer.raw_priority.view(torch.int32)
        self.eff_i32 = buffer.eff_priority.view(torch.int32)
        self.last_scalar = buffer.last.view(())
        self.enc_priority = torch.ones(cap, device=device, dtype=torch.float32)
        self.enc_seg_steps = max(256, args.target_update_samples // args.critic_batch_size)
        self.enc_seg_idx = torch.zeros(self.enc_seg_steps, 256, device=device, dtype=torch.int64)
        self.enc_cursor = torch.zeros((), device=device, dtype=torch.int64)

        self.cached_clip_frac = torch.zeros((), device=device, dtype=torch.float32)
        self.cached_reversal = torch.zeros((), device=device, dtype=torch.float32)
        self.cached_option = torch.zeros((), device=device, dtype=torch.float32)
        self.cached_option_after_clip = torch.zeros((), device=device, dtype=torch.float32)
        self.cached_pess_sigma = torch.zeros((), device=device, dtype=torch.float32)
        self.cached_twin_gap = torch.zeros((), device=device, dtype=torch.float32)

        # Scratch buffers for critic + encoder CUDA graph
        self.crit_idx = torch.zeros(256, device=device, dtype=torch.int64)
        self.td_s = torch.zeros(256, K, device=device, dtype=torch.float32)
        self.pred_s = torch.zeros(256, K, device=device, dtype=torch.float32)
        self.tgt_s = torch.zeros(256, device=device, dtype=torch.float32)

        self.obs_s = torch.zeros(256, self.s_dim, device=device, dtype=torch.bfloat16)
        self.ep1_s = torch.zeros(256, 256, device=device, dtype=torch.bfloat16)
        self.eh1_s = torch.zeros(512, 256, device=device, dtype=torch.bfloat16)
        self.ep2_s = torch.zeros(256, 256, device=device, dtype=torch.bfloat16)
        self.eh2_s = torch.zeros(512, 256, device=device, dtype=torch.bfloat16)
        self.ep3_s = torch.zeros(256, 256, device=device, dtype=torch.float32)
        self.edinv_s = torch.zeros(256, device=device, dtype=torch.float32)
        self.ezso_s = torch.zeros(256, 256, device=device, dtype=torch.bfloat16)
        self.ezain_s = torch.zeros(256, self.zsa_in_dim, device=device, dtype=torch.bfloat16)
        self.ezsn_s = torch.zeros(256, 256, device=device, dtype=torch.float32)
        self.ezp1_s = torch.zeros(256, 256, device=device, dtype=torch.bfloat16)
        self.ezh1_s = torch.zeros(256, 256, device=device, dtype=torch.bfloat16)
        self.ezp2_s = torch.zeros(256, 256, device=device, dtype=torch.bfloat16)
        self.ezh2_s = torch.zeros(256, 256, device=device, dtype=torch.bfloat16)
        self.edpred_s = torch.zeros(256, 256, device=device, dtype=torch.bfloat16)
        self.edzp2_s = torch.zeros(256, 256, device=device, dtype=torch.bfloat16)
        self.edzp1_s = torch.zeros(256, 256, device=device, dtype=torch.bfloat16)
        self.edp3_s = torch.zeros(256, 256, device=device, dtype=torch.bfloat16)
        self.edp2_s = torch.zeros(256, 256, device=device, dtype=torch.bfloat16)
        self.edp1_s = torch.zeros(256, 256, device=device, dtype=torch.bfloat16)

        self.enc_stream = torch.cuda.Stream(device=device) if args.encoder_dual_stream else None
        self.joint_single_graph = None
        self.joint_block_graph = None

        self.cache_feature_fn = graph_compile(self._cache_features) if args.compile else self._cache_features
        self.log_crit_fn = graph_compile(self._log_critic_metrics) if args.compile else self._log_critic_metrics
        self.target_chunk_fn = graph_compile(self._eval_target_chunk) if args.compile else self._eval_target_chunk

    @torch.no_grad()
    def record_rollout_snapshot(self):
        """Record the exact acting-model weights (actor + actor_encoder) for the rollout slot just added to buffer."""
        slot = self.buffer.last_slot_start // self.buffer.batch_size
        for dst, src in zip(self._actor_snaps[slot], self.agent.actor.parameters()):
            dst.copy_(src)
        for dst, src in zip(self._enc_snaps[slot], self.agent.actor_encoder.parameters()):
            dst.copy_(src)
        self._w_code_snaps[slot].copy_(
            self.agent.weight_reader.encode(
                self.agent.actor, self.agent.actor_encoder, self.agent.q_critic,
                detach_actor=True, detach_encoder=True,
            )
        )
        self._slot_valid[slot] = True
        self._write_slot += 1

    @torch.no_grad()
    def _load_slot_model(self, slot: int) -> tuple[nn.Module, nn.Module, torch.Tensor]:
        if self.args.w_source == "hist" and self._slot_valid[slot]:
            for dst, src in zip(self._scratch_actor.parameters(), self._actor_snaps[slot]):
                dst.copy_(src)
            for dst, src in zip(self._scratch_enc.parameters(), self._enc_snaps[slot]):
                dst.copy_(src)
            if self.args.include_critic_weights:
                w_code = torch.cat(
                    (self._w_code_snaps[slot, : self.agent.weight_reader.actor_dim],
                     self.agent.weight_reader.encode_critic_detached(self.agent.q_critic)),
                    dim=-1,
                )
            else:
                w_code = self._w_code_snaps[slot]
            return self._scratch_actor, self._scratch_enc, w_code
        w_code = self.agent.weight_reader.encode(
            self.agent.actor, self.agent.actor_encoder, self.agent.q_critic,
            detach_actor=True, detach_encoder=True,
        )
        return self.agent.actor, self.agent.actor_encoder, w_code

    def set_normalizers(self, observations, rewards):
        self.obs_means.copy_(torch.as_tensor(observations.means, device=self.device, dtype=torch.float32))
        self.obs_scales.copy_(torch.as_tensor(np.sqrt(observations.variances + observations.epsilon), device=self.device, dtype=torch.float32))
        self.reward_scales.copy_(torch.as_tensor(np.sqrt(rewards.variances + rewards.epsilon), device=self.device, dtype=torch.float32))

    def _cache_features(self, oano_bf):
        obs = oano_bf[:, : self.s_dim]
        act = oano_bf[:, self.s_dim : self.sa_dim]
        nobs = oano_bf[:, self.sa_dim :]
        with torch.autocast("cuda", dtype=torch.float16):
            zs = self.agent.fixed_encoder.zs(obs)
            zsa = self.agent.fixed_encoder.zsa(zs, act)
            target_zs = self.agent.fixed_encoder_target.zs(nobs)
        return torch.cat((zsa, zs), -1).bfloat16(), target_zs.bfloat16()

    def _eval_target_chunk(self, next_obs_bf, target_zs_bf, next_q0_bf, alpha, beta, rew, term):
        agent, args = self.agent, self.args
        dt = torch.float16
        enc_t, crit_t = agent.fixed_encoder_target, agent.q_critic_target
        sd, zd = self.s_dim, self.z_dim
        zsa1_b, q1_b, q0_s = precompute_qwall_state_terms(
            enc_t, crit_t,
            states=next_obs_bf, zs=target_zs_bf, q0_in_static=next_q0_bf,
            mode=self.mode, state_dim=sd, zs_dim=zd, dtype=dt,
        )
        native = Beta(alpha, beta, validate_args=False).sample((args.next_policy_samples,)).clamp(1e-6, 1.0 - 1e-6)
        physical = 2.0 * native - 1.0
        if self.mode == "sa":
            q = eval_sa_heads_from_terms(enc_t, crit_t, physical, zsa1_b, q0_s, q1_b, state_dim=sd, zs_dim=zd, dtype=dt)
            if crit_t.prior_coef:
                q = q + crit_t.prior_scale() * crit_t.prior(next_obs_bf.float().unsqueeze(0), physical)
        else:
            q, zsa = eval_qwall_heads_from_terms(enc_t, crit_t, physical, zsa1_b, q1_b, zs_dim=zd, dtype=dt, return_zsa=True)
            if crit_t.prior_coef:
                px = next_q0_bf.float().unsqueeze(0).expand(args.next_policy_samples, -1, -1)
                pa = zsa.float() if crit_t.prior_act_dim > 0 else None
                q = q + crit_t.prior_scale() * crit_t.prior(px, pa)
        twin = q[..., :2]
        option, reversal = rank_option(twin)
        twin_min = twin.amin(-1)
        twin_gap = 0.5 * (twin[..., 0] - twin[..., 1]).abs().mean()
        if args.target == "ens_pess":
            sigma = q.std(-1)
            lcb = q.mean(-1) - self.pess_beta * sigma
            base = torch.lerp(twin_min, lcb, self.pess_gate).mean(0)
            pess_sigma = sigma.mean()
        else:
            base = twin_min.mean(0)
            pess_sigma = torch.zeros((), device=q.device)
        next_q = base + option if args.rank_credit else base
        if args.target_range:
            clipped = next_q.clamp(self.min_target, self.max_target)
            clip_frac = (clipped != next_q).float().mean()
            bounded_base = base.clamp(self.min_target, self.max_target)
        else:
            clipped = next_q
            clip_frac = torch.zeros((), device=next_q.device)
            bounded_base = base
        discount = args.gamma * (1.0 - term)
        targets = (rew + discount * clipped[:, None]).squeeze(-1)
        opt_after_clip = (discount * (clipped - bounded_base)[:, None]).mean()
        stats = torch.stack((clip_frac, reversal.float().mean(), option.mean(), opt_after_clip, pess_sigma, twin_gap))
        return targets, stats

    @torch.no_grad()
    def refresh_feature_cache(self, *, refresh_policy: bool, refresh_norm: bool = True):
        if not self.buffer.size:
            return
        need_features = refresh_norm or (self._cached_enc_version != self.target_version)
        chunk = self.buffer.batch_size
        n_chunks = self.buffer.size // chunk
        stat_sum = None
        for slot, start in enumerate(range(0, self.buffer.size, chunk)):
            end = start + chunk
            if refresh_norm:
                obs, act, next_obs, rew, term = normalize_rows(
                    self.buffer.data[start:end], self.buffer.fields, self.obs_means, self.obs_scales, self.reward_scales
                )
                oano_bf = torch.cat((obs.bfloat16(), act.bfloat16(), next_obs.bfloat16()), -1)
                self.cached_oano[start:end].copy_(oano_bf)
                self.cached_rew[start:end].copy_(rew)
                self.cached_term[start:end].copy_(term)
            else:
                oano_bf = self.cached_oano[start:end]
                obs = oano_bf[:, : self.s_dim].float()
                act = oano_bf[:, self.s_dim : self.sa_dim].float()
                next_obs = oano_bf[:, self.sa_dim :].float()

            if need_features:
                emb_bf, tzs_bf = self.cache_feature_fn(oano_bf)
                self.cached_emb[start:end].copy_(emb_bf)
                self.cached_target_zs[start:end].copy_(tzs_bf)

            # Build slot-exact (w_code, actor activations) for both current (obs) and target (next_obs).
            need_slot = refresh_norm or refresh_policy or need_features
            if self.mode == "sa":
                if refresh_norm:
                    self.cached_q0_in[start:end].copy_(oano_bf[:, : self.sa_dim])
                    self.cached_prior[start:end].copy_(self.agent.q_critic.prior(obs, act))
                next_q0_bf = oano_bf[:, self.sa_dim :]
                if refresh_policy:
                    a_mod, e_mod, _ = self._load_slot_model(slot)
                    zs_n = e_mod.zs(next_obs)
                    alpha, beta = beta_shapes(a_mod(next_obs, zs_n), a_mod.beta_head)
                    self.cached_alpha[start:end].copy_(alpha)
                    self.cached_beta[start:end].copy_(beta)
            elif need_slot:
                a_mod, e_mod, w_code = self._load_slot_model(slot)
                w_exp = w_code.unsqueeze(0).expand(chunk, -1)
                if self.mode == "w_only":
                    q0_cur = pack_q0_in(self.mode, w_code=w_exp, stem_h=None, trunk_h=None, logits=None, obs=None, action=None)
                    next_q0_bf = q0_cur.bfloat16()
                    if refresh_norm or refresh_policy:
                        self.cached_q0_in[start:end].copy_(next_q0_bf)
                        self.cached_prior[start:end].copy_(self.agent.q_critic.prior(q0_cur, None))
                    if refresh_policy:
                        zs_n = e_mod.zs(next_obs)
                        alpha, beta = beta_shapes(a_mod(next_obs, zs_n), a_mod.beta_head)
                        self.cached_alpha[start:end].copy_(alpha)
                        self.cached_beta[start:end].copy_(beta)
                else:
                    zs_c = e_mod.zs(obs)
                    logits_c, stem_c, trunk_c, _ = actor_forward_with_acts(a_mod, obs, zs_c, None)
                    q0_cur = pack_q0_in(
                        self.mode, w_code=w_exp, stem_h=stem_c, trunk_h=trunk_c, logits=logits_c, obs=None, action=None
                    )
                    self.cached_q0_in[start:end].copy_(q0_cur.bfloat16())
                    zsa_c = self.cached_emb[start:end, : self.z_dim].float()
                    self.cached_prior[start:end].copy_(self.agent.q_critic.prior(q0_cur, zsa_c))

                    zs_n = e_mod.zs(next_obs)
                    logits_n, stem_n, trunk_n, _ = actor_forward_with_acts(a_mod, next_obs, zs_n, None)
                    if refresh_policy:
                        alpha, beta = beta_shapes(logits_n, a_mod.beta_head)
                        self.cached_alpha[start:end].copy_(alpha)
                        self.cached_beta[start:end].copy_(beta)
                    next_q0_bf = pack_q0_in(
                        self.mode, w_code=w_exp, stem_h=stem_n, trunk_h=trunk_n, logits=logits_n, obs=None, action=None
                    ).bfloat16()
            else:
                next_q0_bf = self.cached_q0_in[start:end]

            tgt, stats = self.target_chunk_fn(
                oano_bf[:, self.sa_dim :],
                self.cached_target_zs[start:end],
                next_q0_bf,
                self.cached_alpha[start:end],
                self.cached_beta[start:end],
                self.cached_rew[start:end],
                self.cached_term[start:end],
            )
            self.cached_targets[start:end].copy_(tgt)
            stat_sum = stats if stat_sum is None else stat_sum + stats
        if stat_sum is not None:
            stat_sum = stat_sum * (1.0 / float(n_chunks))
            for dst, value in zip(
                (self.cached_clip_frac, self.cached_reversal, self.cached_option, self.cached_option_after_clip,
                 self.cached_pess_sigma, self.cached_twin_gap),
                stat_sum.unbind(0),
            ):
                dst.copy_(value)
        if need_features:
            self._cached_enc_version = self.target_version
        self.cache_generation += 1

    @torch.no_grad()
    def _log_critic_metrics(self):
        td = self.td_s
        abs_td = td[:, :2].max(1).values
        c_loss = lap_huber(td, self.args.min_priority)
        self.metrics.copy_(
            torch.stack((
                torch.zeros_like(c_loss),
                c_loss,
                self.pred_s.mean(),
                self.tgt_s.mean(),
                td.mean(),
                (abs_td <= self.args.min_priority).float().mean(),
                (td >= self.args.min_priority).float().mean(),
                self.cached_clip_frac,
                self.last_enc_norm,
                self.last_crit_norm,
                self.cached_reversal,
                self.cached_option,
                self.cached_option_after_clip,
                self.cached_pess_sigma,
                self.pess_beta,
                self.pess_gate,
                self.agent.q_critic.td_ms.sqrt(),
                self.pred_s.std(-1).mean(),
                self.cached_twin_gap,
            ))
        )
        self.metrics_accumulator.add_(self.metrics)

    def _critic_fwd_bwd_step(self, step_off: int, *, log_metrics: bool):
        """Explicit analytical fwd + bwd + FP32 Adam for PackedQWallCritic (bf16 matmuls, fp32 readout)."""
        c = self.agent.q_critic
        K = self.heads
        B = 256
        inv_b = 1.0 / float(B)
        min_prio = float(self.args.min_priority)

        u = torch.rand(B, device=self.device)
        _sample_block_tree_kernel[(B,)](
            self.buffer.eff_priority, self.block_sums, u, self.last_scalar, self.crit_idx,
            N_BLK=self.n_blocks, BLK_SZ=B,
        )
        idx = self.crit_idx
        q0_in = self.cached_q0_in.index_select(0, idx)  # [B, q0_in_dim] bf16
        q0_K = q0_in.unsqueeze(0).expand(K, -1, -1)
        p0 = (torch.bmm(q0_K, c.q0_w) + c.q0_b).float()
        d0_inv = torch.rsqrt(p0.abs().mean(-1).clamp_min(1e-8).square())  # = 1 / max(mean(|p0|), 1e-8)
        h0 = (p0 * d0_inv.unsqueeze(-1)).bfloat16()

        if self.use_emb:
            emb = self.cached_emb.index_select(0, idx).unsqueeze(0).expand(K, -1, -1)
            in1 = torch.cat((h0, emb), -1)
        else:
            in1 = h0
        p1 = torch.bmm(in1, c.q1_w) + c.q1_b
        h1 = F.elu(p1.float()).bfloat16()
        p2 = torch.bmm(h1, c.q2_w) + c.q2_b
        h2 = F.elu(p2.float()).bfloat16()

        # fp32 readout (matches fast_ens_v7 parity fix #1)
        pred = (torch.bmm(h2.float(), c.q3_w.float()) + c.q3_b.float()).squeeze(-1).T  # [B, K]
        if c.prior_coef:
            prior = self.cached_prior.index_select(0, idx)
            pred = pred + (c.prior_coef * c.td_ms.sqrt()) * prior
        tgt = self.cached_targets.index_select(0, idx)  # [B]
        diff = pred - tgt.unsqueeze(-1)
        abs_td = diff.abs()
        dpred_f = diff.clamp(-min_prio, min_prio) * inv_b  # [B, K] fp32
        dpred_K = dpred_f.T.unsqueeze(-1)  # [K, B, 1] fp32

        self.td_s.copy_(abs_td)
        self.pred_s.copy_(pred)
        self.tgt_s.copy_(tgt)

        # Analytical backward (fp32 grads into master weights)
        gq3_w = torch.bmm(h2.float().transpose(1, 2), dpred_K)  # [K, 256, 1]
        gq3_b = dpred_K.sum(dim=1, keepdim=True)  # [K, 1, 1]
        dh2 = (dpred_K * c.q3_w.transpose(1, 2))  # [K, B, 256] fp32
        dp2 = _elu_bwd(dh2, p2.float(), h2.float()).bfloat16()

        gq2_w = torch.bmm(h1.transpose(1, 2), dp2).float()
        gq2_b = dp2.float().sum(dim=1, keepdim=True)
        dh1 = torch.bmm(dp2, c.q2_w.transpose(1, 2)).float()
        dp1 = _elu_bwd(dh1, p1.float(), h1.float()).bfloat16()

        gq1_w = torch.bmm(in1.transpose(1, 2), dp1).float()
        gq1_b = dp1.float().sum(dim=1, keepdim=True)
        dh0 = torch.bmm(dp1, c.q1_w[:, : c.hdim, :].transpose(1, 2)).float()
        dp0 = _avg_l1_norm_bwd(dh0, p0, d0_inv).bfloat16()

        gq0_w = torch.bmm(q0_K.transpose(1, 2), dp0).float()
        gq0_b = dp0.float().sum(dim=1, keepdim=True)

        self.critic_opt.step_with_grads(
            [gq0_w, gq0_b, gq1_w, gq1_b, gq2_w, gq2_b, gq3_w, gq3_b],
            step_off,
            max_norm=self.args.critic_max_grad_norm,
        )

        _ens_update_priorities_kernel[(1,)](
            self.crit_idx, self.td_s, self.tgt_s,
            self.raw_i32, self.eff_i32, self.buffer.recency_weight, self.block_sums,
            self.running_min, self.running_max, c.td_ms,
            float(self.args.min_priority), float(self.args.lap_alpha), 1.0 - float(self.args.td_rms_decay),
            B=256, NH=K, NHP=triton.next_power_of_2(K),
        )
        if log_metrics:
            self.log_crit_fn()

    def _enc_step_4k(self, step_off: int, *, log_loss: bool):
        e = self.agent.encoder
        oe = self.encoder_opt
        om = oe.offsets
        _enc_zs_fwd_fused_kernel[(32,)](
            self.cached_oano, self.enc_seg_idx, self.enc_cursor,
            e.zs1.weight, e.zs1.bias, e.zs2.weight, e.zs2.bias, e.zs3.weight, e.zs3.bias,
            self.obs_s, self.ep1_s, self.eh1_s, self.ep2_s, self.eh2_s,
            self.ep3_s, self.edinv_s, self.ezso_s, self.ezain_s, self.ezsn_s,
            STEP_OFF=step_off - 1, S_DIM=self.s_dim, A_DIM=self.a_dim,
            OANO_DIM=self.oano_dim, ZSA_IN_DIM=self.zsa_in_dim, BLOCK_B=16,
        )
        _enc_zsa_fwd_fused_kernel[(16,)](
            self.ezain_s, self.ezsn_s,
            e.zsa1.weight, e.zsa1.bias, e.zsa2.weight, e.zsa2.bias, e.zsa3.weight, e.zsa3.bias,
            self.ezp1_s, self.ezh1_s, self.ezp2_s, self.ezh2_s, self.edpred_s, self.enc_loss_acc,
            LOG_LOSS=log_loss, A_DIM=self.a_dim, ZSA_IN_DIM=self.zsa_in_dim, BLOCK_B=16,
        )
        _enc_bwd_dx_fused_kernel[(16,)](
            e.zsa3.weight, e.zsa2.weight, e.zsa1.weight, e.zs3.weight, e.zs2.weight,
            self.ezp2_s, self.ezh2_s, self.ezp1_s, self.ezh1_s,
            self.ep3_s, self.edinv_s, self.ezso_s, self.ep2_s, self.eh2_s, self.ep1_s, self.eh1_s,
            self.edpred_s, self.edzp2_s, self.edzp1_s, self.edp3_s, self.edp2_s, self.edp1_s,
            ZSA_IN_DIM=self.zsa_in_dim, BLOCK_B=16,
        )
        _enc_dw_adam_fused_kernel[(88,)](
            self.obs_s, self.eh1_s, self.eh2_s, self.ezain_s, self.ezh1_s, self.ezh2_s,
            self.edp1_s, self.edp2_s, self.edp3_s, self.edzp1_s, self.edzp2_s, self.edpred_s,
            oe.master, oe.shadow, oe.m, oe.v, oe.step_t,
            step_off, oe.lr, oe.beta1, oe.beta2, oe.eps,
            OFF_ZS1W=om["zs1.weight"], OFF_ZS1B=om["zs1.bias"],
            OFF_ZS2W=om["zs2.weight"], OFF_ZS2B=om["zs2.bias"],
            OFF_ZS3W=om["zs3.weight"], OFF_ZS3B=om["zs3.bias"],
            OFF_ZSA1W=om["zsa1.weight"], OFF_ZSA1B=om["zsa1.bias"],
            OFF_ZSA2W=om["zsa2.weight"], OFF_ZSA2B=om["zsa2.bias"],
            OFF_ZSA3W=om["zsa3.weight"], OFF_ZSA3B=om["zsa3.bias"],
            S_DIM=self.s_dim, ZSA_IN_DIM=self.zsa_in_dim,
        )

    def _run_joint_steps(self, count: int):
        main_s = torch.cuda.current_stream(self.device)
        with torch.no_grad():
            if self.enc_stream is not None:
                ev_fork = torch.cuda.Event()
                ev_fork.record(main_s)
                self.enc_stream.wait_event(ev_fork)
                with torch.cuda.stream(self.enc_stream):
                    for i in range(count):
                        self._enc_step_4k(i + 1, log_loss=(i == count - 1))
                    self.encoder_opt.advance_step(count)
                    _add_step_kernel[(1,)](self.enc_cursor, count)
                for i in range(count):
                    self._critic_fwd_bwd_step(i + 1, log_metrics=(i == count - 1))
                self.critic_opt.advance_step(count)
                ev_join = torch.cuda.Event()
                ev_join.record(self.enc_stream)
                main_s.wait_event(ev_join)
            else:
                for i in range(count):
                    self._critic_fwd_bwd_step(i + 1, log_metrics=(i == count - 1))
                self.critic_opt.advance_step(count)
                for i in range(count):
                    self._enc_step_4k(i + 1, log_loss=(i == count - 1))
                self.encoder_opt.advance_step(count)
                _add_step_kernel[(1,)](self.enc_cursor, count)

    @torch.no_grad()
    def _prepare_enc_segment(self):
        self.enc_priority.copy_(self.buffer.eff_priority)
        cum = self.enc_priority.cumsum(0)
        tot = cum.gather(0, self.buffer.last).squeeze(0)
        u = torch.rand(self.enc_seg_steps * 256, device=self.device)
        idx = torch.minimum(torch.searchsorted(cum, u * tot, right=True), self.buffer.last)
        self.enc_seg_idx.view(-1).copy_(idx)
        self.enc_cursor.zero_()

    def capture(self):
        if self.cache_generation == 0:
            self.refresh_feature_cache(refresh_policy=True, refresh_norm=True)
        _recompute_block_sums_kernel[(self.n_blocks,)](self.buffer.eff_priority, self.block_sums, BLOCK=256)
        self._prepare_enc_segment()
        state = [
            self.buffer.raw_priority,
            self.buffer.recency_weight,
            self.buffer.eff_priority,
            self.block_sums,
            self.enc_priority,
            self.enc_cursor,
            self.running_min,
            self.running_max,
            self.agent.q_critic.td_ms,
            self.metrics,
            self.metrics_accumulator,
            self.enc_loss_acc,
        ]
        device = self.device
        c_snap = self.critic_opt.snapshot_state()
        e_snap = self.encoder_opt.snapshot_state()
        t_snaps = [t.detach().clone() for t in state]
        rng = torch.cuda.get_rng_state(device)

        blk = max(1, int(self.args.critic_graph_block_size))
        caller = torch.cuda.current_stream(device)
        cap_s = torch.cuda.Stream(device=device)
        cap_s.wait_stream(caller)
        fns = [lambda: self._run_joint_steps(1)] + ([lambda: self._run_joint_steps(blk)] if blk > 1 else [])
        graphs = []
        try:
            with torch.cuda.stream(cap_s):
                for _ in range(3):
                    for fn in fns:
                        fn()
            cap_s.synchronize()
            if self.enc_stream is not None:
                self.enc_stream.synchronize()
            with torch.no_grad():
                self.critic_opt.restore_state(c_snap)
                self.encoder_opt.restore_state(e_snap)
                for t, s in zip(state, t_snaps):
                    t.copy_(s)
            torch.cuda.set_rng_state(rng, device)
            cap_s.synchronize()
            for fn in fns:
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g, stream=cap_s):
                    fn()
                graphs.append(g)
        finally:
            cap_s.synchronize()
            if self.enc_stream is not None:
                self.enc_stream.synchronize()
            caller.wait_stream(cap_s)
        self.joint_single_graph = PacedGraph(graphs[0]) if torch.version.hip else graphs[0]
        self.joint_block_graph = (PacedGraph(graphs[1]) if torch.version.hip else graphs[1]) if blk > 1 else None

    def train_segment(self, updates: int, *, refresh_policy: bool = True, refresh_norm: bool = True) -> torch.Tensor:
        if self.joint_single_graph is None:
            self.capture()
        if refresh_norm or refresh_policy or self.cache_generation == 0:
            self.refresh_feature_cache(refresh_policy=refresh_policy, refresh_norm=refresh_norm)
        _recompute_block_sums_kernel[(self.n_blocks,)](self.buffer.eff_priority, self.block_sums, BLOCK=256)
        self._prepare_enc_segment()
        self.metrics_accumulator.zero_()
        self.enc_loss_acc.zero_()
        self.enc_loss_count = 0

        blk = max(1, int(self.args.critic_graph_block_size))
        done = 0
        while done < updates:
            remaining_target = max(1, (self.next_target_update - self.sampled_examples) // 256)
            step_n = min(updates - done, remaining_target)
            if self.joint_block_graph is not None and step_n >= blk:
                n_blk = step_n // blk
                for _ in range(n_blk):
                    self.joint_block_graph.replay()
                    self.enc_loss_count += 1
                adv = n_blk * blk
            else:
                self.joint_single_graph.replay()
                self.enc_loss_count += 1
                adv = 1
            done += adv
            self.updates += adv
            self.sampled_examples += adv * 256
            if self.sampled_examples >= self.next_target_update:
                self._refresh_targets()
                self.next_target_update += self.args.target_update_samples
                if done < updates:
                    self.refresh_feature_cache(refresh_policy=False, refresh_norm=False)
                    self._prepare_enc_segment()
        # Account for the last metric accumulation count.
        n_logs = max(1, self.enc_loss_count)
        out = self.metrics_accumulator / float(n_logs)
        out[0] = self.enc_loss_acc / float(n_logs)
        return out

    @torch.no_grad()
    def _refresh_targets(self):
        self.critic_opt.copy_master_to_module(self.agent.q_critic_target)
        self.encoder_opt.copy_master_to_module(self.agent.fixed_encoder_target)
        self.encoder_opt.copy_master_to_module(self.agent.fixed_encoder)
        self.min_target.copy_(self.running_min)
        self.max_target.copy_(self.running_max)
        self.target_version += 1


class QWallActorTrainer(FastEnsActorV1):
    """FastEnsActorV1 adapted for PackedQWallCritic (Q(w_all, activations_all)).

    Reuses the entire analytic Beta-Fisher CG natural step, exact joint KL line search, and
    Polyak zs_distill from v7, while adding:
      - exact precomputed q0_in = (w_code, stem_h, trunk_h, logits) terms
      - configurable direct gradient edges (--w-grad / --act-grad) with exact chain-rule pullback
      - separate gradient-norm telemetry (action_grad_norm vs w_act_grad_norm)
    """

    def __init__(self, agent: QWallAgent, args: Args, device: torch.device):
        self.mode = args.critic_input
        self.w_grad_attach = args.w_grad == "attach" and self.mode in {"w_act", "w_only"}
        self.act_grad_attach = args.act_grad == "attach" and self.mode in {"w_act", "act_only"}
        self.any_direct_attach = self.w_grad_attach or self.act_grad_attach
        self._last_action_gnorm = 0.0
        self._last_direct_gnorm = 0.0
        self._last_direct_cos = 0.0
        self._last_w_gnorm = 0.0
        self._last_act_gnorm = 0.0
        self._mean_q0_in = None
        self._mean_zs = None
        self._full_q0_in = None
        self._full_zs = None
        self._full_zsa1 = None
        self._full_q1_base = None
        self._full_q0_s = None
        super().__init__(agent, args, device)
        self._init_qwall_fns()

    def _init_qwall_fns(self):
        agent, args = self.agent, self.args
        q_dt = self.q_dtype
        mode = self.mode
        sd, zd = self.s_dim, self.zs_dim
        critic = agent.q_critic

        def qwall_qbar(actions_k, q0_in_static, zsa1_b, q1_b, q0_s):
            if mode == "sa":
                return eval_sa_heads_from_terms(
                    agent.fixed_encoder, critic, actions_k, zsa1_b, q0_s, q1_b, state_dim=sd, zs_dim=zd, dtype=q_dt
                ).mean(-1)
            return eval_qwall_heads_from_terms(
                agent.fixed_encoder, critic, actions_k, zsa1_b, q1_b, zs_dim=zd, dtype=q_dt
            ).mean(-1)

        def qwall_head_sums(actions_k, states, q0_in_static, zsa1_b, q1_b, q0_s):
            if mode == "sa":
                q = eval_sa_heads_from_terms(
                    agent.fixed_encoder, critic, actions_k, zsa1_b, q0_s, q1_b, state_dim=sd, zs_dim=zd, dtype=q_dt
                )
                if critic.prior_coef:
                    q = q + critic.prior_scale() * critic.prior(states.float(), actions_k.float())
            else:
                q, zsa = eval_qwall_heads_from_terms(
                    agent.fixed_encoder, critic, actions_k, zsa1_b, q1_b, zs_dim=zd, dtype=q_dt, return_zsa=True
                )
                if critic.prior_coef:
                    px = q0_in_static.float().unsqueeze(0).expand(actions_k.shape[0], -1, -1)
                    pa = zsa.float() if critic.prior_act_dim > 0 else None
                    q = q + critic.prior_scale() * critic.prior(px, pa)
            return q.double().sum(0)

        def qwall_qw(actions_k, states, weights, q0_in_static, zsa1_b, q1_b, q0_s):
            if mode == "sa":
                q = eval_sa_heads_from_terms(
                    agent.fixed_encoder, critic, actions_k, zsa1_b, q0_s, q1_b, state_dim=sd, zs_dim=zd, dtype=q_dt
                )
                if critic.prior_coef:
                    q = q + critic.prior_scale() * critic.prior(states.float(), actions_k.float())
            else:
                q, zsa = eval_qwall_heads_from_terms(
                    agent.fixed_encoder, critic, actions_k, zsa1_b, q1_b, zs_dim=zd, dtype=q_dt, return_zsa=True
                )
                if critic.prior_coef:
                    px = q0_in_static.float().unsqueeze(0).expand(actions_k.shape[0], -1, -1)
                    pa = zsa.float() if critic.prior_act_dim > 0 else None
                    q = q + critic.prior_scale() * critic.prior(px, pa)
            return (q * weights).sum(-1)

        def qwall_qw_direct(actions_k, q0_in, zs, weights):
            """Differentiable in BOTH actions_k AND q0_in (for attach mode)."""
            D, N, _ = actions_k.shape
            H = critic.heads
            zsa1_b = F.linear(zs.to(q_dt), agent.fixed_encoder.zsa1.weight[:, :zd].to(q_dt), agent.fixed_encoder.zsa1.bias.to(q_dt))
            q0_dt = q0_in.to(q_dt)
            p0 = torch.bmm(q0_dt.unsqueeze(0).expand(H, -1, -1), critic.q0_w.to(q_dt)) + critic.q0_b.to(q_dt)
            p0_f = p0.float()
            h0 = (p0_f / p0_f.abs().mean(-1, keepdim=True).clamp_min(1e-8)).to(q_dt)
            if critic.use_emb:
                q1_b = (
                    torch.bmm(h0, critic.q1_w[:, :zd, :].to(q_dt))
                    + torch.bmm(zs.to(q_dt).unsqueeze(0).expand(H, -1, -1), critic.q1_w[:, 2 * zd :, :].to(q_dt))
                    + critic.q1_b.to(q_dt)
                )
            else:
                q1_b = torch.bmm(h0, critic.q1_w.to(q_dt)) + critic.q1_b.to(q_dt)
            q, zsa = eval_qwall_heads_from_terms(
                agent.fixed_encoder, critic, actions_k, zsa1_b, q1_b, zs_dim=zd, dtype=q_dt, return_zsa=True
            )
            if critic.prior_coef:
                px = q0_in.float().unsqueeze(0).expand(D, -1, -1)
                pa = zsa.float() if critic.prior_act_dim > 0 else None
                q = q + critic.prior_scale() * critic.prior(px, pa)
            return (q * weights).sum(-1)

        # Keep eager for the variable-None signature in qwall_qw / qwall_qbar if compile struggles on ROCm
        self.qw_val_fn = qwall_qbar
        self.qw_head_fn = qwall_head_sums
        self.qw_grad_fn = qwall_qw
        self.qw_grad_direct_fn = qwall_qw_direct
        self.qw_diag_fn = qwall_qbar

    @torch.no_grad()
    def _build_q0_in(self, obs: torch.Tensor, zs: torch.Tensor, z: torch.Tensor | None) -> torch.Tensor:
        if self.mode == "sa":
            return obs
        w_code = self.agent.weight_reader.encode(
            self.agent.actor, self.agent.actor_encoder, self.agent.q_critic,
            detach_actor=True, detach_encoder=True,
        )
        w_exp = w_code.unsqueeze(0).expand(obs.shape[0], -1)
        if self.mode == "w_only":
            return w_exp
        _, stem_h, trunk_h, logits = None, None, None, None
        logits, stem_h, trunk_h, _ = actor_forward_with_acts(self.agent.actor, obs, zs, z)
        return pack_q0_in(self.mode, w_code=w_exp, stem_h=stem_h, trunk_h=trunk_h, logits=logits, obs=None, action=None)

    @torch.no_grad()
    def state_terms(self, states: torch.Tensor, obs_for_actor: torch.Tensor | None = None, z: torch.Tensor | None = None):
        zs = self.agent.fixed_encoder.zs(states)
        act_obs = states if obs_for_actor is None else obs_for_actor
        zs_actor = self.agent.actor_encoder.zs(act_obs)
        q0_in = self._build_q0_in(act_obs, zs_actor, z)
        zsa1_b, q1_b, q0_s = precompute_qwall_state_terms(
            self.agent.fixed_encoder, self.agent.q_critic,
            states=states, zs=zs, q0_in_static=q0_in,
            mode=self.mode, state_dim=self.s_dim, zs_dim=self.zs_dim, dtype=self.q_dtype,
        )
        return q0_in, zsa1_b, q1_b, q0_s

    @torch.no_grad()
    def _refresh_actor_critic_terms(self):
        """Cache precomputed critic state terms for the full [N] and mean [N0] rows at current actor weights."""
        zs_full = self.agent.fixed_encoder.zs(self.critic_observations)
        q0_full = self._build_q0_in(self.observations, self.actor_zs, self.state_z)
        zsa1_f, q1_f, q0s_f = precompute_qwall_state_terms(
            self.agent.fixed_encoder, self.agent.q_critic,
            states=self.critic_observations, zs=zs_full, q0_in_static=q0_full,
            mode=self.mode, state_dim=self.s_dim, zs_dim=self.zs_dim, dtype=self.q_dtype,
        )
        self._full_zs = zs_full
        self._full_q0_in = q0_full
        self._full_zsa1 = zsa1_f
        self._full_q1_base = q1_f
        self._full_q0_s = q0s_f
        n0 = self.N0
        self._mean_terms = (
            q0_full[:n0],
            zsa1_f[:n0],
            q1_f[:, :n0, :],
            (q0s_f[:, :n0, :] if q0s_f is not None else None),
        )

    @torch.no_grad()
    def draw_values(self, terms, alpha, beta, seed):
        count = self.args.actor_validation_samples
        q0_in, zsa1_b, q1_b, q0_s = terms
        self.validation_generator.manual_seed(seed)
        concentration = torch.stack((alpha, beta), -1)[None].expand(count, -1, -1, -1)
        native = torch._sample_dirichlet(concentration, generator=self.validation_generator)[..., 0]
        actions = 2.0 * native.clamp(1e-6, 1.0 - 1e-6) - 1.0
        c = self.val_chunk
        return torch.cat([self.qw_val_fn(actions[i : i + c], q0_in, zsa1_b, q1_b, q0_s).double() for i in range(0, count, c)], 0)

    @torch.no_grad()
    def head_draw_means(self, states, terms, alpha, beta, seed):
        count = self.args.actor_validation_samples
        q0_in, zsa1_b, q1_b, q0_s = terms
        self.validation_generator.manual_seed(seed)
        concentration = torch.stack((alpha, beta), -1)[None].expand(count, -1, -1, -1)
        native = torch._sample_dirichlet(concentration, generator=self.validation_generator)[..., 0]
        actions = 2.0 * native.clamp(1e-6, 1.0 - 1e-6) - 1.0
        c = self.val_chunk
        total = sum(self.qw_head_fn(actions[i : i + c], states, q0_in, zsa1_b, q1_b, q0_s) for i in range(0, count, c))
        return total / count

    @torch.no_grad()
    def expected_q_gain(self, reference_alpha, reference_beta, candidate_alpha, candidate_beta, seed):
        count, n = self.args.actor_validation_samples, self.N0
        ref_a, ref_b, cand_a, cand_b = (x[:n] for x in (reference_alpha, reference_beta, candidate_alpha, candidate_beta))
        if self._ref_values is None or self._ref_key != seed:
            self._ref_values = self.draw_values(self._mean_terms, ref_a, ref_b, seed)
            self._ref_key = seed
        if self.any_direct_attach:
            # Candidate weights changed w_code / activations -> evaluate candidate at its own terms!
            cand_terms = self.state_terms(self.critic_observations[:n], self.observations[:n], None)
        else:
            cand_terms = self._mean_terms
        paired = self.draw_values(cand_terms, cand_a, cand_b, seed) - self._ref_values
        return paired.mean(), (paired.var(0, unbiased=True).sum() / count).sqrt() / n

    def _compute_actor_gradient(self):
        args = self.args
        self._refresh_actor_critic_terms()
        total_draws = args.actor_gradient_passes * args.pathwise_samples
        chunk = self.grad_chunk
        n_chunks = total_draws // chunk
        inv_chunks = 1.0 / float(n_chunks)

        if not self.any_direct_attach:
            q0_in, zsa1_b, q1_b, q0_s = self._full_q0_in, self._full_zsa1, self._full_q1_base, self._full_q0_s
            alpha, beta = self.agent.policy(self.observations, self.actor_zs, self.state_z)
            a_leaf = alpha.detach().requires_grad_(True)
            b_leaf = beta.detach().requires_grad_(True)
            dist = Beta(a_leaf, b_leaf, validate_args=False)
            da_acc = torch.zeros_like(alpha, dtype=torch.float64)
            db_acc = torch.zeros_like(beta, dtype=torch.float64)
            for _ in range(n_chunks):
                native = dist.rsample((chunk,)).clamp(1e-6, 1.0 - 1e-6)
                q = self.qw_grad_fn(2.0 * native - 1.0, self.critic_observations, self.row_weights, q0_in, zsa1_b, q1_b, q0_s)
                ga, gb = torch.autograd.grad(q.mean(), (a_leaf, b_leaf))
                da_acc.add_(ga.double(), alpha=inv_chunks)
                db_acc.add_(gb.double(), alpha=inv_chunks)
            grad = flat_actor(torch.autograd.grad((alpha, beta), self.parameters, (da_acc.float(), db_acc.float())))
            gnorm = float(grad.norm().item())
            self._last_action_gnorm = gnorm
            self._last_direct_gnorm = 0.0
            self._last_w_gnorm = 0.0
            self._last_act_gnorm = 0.0
            self._last_direct_cos = 0.0
            self.gradient_sum.copy_(grad.double())
            return

        # Attached mode: exact total derivative d/dtheta E[Q(w(theta), act(s; theta), zsa(s, a_theta))]
        # via single actor/weight forward + leaf pullback averaged over action draw chunks.
        actor = self.agent.actor
        logits, stem_h, trunk_h, _ = actor_forward_with_acts(actor, self.observations, self.actor_zs, self.state_z)
        alpha, beta = beta_shapes(logits, actor.beta_head)
        w_code = self.agent.weight_reader.encode(
            actor, self.agent.actor_encoder, self.agent.q_critic,
            detach_actor=(not self.w_grad_attach), detach_encoder=True,
        )
        w_exp = w_code.unsqueeze(0).expand(self.observations.shape[0], -1)
        s_in = stem_h if self.act_grad_attach else stem_h.detach()
        t_in = trunk_h if self.act_grad_attach else trunk_h.detach()
        l_in = logits if self.act_grad_attach else logits.detach()
        if self.mode == "w_only":
            q0_live = w_exp
        else:
            q0_live = pack_q0_in(self.mode, w_code=w_exp, stem_h=s_in, trunk_h=t_in, logits=l_in, obs=None, action=None)

        a_leaf = alpha.detach().requires_grad_(True)
        b_leaf = beta.detach().requires_grad_(True)
        q0_leaf = q0_live.detach().requires_grad_(True)
        zs_det = self._full_zs.detach()
        dist = Beta(a_leaf, b_leaf, validate_args=False)

        da_acc = torch.zeros_like(alpha, dtype=torch.float64)
        db_acc = torch.zeros_like(beta, dtype=torch.float64)
        dq0_acc = torch.zeros_like(q0_live, dtype=torch.float64)
        for _ in range(n_chunks):
            native = dist.rsample((chunk,)).clamp(1e-6, 1.0 - 1e-6)
            q = self.qw_grad_direct_fn(2.0 * native - 1.0, q0_leaf, zs_det, self.row_weights)
            ga, gb, gq0 = torch.autograd.grad(q.mean(), (a_leaf, b_leaf, q0_leaf))
            da_acc.add_(ga.double(), alpha=inv_chunks)
            db_acc.add_(gb.double(), alpha=inv_chunks)
            dq0_acc.add_(gq0.double(), alpha=inv_chunks)

        dq0_f = dq0_acc.float()
        g_action = flat_actor(torch.autograd.grad((alpha, beta), self.parameters, (da_acc.float(), db_acc.float()), retain_graph=True))
        g_direct_parts = torch.autograd.grad(q0_live, self.parameters, dq0_f, allow_unused=True)
        g_direct = flat_actor([torch.zeros_like(p) if g is None else g for p, g in zip(self.parameters, g_direct_parts)])
        g_total = g_action + g_direct

        an = float(g_action.norm().item())
        dn = float(g_direct.norm().item())
        self._last_action_gnorm = an
        self._last_direct_gnorm = dn
        self._last_direct_cos = float((g_action @ g_direct) / max(an * dn, 1e-12)) if (an > 0 and dn > 0) else 0.0
        if self.mode == "w_act":
            wd = self.agent.weight_reader.total_dim
            self._last_w_gnorm = float(dq0_f[:, :wd].norm().item()) if self.w_grad_attach else 0.0
            self._last_act_gnorm = float(dq0_f[:, wd:].norm().item()) if self.act_grad_attach else 0.0
        elif self.mode == "w_only":
            self._last_w_gnorm = float(dq0_f.norm().item())
            self._last_act_gnorm = 0.0
        else:
            self._last_w_gnorm = 0.0
            self._last_act_gnorm = float(dq0_f.norm().item())

        self.gradient_sum.copy_(g_total.double())

    @torch.no_grad()
    def predicted_head_gains(self, reference, candidate, seed, *, cand_terms=None):
        """Per-state, per-head gain [N0, K] of `candidate` over `reference` (uses cand_terms when attached)."""
        states, ref_terms = self.critic_observations[: self.N0], self._mean_terms
        ct = ref_terms if cand_terms is None else cand_terms
        return self.head_draw_means(states, ct, *candidate, seed) - self.head_draw_means(states, ref_terms, *reference, seed)

    def _train_rows(
        self,
        observations,
        native_actions,
        old_logprobs,
        *,
        critic_observations=None,
        old_alpha=None,
        old_beta=None,
        encoder_version=None,
        skip_distill: bool = False,
    ):
        self.load_rollout(observations, native_actions, old_logprobs, critic_observations)
        self._ref_values, self._ref_key = None, None
        with torch.no_grad():
            if old_alpha is None or old_beta is None:
                old_alpha, old_beta = (x.clone() for x in self._policy())
            self._set_kl_reference(old_alpha, old_beta)
            if self.graphs is None:
                self.capture()
            limit = self.args.actor_kl_target - self.args.actor_kl_margin
            initial_kl = self._current_kl()
            if not math.isfinite(initial_kl) or initial_kl > limit:
                raise ValueError(f"stored behavior law outside KL budget at init: {initial_kl:.6f} > {limit:.6f}")
            for saved, parameter in zip(self.behavior_weights, self.parameters):
                saved.copy_(parameter)
            self._refresh_actor_critic_terms()
            mode = "frozen_init" if skip_distill else self.args.zs_snapshot
            distill_before = distill_after = distill_steps = fallback = math.nan
            self.distill_cg_residual = None
            if mode == "distill":
                distill_before, distill_after, distill_steps, switched = self._distill_switch(old_alpha, old_beta, limit)
                switch_kl, fallback = distill_before, float(not switched)
                start_kl = distill_after if switched else 0.0
            else:
                switch_kl, switched, start_kl = math.nan, False, 0.0
            budget = limit - start_kl
            for saved, parameter in zip(self.rollback_weights, self.parameters):
                saved.copy_(parameter)

        self._compute_actor_gradient()

        with torch.no_grad():
            raw_norm = self.gradient_sum.norm()
            multiplier = (self.args.max_grad_norm / (raw_norm + 1e-6)).clamp(max=1.0)
            gradient = self.gradient_sum * multiplier
        direction, fisher_direction, residual = self.solve(gradient, compute_probe=True)

        with torch.no_grad():
            quadratic, linear, residual_value, raw_norm_val = torch.stack((
                direction @ fisher_direction,
                gradient @ direction,
                residual,
                raw_norm,
            )).tolist()
            accepted, scale, gain, sem = False, 0.0, 0.0, 0.0
            valid_direction = math.isfinite(quadratic) and quadratic > 0 and math.isfinite(linear) and linear > 0 and budget > 0
            seed = self.args.seed + 1700003 + 1009 * self.burst_number
            self.burst_number += 1
            if valid_direction:
                self._ls_dir.copy_(direction.float())
                proposed = math.sqrt(2.0 * budget / quadratic)
                feasible, upper = None, None
                for _ in range(self.args.actor_kl_backtracks):
                    measured = self._candidate_kl(proposed)
                    if math.isfinite(measured) and measured <= limit:
                        feasible = proposed
                        break
                    upper = proposed
                    excess = measured - start_kl
                    proposed *= min(0.9, math.sqrt(budget / excess)) if math.isfinite(measured) and excess > 0 else 0.5
                if feasible is not None and upper is None:
                    for _ in range(4):
                        proposed = feasible * 2.0
                        measured = self._candidate_kl(proposed)
                        if not math.isfinite(measured) or measured > limit:
                            upper = proposed
                            break
                        feasible = proposed
                if feasible is not None and upper is not None:
                    self._ls_lo.fill_(feasible)
                    self._ls_hi.fill_(upper)
                    self._ls_limit.fill_(limit)
                    self.graphs[2].replay()
                    feasible = float(self._ls_lo.item())
                if feasible is not None:
                    scale = feasible
                    for trial in range(self.args.actor_gain_trials):
                        if trial == 0:
                            kl_ok = True
                        else:
                            measured = self._candidate_kl(scale)
                            kl_ok = math.isfinite(measured) and measured <= limit
                        if kl_ok:
                            self._set_candidate(direction, scale)
                            alpha, beta = self._policy()
                            gain_tensor, sem_tensor = self.expected_q_gain(old_alpha, old_beta, alpha, beta, seed)
                            gain, sem = torch.stack((gain_tensor, sem_tensor)).tolist()
                        else:
                            gain, sem = math.nan, math.nan
                        good = math.isfinite(gain) and math.isfinite(sem) and gain >= -self.args.actor_gain_se_multiplier * sem
                        if good and kl_ok:
                            accepted = True
                            break
                        scale *= 0.5
            if not accepted:
                self._restore_actor()
                scale, gain, sem = 0.0, 0.0, 0.0
                if switched:
                    alpha, beta = self._policy()
                    gain_tensor, sem_tensor = self.expected_q_gain(old_alpha, old_beta, alpha, beta, seed)
                    gain, sem = torch.stack((gain_tensor, sem_tensor)).tolist()
                    if not (math.isfinite(gain) and math.isfinite(sem) and gain >= -self.args.actor_gain_se_multiplier * sem):
                        self._restore_behavior()
                        switched, gain, sem = False, 0.0, 0.0
            if switched and encoder_version is not None:
                self.snapshot_version = encoder_version
            joint = self._current_kl()
            cg_iters_val = int(self.cg_count.item())
            if not skip_distill:
                self.zs_report = {
                    "zs_switch_kl": switch_kl,
                    "zs_switch_accepted": int(switched),
                    "zs_snapshot_lag": (encoder_version - self.snapshot_version) if encoder_version is not None else 0,
                    "zs_distill_kl_before": distill_before,
                    "zs_distill_kl_after": distill_after,
                    "zs_distill_steps": float(distill_steps) if math.isfinite(distill_steps) else math.nan,
                    "zs_distill_fallback": fallback,
                }
            self.last_report = {
                "accepted": int(accepted),
                "joint_kl": float(joint),
                "estimated_q_gain": float(gain),
                "estimated_q_gain_se": float(sem),
                "budget_utilization": float(joint / limit) if limit > 0 else math.nan,
                "gradient_norm": float(raw_norm_val),
                "natural_step_scale": float(scale),
                "cg_iterations": float(cg_iters_val),
                "cg_true_relative_residual": float(residual_value),
            }
            return int(accepted or switched)


@torch.no_grad()
def fast_diagnostic_values_qwall(
    agent: QWallAgent,
    actor_trainer: QWallActorTrainer,
    obs: torch.Tensor,
    critic_obs: torch.Tensor,
    next_obs: torch.Tensor,
    critic_next_obs: torch.Tensor,
    terminations: torch.Tensor,
    truncations: torch.Tensor,
    *,
    baseline_samples: int,
    dtype: torch.dtype,
):
    """Per-step expected Q diagnostics [N] for current and next states."""
    def eval_state(o, co):
        alpha, beta = agent.policy(o)
        conc = torch.stack((alpha, beta), -1)[None].expand(baseline_samples, -1, -1, -1)
        native = torch._sample_dirichlet(conc)[..., 0].clamp(1e-6, 1.0 - 1e-6)
        actions = 2.0 * native - 1.0
        q0_in, zsa1_b, q1_b, q0_s = actor_trainer.state_terms(co, o, None)
        c = actor_trainer.diag_chunk
        total = sum(
            actor_trainer.qw_diag_fn(actions[i : i + c], q0_in, zsa1_b, q1_b, q0_s).sum(0)
            for i in range(0, baseline_samples, c)
        )
        return total / float(baseline_samples)

    values = eval_state(obs, critic_obs)
    next_values = torch.zeros_like(values)
    # Match v7: fill shifted next values within each rollout; evaluate bootstrap / truncation rows
    num_steps, num_envs = terminations.shape
    v2 = values.view(num_steps, num_envs)
    nv2 = next_values.view(num_steps, num_envs)
    if num_steps > 1:
        nv2[:-1].copy_(v2[1:])
    last_mask = torch.zeros(num_steps, num_envs, device=values.device, dtype=torch.bool)
    last_mask[-1] = True
    need_eval = (last_mask | truncations.bool()).flatten()
    if need_eval.any():
        idx = need_eval.nonzero(as_tuple=False).squeeze(-1)
        next_values[idx] = eval_state(next_obs[idx], critic_next_obs[idx])
    return values, next_values


def main():
    args = _base_validate_args(tyro.cli(Args))
    if args.estimator != "pathwise_fisher":
        raise ValueError("qsd_fast_ens_qwall_v1 implements pathwise_fisher only")
    if args.ensemble_heads < 2:
        raise ValueError("ensemble_heads must be >= 2")
    if not (0 < args.trust_min_kl <= args.actor_kl_target <= args.trust_max_kl and args.trust_growth >= 1.0):
        raise ValueError("need 0 < trust_min_kl <= actor_kl_target <= trust_max_kl and trust_growth >= 1")
    if not args.critic_feature_cache or args.next_policy_samples != 2:
        raise ValueError("requires cached features and next_policy_samples == 2")
    if args.batch_size % args.fisher_chunks != 0 or args.fisher_chunks % 2:
        raise ValueError("batch_size must be divisible by an even fisher_chunks")
    if args.indexed and not (args.use_fused_c_rollout and args.env_id == "HalfCheetah-v4"):
        raise ValueError("indexed behavior runs in the fused C rollout (HalfCheetah-v4 only)")

    configure_runtime(
        cudnn_deterministic=args.torch_deterministic,
        matmul_precision="high" if not args.torch_deterministic else "highest",
        allow_tf32=not args.torch_deterministic,
    )
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda")
    horizon = episode_horizon(args.env_id) if args.staggered_starts and args.num_envs > 1 else 0
    args.num_iterations = (args.total_timesteps - horizon * args.num_envs) // args.batch_size
    if args.num_iterations <= 0:
        raise ValueError("total_timesteps must cover warmup and at least one full rollout")

    run_name = f"{args.env_id}__{args.exp_name}__{args.seed}__{int(time.time())}"
    run_dir = Path("runs") / run_name
    stopping = {"signal": None}

    def request_stop(number, _frame):
        stopping["signal"] = number

    previous_handlers = {number: signal.signal(number, request_stop) for number in (signal.SIGTERM, signal.SIGINT)}
    with ExitStack() as resources:
        for number, handler in previous_handlers.items():
            resources.callback(signal.signal, number, handler)
        writer = SummaryWriter(str(run_dir))
        resources.callback(writer.close)
        writer.add_text("hyperparameters", "|param|value|\n|-|-|\n" + "\n".join(f"|{k}|{v}|" for k, v in vars(args).items()))

        envs = make_training_env(args, run_name)
        resources.callback(envs.close)
        agent = QWallAgent(envs, args, device).to(device)
        buffer = RecencyLAPBuffer(args.history_span, args.batch_size, args.history_decay, agent.state_dim, agent.action_dim, device)
        trainer = QWallCriticTrainer(agent, buffer, args, device)
        actor_trainer = QWallActorTrainer(agent, args, device)
        pess_sigma_index = trainer.metric_names.index("pess_sigma")
        trust = HindsightTrust(args)
        policy_statistics = graph_compile(agent.policy) if args.compile else agent.policy
        diagnostic_generator = torch.Generator(device=device).manual_seed(args.seed + 7919)

        writer.add_text(
            "qwall/layout",
            f"mode={args.critic_input} w_source={args.w_source} w_grad={args.w_grad} act_grad={args.act_grad} "
            f"include_critic={args.include_critic_weights} w_dim={agent.weight_reader.total_dim} "
            f"q0_in_dim={agent.q_critic.q0_in_dim} use_emb={agent.q_critic.use_emb}",
        )

        gae_fn = make_gae_fn(args)
        obs_shape = envs.single_observation_space.shape
        d = agent.action_dim
        low, high = (value.cpu().numpy() for value in (agent.action_low, agent.action_high))
        host_actor = FastZsHostActor(
            agent.actor, agent.actor_encoder, args.num_envs, low, high,
            beta_head=args.beta_head, seed=args.seed, num_threads=args.host_actor_threads,
        )
        resources.callback(host_actor.close)

        def act(observations):
            native, actions, ba, bb = host_actor.act(observations)
            return native, actions.reshape((args.num_envs,) + agent.action_shape), ba, bb

        transfer = RolloutTransfer(
            args.num_steps, args.num_envs, obs_shape, device,
            store_transition_observations=True, non_blocking=args.non_blocking_transfers,
            fields={
                "observations": obs_shape,
                "native_actions": (d,),
                "behavior_alpha": (d,),
                "behavior_beta": (d,),
                "raw_observations": obs_shape,
                "raw_next": obs_shape,
                "raw_rewards": (1,),
                "env_ids": (1,),
            },
        )
        resources.callback(transfer.close)
        obs_norm = TrackingObsNorm(args.num_envs, obs_shape)
        rew_norm = VectorRewardNorm(args.num_envs, args.gamma)
        env_ids = np.arange(args.num_envs, dtype=np.float32)[:, None]
        timer = PhaseTimer()
        start_time = time.perf_counter()
        suppress = np.zeros(args.num_envs, dtype=bool)
        if horizon:
            phases = compute_phase_offsets(args.num_envs, horizon, args.seed)
            writer.add_text("initial_phase_offsets", ",".join(map(str, phases)))
            warm = run_phase_warmup(
                envs, obs_norm=obs_norm, rew_norm=rew_norm, act_fn=lambda obs: act(obs)[1],
                horizon=horizon, phase_offsets=phases, seed=args.seed,
            )
            next_obs_np, global_step, suppress = warm.next_obs, warm.transitions, warm.suppress_mask
        else:
            raw, _ = envs.reset(seed=args.seed)
            next_obs_np, global_step = obs_norm.normalize(raw), 0
        writer.add_scalar("timing/warmup_s", time.perf_counter() - start_time, global_step)

        if args.indexed:
            if not hasattr(envs, "_models"):
                raise ValueError("the indexed fused rollout needs the native MuJoCo vector env")
            fused_rollout = FusedCheetahRolloutIndexed(
                envs, agent.actor, agent.actor_encoder, obs_norm, rew_norm, transfer,
                next_obs_np, suppress, low, high,
                beta_head=args.beta_head, seed=args.seed + 9973, num_threads=args.rollout_threads,
                heads=args.ensemble_heads, index_width=args.index_width, z_seed=args.seed + 31,
            )
            resources.callback(fused_rollout.close)
        else:
            fused_rollout = None
            if args.use_fused_c_rollout and args.env_id == "HalfCheetah-v4" and hasattr(envs, "_models"):
                fused_rollout = FusedCheetahRollout(
                    envs, agent.actor, agent.actor_encoder, obs_norm, rew_norm, transfer,
                    next_obs_np, suppress, low, high,
                    beta_head=args.beta_head, seed=args.seed + 9973, num_threads=args.rollout_threads,
                )
                resources.callback(fused_rollout.close)

        interval_start, interval_step = time.perf_counter(), global_step
        steps_per_round = args.critic_updates_per_rollout // args.num_rounds

        @torch.no_grad()
        def trust_record(rnd, b_obs, b_critic_obs, batch):
            policy_obs = b_critic_obs if rnd else b_obs
            current = tuple(p.detach().clone() for p in actor_trainer.parameters)
            points = []
            for weight in (0.0, 0.5, 1.0):
                for parameter, base, moved in zip(actor_trainer.parameters, actor_trainer.rollback_weights, current):
                    parameter.copy_(torch.lerp(base, moved, weight))
                points.append(tuple(x.clone() for x in policy_statistics(policy_obs)))
            for parameter, moved in zip(actor_trainer.parameters, current):
                parameter.copy_(moved)
            seed = args.seed + 1700003 + 1009 * (actor_trainer.burst_number - 1)
            cand_terms = (
                actor_trainer.state_terms(actor_trainer.critic_observations[: actor_trainer.N0], actor_trainer.observations[: actor_trainer.N0], None)
                if actor_trainer.any_direct_attach
                else None
            )
            trust.record(
                batch.fields["raw_observations"].flatten(0, 1).clone(),
                batch.fields["env_ids"].flatten(0, 1).clone(),
                *points,
                actor_trainer.last_report.get("estimated_q_gain", math.nan),
                seed,
                actor_trainer.predicted_head_gains(points[0], points[2], seed, cand_terms=cand_terms),
                actor_trainer.last_report.get("joint_kl", math.nan),
            )

        for iteration in range(1, args.num_iterations + 1):
            if stopping["signal"] is not None:
                break
            if fused_rollout is not None:
                with timer.span("rollout", use_cuda=False):
                    fused_rollout.refresh_weights()
                with timer.span("env", use_cuda=False):
                    n_eps, ep_steps, ep_envs, ep_rets, ep_lens = fused_rollout.run(args.num_steps)
                base_step = global_step
                global_step += args.num_steps * args.num_envs
                for k in range(n_eps):
                    ep_gstep = base_step + (int(ep_steps[k]) + 1) * args.num_envs
                    val = float(ep_rets[k])
                    writer.add_scalar("charts/episodic_return", val, ep_gstep)
                    writer.add_scalar("charts/episodic_length", float(ep_lens[k]), ep_gstep)
                    print(f"global_step={ep_gstep}, episodic_return={val}")
            else:
                host_actor.refresh()
                for step in range(args.num_steps):
                    with timer.span("rollout", use_cuda=False):
                        observations = next_obs_np
                        raw_observations = obs_norm.raw.copy()
                        native, actions, behavior_alpha, behavior_beta = act(observations)
                    with timer.span("env", use_cuda=False):
                        raw_next, raw_rewards, terminated, truncated, infos = envs.step(actions)
                    with timer.span("normalize_transfer", use_cuda=False):
                        raw_transition = raw_transition_observations(raw_next, terminated, truncated, infos)
                        rewards = rew_norm.normalize(raw_rewards, terminated)
                        next_obs_np, transition = obs_norm.normalize_step(raw_next, terminated, truncated, infos)
                        transfer.push(
                            step, rewards, terminated, truncated,
                            transition_observations=transition,
                            observations=observations,
                            native_actions=native,
                            behavior_alpha=behavior_alpha,
                            behavior_beta=behavior_beta,
                            raw_observations=raw_observations,
                            raw_next=raw_transition,
                            raw_rewards=np.asarray(raw_rewards)[:, None],
                            env_ids=env_ids,
                        )
                    global_step += args.num_envs
                    for index, info in enumerate(infos.get("final_info", ())):
                        if info and "episode" in info:
                            if suppress[index]:
                                suppress[index] = False
                                continue
                            value = float(info["episode"]["r"])
                            writer.add_scalar("charts/episodic_return", value, global_step)
                            writer.add_scalar("charts/episodic_length", float(info["episode"]["l"]), global_step)
                            print(f"global_step={global_step}, episodic_return={value}")

            with timer.span("targets"), torch.no_grad():
                batch = transfer.upload()
                b_obs = batch.fields["observations"].flatten(0, 1).clone()
                b_native = batch.fields["native_actions"].flatten(0, 1).clone()
                b_alpha = batch.fields["behavior_alpha"].flatten(0, 1).clone()
                b_beta = batch.fields["behavior_beta"].flatten(0, 1).clone()
                b_logprobs = (Beta(b_alpha, b_beta, validate_args=False).log_prob(b_native) - agent.log_action_scale).sum(-1)
                trainer.set_normalizers(obs_norm, rew_norm)
                b_critic_obs, b_critic_next_obs = canonical_observation_pairs(
                    batch.fields["raw_observations"].flatten(0, 1),
                    batch.fields["raw_next"].flatten(0, 1),
                    batch.fields["env_ids"].flatten(0, 1),
                    trainer.obs_means,
                    trainer.obs_scales,
                )
                b_values, next_values = fast_diagnostic_values_qwall(
                    agent, actor_trainer, b_obs, b_critic_obs,
                    batch.transition_observations.flatten(0, 1), b_critic_next_obs,
                    batch.terminations, batch.truncations,
                    baseline_samples=args.baseline_samples, dtype=actor_trainer.q_dtype,
                )
                reward_scale_snapshot = torch.as_tensor(np.sqrt(rew_norm.variances + rew_norm.epsilon), device=device, dtype=torch.float32)
                b_gae_values, b_gae_next_values, b_gae_rewards, _, _ = normalized_gae_inputs(
                    b_values, next_values, batch.fields["raw_rewards"], batch.fields["env_ids"], reward_scale_snapshot
                )
                _, returns = gae_fn(
                    b_gae_rewards.view(args.num_steps, args.num_envs),
                    b_gae_values.view(args.num_steps, args.num_envs),
                    batch.terminations, batch.truncations,
                    b_gae_next_values.view(args.num_steps, args.num_envs),
                    args.gamma, args.gae_lambda,
                )
                b_returns = returns.flatten().clone()
                buffer.add(batch.fields, batch.terminations, batch.truncations)
                trainer.record_rollout_snapshot()
            if stopping["signal"] is not None:
                break

            with torch.no_grad():
                behavior_kl_from_mean = exact_beta_kl_dimensions(b_alpha, b_beta, *policy_statistics(b_obs)).sum(-1).mean()
            actor_ready = trainer.updates > 0
            total_actor_updates = 0
            total_round_kl = 0.0
            round_kls = [0.0, 0.0, 0.0]
            round_gains = [0.0, 0.0, 0.0]
            critic_metrics_acc = torch.zeros(len(trainer.metric_names), device=device)
            for rnd in range(args.num_rounds):
                with timer.span("critic"):
                    seg_metrics = trainer.train_segment(steps_per_round, refresh_policy=True, refresh_norm=(rnd == 0))
                    critic_metrics_acc.add_(seg_metrics / float(args.num_rounds))
                with timer.span("update"):
                    last_round = rnd == args.num_rounds - 1
                    if last_round:
                        trust.update(actor_trainer, trainer, seg_metrics[pess_sigma_index])
                        if args.target == "ens_pess":
                            pess_beta, pess_gate = trust.pessimism()
                            trainer.pess_beta.fill_(pess_beta)
                            trainer.pess_gate.fill_(pess_gate)
                    if actor_ready:
                        actor_trainer.c_cal = trust.c_cal
                        if rnd == 0:
                            acc = actor_trainer.train_rollout(
                                b_obs, b_native, b_logprobs,
                                critic_observations=b_critic_obs,
                                old_alpha=b_alpha, old_beta=b_beta,
                                encoder_version=trainer.target_version,
                                skip_distill=False,
                            )
                        else:
                            with torch.no_grad():
                                r_alpha, r_beta = (x.clone() for x in policy_statistics(b_critic_obs))
                                r_logprobs = (
                                    Beta(r_alpha, r_beta, validate_args=False).log_prob(b_native) - agent.log_action_scale
                                ).sum(-1)
                            acc = actor_trainer.train_rollout(
                                b_critic_obs, b_native, r_logprobs,
                                critic_observations=b_critic_obs,
                                old_alpha=r_alpha, old_beta=r_beta,
                                encoder_version=trainer.target_version,
                                skip_distill=True,
                            )
                        total_actor_updates += acc
                        if last_round and acc:
                            trust_record(rnd, b_obs, b_critic_obs, batch)
                        r_kl = actor_trainer.last_report.get("joint_kl", 0.0)
                        r_gain = actor_trainer.last_report.get("estimated_q_gain", 0.0)
                        total_round_kl += r_kl
                        if rnd < 3:
                            round_kls[rnd] = r_kl
                            round_gains[rnd] = r_gain

            with timer.span("diagnostics"), torch.no_grad():
                alpha, beta = policy_statistics(b_obs)
                post_kl_dims = exact_beta_kl_dimensions(b_alpha, b_beta, alpha, beta)
                post_kl = post_kl_dims.sum()
                total_conc = alpha + beta
                physical_std = 2.0 * (alpha * beta / (total_conc.square() * (total_conc + 1.0))).sqrt()
                selection = b_obs[:: max(1, args.batch_size // 1024)]
                latent = agent.encoder.zs(selection.bfloat16()).float()
                fixed_latent = agent.fixed_encoder.zs(selection)
                actor_latent = agent.actor_encoder.zs(selection)
                centered = latent - latent.mean(0)
                gram = centered.T @ centered / max(1, latent.shape[0] - 1)
                latent_rank = gram.trace().square() / gram.square().sum().clamp_min(1e-12)
                eff_p = buffer.eff_priority[: buffer.size]
                priority_ess = eff_p.sum().square() / eff_p.square().sum().clamp_min(1e-12)
                index_z = sample_centered_gaussian_z(
                    (selection.shape[0],), args.ensemble_heads, device=device, generator=diagnostic_generator
                )
                index_alpha, index_beta = agent.policy(selection, None, index_z)
                mean_alpha, mean_beta = policy_statistics(selection)
                index_shift = (physical_mean_action(index_alpha, index_beta) - physical_mean_action(mean_alpha, mean_beta)).abs().mean()
                logged = gather_metrics({
                    "policy/index_mean_shift": index_shift,
                    "policy/behavior_kl_from_mean": behavior_kl_from_mean,
                    **{f"critic/{name}": value for name, value in zip(trainer.metric_names, critic_metrics_acc)},
                    "losses/entropy": (Beta(alpha, beta, validate_args=False).entropy() + agent.log_action_scale).sum(-1).mean(),
                    "losses/post_update_kl": post_kl,
                    "losses/explained_variance": explained_variance(b_gae_values, b_returns),
                    "policy/std_mean": physical_std.mean(),
                    "policy/concentration_mean": total_conc.mean(),
                    "sale/latent_participation_rank": latent_rank,
                    "sale/fixed_encoder_lag": (latent - fixed_latent).square().mean(),
                    "sale/actor_encoder_lag": (fixed_latent - actor_latent).square().mean(),
                    "history/k0_mass_fraction": buffer.k0_mass_fraction(),
                    "history/priority_ess": priority_ess,
                })
            for name, value in logged.items():
                if name != "losses/explained_variance" and not np.isfinite(value):
                    raise FloatingPointError(f"nonfinite metric {name}")
                writer.add_scalar(name, value, global_step)
            writer.add_scalar("qwall/action_grad_norm", actor_trainer._last_action_gnorm, global_step)
            writer.add_scalar("qwall/direct_grad_norm", actor_trainer._last_direct_gnorm, global_step)
            writer.add_scalar("qwall/direct_grad_cos", actor_trainer._last_direct_cos, global_step)
            writer.add_scalar("qwall/dq0_w_norm", actor_trainer._last_w_gnorm, global_step)
            writer.add_scalar("qwall/dq0_act_norm", actor_trainer._last_act_gnorm, global_step)
            writer.add_scalar("trust/eps", args.actor_kl_target, global_step)
            writer.add_scalar("trust/zs_distill_budget", args.zs_distill_budget, global_step)
            for name, value in trust.report.items():
                if math.isfinite(value):
                    writer.add_scalar(name, value, global_step)
            trust.report = {}
            writer.add_scalar("training/actor_updates", total_actor_updates, global_step)
            writer.add_scalar("training/total_round_kl", total_round_kl, global_step)
            writer.add_scalar("actor_trust/r1_kl", round_kls[0], global_step)
            writer.add_scalar("actor_trust/r2_kl", round_kls[1], global_step)
            writer.add_scalar("actor_trust/r3_kl", round_kls[2], global_step)
            writer.add_scalar("actor_trust/r1_gain", round_gains[0], global_step)
            writer.add_scalar("actor_trust/r2_gain", round_gains[1], global_step)
            writer.add_scalar("actor_trust/r3_gain", round_gains[2], global_step)
            writer.add_scalar("actor/zs_distill_tau", actor_trainer._last_distill_tau, global_step)
            writer.add_scalar("training/critic_updates", trainer.updates, global_step)
            for name, value in actor_trainer.zs_report.items():
                if math.isfinite(value):
                    writer.add_scalar(f"actor/{name}", value, global_step)
            for name, value in actor_trainer.last_report.items():
                if isinstance(value, (float, int)) and math.isfinite(value):
                    writer.add_scalar(f"actor_trust/{name}", value, global_step)
            now = time.perf_counter()
            writer.add_scalar("charts/SPS", global_step / (now - start_time), global_step)
            writer.add_scalar("charts/interval_SPS", (global_step - interval_step) / (now - interval_start), global_step)
            for phase, timing in timer.summary().items():
                writer.add_scalar(f"timing/{phase}_s", timing["total_s"], global_step)
            timer.reset()
            print(f"SPS: {int(global_step / (now - start_time))}", flush=True)
            interval_start, interval_step = time.perf_counter(), global_step


if __name__ == "__main__":
    main()

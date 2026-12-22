# qsd_fast_ens_v8: qsd_fast_ens_v7 + two orthogonal critic-side arms (docs/dg-diagnosis-neon.md section 12).
# Hypothesis: ens_v6's late plateau (~16.7k) is kf_B (refit curvature noise) growing as scalar Huber
#   regression of Q ~ 1750 resolves contrasts of ~0.03; a scale-invariant classification critic and a
#   latent that is trained to roll forward should both lower B (and the flip-cliff rate) without new knobs.
# --critic-dist hlgauss: each of the K heads outputs B=101 logits on signed-sqrt support
#   h(x) = sign(x)(sqrt(|x|+1)-1), u_b uniform on [-25, 65], sigma_hl = 0.75 bin. Readout (fp32):
#   Q_k = h^-1(sum_b softmax_b u_b) + delta_k (readout A: no variance-seeking action gradient). Head k
#   minimizes CE against HL-Gauss(h(y_shared - delta_k)) with v6's shared target, so the prior cancels on
#   visited (s, a). Physical Q_k feeds everything downstream (actor, Kalman probe, c_cal, LAP |TD|).
#   q3_b starts at the zero-mean MaxEnt tilt -c u_b, so Q(init) ~ 0 like the scalar head. Fused Triton
#   fwd / bwd-dx / dW+Adam kernels carry the 256 -> 101 head (bins padded to 128 in registers).
# --zsa-horizon H: the encoder loss unrolls zsa H steps on contiguous buffer sub-trajectories,
#   z^0 = zs(s_t), z^h = zsa(z^(h-1), a_(t+h-1)), matching sg(zs(s_(t+h))) and a linear reward head on the
#   standardized reward; training-time only. Defaults (scalar, H = 1) reproduce v7 bitwise.
# Base, qsd_fast_ens_v7: qsd_fast_ens_v6 on shared/fast_fused_rollout_indexed_v2 (indexed C rollout scratch sized
# for actor width <= 256; v1 rejected --actor-width 256). No algorithm change; width-agnostic otherwise.
# Base, qsd_fast_ens_v6: qsd_fast_ens_v4 + three fast-engine parity fixes (inherited from fast_v6):
#   1. fp32 Q readout: the head MLP runs in the actor/target q dtype, but the last layer (h2 @ q3_w + q3_b)
#      is now fp32. In fp16 |Q| >= 1024 has ULP 1, so per-head paired gains quantized to 0 past ~1M steps.
#   2. LAP priorities are OVERWRITTEN for sampled rows (q_sale_hist_v1's scatter_reduce amax,
#      include_self=False: the max among intra-batch duplicates), with signed block-sum deltas. The old
#      atomic_max never lowered a priority, so sampling decayed to pure recency (priority ESS constant).
#   3. zs_smart_tau_start defaults to False (tau was pinned at 0.25 and the actor-encoder lag doubled).
# --no-indexed (attribution): no indexed rows, plain fused rollout, radius = Kalman eps (share 1), i.e.
# qsd_fast_ens_v3's actor semantics with the fixes (the zero-output index head stays at init, unused).
# Base, qsd_fast_ens_v4: qsd_fast_ens_v3 + qsd_opt_v3's ensemble-INDEXED actor on the fast engine.
# - Actor: an odd index head on [stem(s), zs] adds logits sum_k out(even(x, z))_jk z_k, exactly zero at
#   z = 0, so the mean head is the base policy. z is uniform on the sqrt(K-1) sphere in {sum z = 0}.
# - Behavior: each env acts (stochastic Beta draws) with its own z, redrawn at every episode reset,
#   inside the fused 16-core C rollout (shared/fast_fused_rollout_indexed.c).
# - Update: 2N rows. Rows [0, N) are the mean head (z = 0) on Qbar; rows [N, 2N) are the same states at
#   fresh z per row and maximize Q_z^cal = sum_k w_k(z) (Q_k + prior_k), w = 1/K + c_cal/sqrt(K-1)(z - zbar).
#   The analytic Fisher/CG engine (fp16 trunk and fp32 exact) carries the index head's parameters; the trust
#   region is the joint 2N-row KL, the gain check and the hindsight probe score the mean head only.
# - c_cal = EMA[RMS(centered G_hat_s - G_real_s)/a] / EMA[RMS(Std_k G_k,s)/a] (opt_v3), and the radius is
#   eps / max(share_ema, 0.25), share = the mean head's KL / the joint KL (opt_v3's HindsightTrust).
# Hypothesis: posterior-sampled, episode-persistent behavior (deep-exploration style) explores along the
#   directions the ensemble disagrees on, while the mean head stays the greedy-in-Qbar policy.
# Base, qsd_fast_ens_v3: qsd_fast_ens_v2 with a radius-invariant ens_pess beta in normalized gain units:
#   beta = max(0, 1 - A) / EMA[sigma_Delta / G_hat]. A = Kalman posterior mean of the probe intercept (the
#   true/predicted first-order gain ratio; the curvature B r^2 that v2's G_hat - G_real double-counted is
#   the Kalman model's own term). sigma_Delta = RMS over probe states of Std_k (K-1) of the per-head gain
#   of the full move vs the reference at shared draws (prior included). v2's beta divided a gain error by
#   a LEVEL std and sat at 0.02-0.04, ~20x weaker than twin_min's implicit pessimism.
# Base, qsd_fast_ens_v2: qsd_fast_ens_v1 + qsd_fast_v1's lag-free hindsight Kalman trust radius, unified with
#   the ens_pess calibration: ONE probe per rollout re-scores the last accepted move (ref / half / full at
#   shared draws, current critic, re-canonicalized states) and feeds both the probe-space Kalman/EM radius
#   (z1 = G_full/G_hat, z2 = (r1/rh) G_half/G_hat) and beta's EMA[G_hat - G_real]. One host sync per rollout.
#   Exact speedup: the reference law's draw values are evaluated once per actor round (reused across gain trials).
# Base, qsd_fast_ens_v1: q_sale_delight_fast_v6's engine with qsd_opt_v2's K-head critic ensemble.
# - Critic: K TD7 heads on the shared SALE encoder (heads 0, 1 = the base twin, extra heads and
#   the frozen zero-sum action-sensitive prior p_k from qsd_opt_v2's RNG streams). Every head
#   regresses the SAME target; Q_k = MLP_k + 0.1 sqrt(td_ms) p_k, td_ms the running mean TD^2.
# - Target (ens_pess): base = lerp(twin_min, Qbar_targ - beta sigma_ens, gate), sigma over all K
#   target heads, beta = max(0, EMA[G_hat - G_real]) / EMA[sigma_target] from hindsight re-scoring
#   of the last accepted actor move; gate = 1 after two hindsight updates (twin_min before).
# - Engine: fast_v6's Triton fwd / bwd-dx / fused dW+Adam critic kernels run with the head
#   axis in the grid (K, .); the priority kernel also folds the td_ms EMA. Actor/target/eval
#   critic paths are compiled bmm over K heads, draw-chunked so draws x K stays bounded.
# - Actor (phase 1): fast_v6's pathwise Fisher engine on Qbar = mean_k Q_k (the prior cancels).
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
from scipy.special import erfcx
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl
import tyro
from torch.distributions import Beta
from torch.utils.tensorboard import SummaryWriter

from cleanrl.ppo_continuous_action_q_sale_delight_fast_v1 import FastAgent, PackedTwinCritic
from cleanrl.ppo_continuous_action_q_sale_delight_fast_v4 import (
    _add_step_kernel,
    _base_validate_args,
    _critic_bwd_dx_fused_kernel,
    _enc_bwd_dx_fused_kernel,
    _enc_zs_fwd_fused_kernel,
    _enc_zsa_fwd_fused_kernel,
    _recompute_block_sums_kernel,
    _sample_block_tree_kernel,
)
from cleanrl.ppo_continuous_action_q_sale_delight_fast_v5 import (
    Args as V5Args,
)
from cleanrl.ppo_continuous_action_q_sale_delight_v1 import rank_option
from cleanrl.ppo_continuous_action_q_sale_matched_actor_precision_v46 import (
    TrackingObsNorm,
    ZsActor,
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

# Intentional departures from fast_v6's twin engine (the K=2 parity tests relax exactly these).
PARITY_FIXES = frozenset({"fp32_q_readout", "lap_overwrite"})


@dataclass
class Args(V5Args):
    exp_name: str = Path(__file__).stem
    critic_graph_block_size: int = 32
    use_fused_c_rollout: bool = True
    rollout_threads: int = 16
    ensemble_heads: int = 8
    """critic heads K; K = 2 is the base twin"""
    prior_coef: float = 0.1
    """zero-sum frozen prior scale, in units of the running TD rms"""
    prior_width: int = 64
    td_rms_decay: float = 0.99
    target: Literal["twin_min", "ens_pess"] = "ens_pess"
    trust_ema: float = 0.9
    """EMA decay of the hindsight pessimism calibration"""
    trust: Literal["fixed", "hindsight"] = "hindsight"
    """hindsight: the probe-space Kalman posterior sets actor_kl_target each rollout"""
    trust_min_kl: float = 0.005
    trust_max_kl: float = 0.5
    trust_growth: float = 2.0
    """per-rollout multiplicative rate limit on the radius"""
    head_draw_budget: int = 20
    """max draws x heads per differentiated critic evaluation chunk (2x for no-grad chunks)"""
    zs_smart_tau_start: bool = False
    indexed: bool = True
    """the indexed actor + per-env z rollout (ens_v4); off: ens_v3's mean-head actor and plain fused rollout"""
    """v6: off (it pinned the distill tau); the tau cooldown is only read on the smart-start path"""
    index_width: int = 64
    """hidden width of the odd index head"""
    ccal_warmup_updates: int = 2
    """hindsight updates before c_cal leaves 1 (the raw ensemble spread)"""
    ccal_max: float = 4.0
    critic_dist: Literal["scalar", "hlgauss"] = "scalar"
    """hlgauss: B-bin HL-Gauss heads in signed-sqrt space (v8); scalar: v6's Huber heads"""
    hl_bins: int = 101
    hl_min: float = -25.0
    hl_max: float = 65.0
    hl_sigma_ratio: float = 0.75
    """HL-Gauss smoothing sigma in units of the bin width"""
    zsa_horizon: int = 1
    """H > 1: H-step latent rollout + reward head encoder loss (v8); 1: v6's one-step SALE loss"""


# =============================================================================
# HL-GAUSS IN SIGNED-SQRT SPACE (v8)
# =============================================================================
def signed_sqrt(x):
    """h(x) = sign(x) (sqrt(|x| + 1) - 1) (Pohlen et al. / R2D2 without the eps x term)."""
    return torch.sign(x) * (torch.sqrt(x.abs() + 1.0) - 1.0)


def signed_sqrt_inv(u):
    """h^-1(u) = sign(u) ((|u| + 1)^2 - 1)."""
    return torch.sign(u) * ((u.abs() + 1.0).square() - 1.0)


def hl_support(bins: int, lo: float, hi: float) -> torch.Tensor:
    """Uniform bin centers u_1..u_B on [lo, hi] (fp32, as the kernels compute lo + b * du)."""
    du = (hi - lo) / (bins - 1)
    return lo + torch.arange(bins, dtype=torch.float32) * du


def hl_gauss_probs(u_y, support, sigma):
    """HL-Gauss target: N(u_y, sigma^2) integrated over the bins [e_b, e_(b+1)], e_b = u_1 + (b - 1/2) du,
    renormalized to [e_0, e_B]. u_y [...] -> [..., B]; u_y is clipped to [u_1, u_B] first. The edges are
    shared between neighbouring bins (one expression), so the mass telescopes to exactly 1."""
    bins = support.shape[0]
    lo, du = support[0], (support[-1] - support[0]) / (bins - 1)
    edges = lo + (torch.arange(bins + 1, device=support.device, dtype=support.dtype) - 0.5) * du
    u = u_y.to(support.dtype).clamp(support[0], support[-1]).unsqueeze(-1)
    cdf = torch.erf((edges - u) * (1.0 / (sigma * math.sqrt(2.0))))
    return (cdf[..., 1:] - cdf[..., :-1]) / (cdf[..., -1:] - cdf[..., :1])


def zero_mean_maxent_tilt(support: torch.Tensor) -> float:
    """The c solving sum_b u_b softmax(-c u)_b = 0: the maximum-entropy law on the support with mean 0.
    The tilted mean is strictly decreasing in c (its derivative is -Var), so Newton from 0 converges."""
    u = support.double()
    c = 0.0
    for _ in range(100):
        p = torch.softmax(-c * u, 0)
        mean = (p * u).sum()
        var = (p * u.square()).sum() - mean.square()
        step = float(mean / var)
        c += step
        if abs(step) < 1e-15:
            break
    return c


def critic_readout(critic, h2):
    """Per-head physical value WITHOUT the prior from the last hidden layer h2 [K, M, hdim] -> [K, M], fp32.
    scalar: h2 q3_w + q3_b (v6's fp32 readout). hlgauss: h^-1(sum_b softmax(h2 q3_w + q3_b)_b u_b)."""
    out = torch.bmm(h2.float(), critic.q3_w.float()) + critic.q3_b.float()
    if critic.dist == "scalar":
        return out.squeeze(-1)
    return signed_sqrt_inv(torch.softmax(out, -1) @ critic.hl_support)


# =============================================================================
# K-HEAD PACKED ENSEMBLE CRITIC (PackedTwinCritic layout [K, in, out])
# =============================================================================
class PackedEnsembleCritic(nn.Module):
    """K TD7 heads packed [K, in, out], so the twin kernels address head k by grid row.

    Heads 0 and 1 copy the twin; heads >= 2 and the frozen prior come from qsd_opt_v2's RNG
    stream (seed + 100043) in its order, so the init equals qsd_opt_v2's EnsembleCritic.
    hlgauss (v8): q3 becomes [K, hdim, B] logits from its own stream (seed + 100057) with the zero-mean
    MaxEnt bias -c u_b, so every head starts at E[U] = 0 (Q ~ 0) instead of the uniform law's Q = h^-1(20)."""

    def __init__(self, twin: PackedTwinCritic, state_dim, action_dim, zs_dim, hdim, heads, prior_coef, prior_width, seed,
                 dist="scalar", bins=101, lo=-25.0, hi=65.0, sigma_ratio=0.75):
        super().__init__()
        if heads < 2:
            raise ValueError("ensemble_heads must be >= 2 (heads 0 and 1 are the twin)")
        self.heads, self.prior_coef = int(heads), float(prior_coef)
        with torch.random.fork_rng(devices=[]), torch.no_grad():
            torch.random.default_generator.manual_seed(seed + 100043)
            extra = [
                (nn.Linear(state_dim + action_dim, hdim), nn.Linear(2 * zs_dim + hdim, hdim), nn.Linear(hdim, hdim), nn.Linear(hdim, 1))
                for _ in range(heads - 2)
            ]

            def stack(twin_param, index, fn):
                rows = [twin_param.detach()[:heads]] + [fn(layer[index]).unsqueeze(0).to(twin_param) for layer in extra]
                return nn.Parameter(torch.cat(rows).contiguous())

            for i, name in enumerate(("q0", "q1", "q2", "q3")):
                setattr(self, f"{name}_w", stack(getattr(twin, f"{name}_w"), i, lambda layer: layer.weight.T))
                setattr(self, f"{name}_b", stack(getattr(twin, f"{name}_b"), i, lambda layer: layer.bias.unsqueeze(0)))
            device = self.q0_w.device
            width = prior_width
            self.register_buffer("prior_s", (torch.randn(width, state_dim) / math.sqrt(state_dim)).to(device))
            self.register_buffer("prior_a", (torch.randn(width, action_dim) / math.sqrt(action_dim)).to(device))
            self.register_buffer("prior_ms", (torch.randn(width, state_dim) / math.sqrt(state_dim)).to(device))
            self.register_buffer("prior_ma", (torch.randn(width, action_dim) / math.sqrt(action_dim)).to(device))
            readout = torch.randn(heads, width)
            readout -= readout.mean(0)  # sum_k p_k = 0 for every (s, a)
            self.register_buffer("prior_readout", readout.to(device))
            probe = self.prior(torch.randn(4096, state_dim).to(device), (2 * torch.rand(4096, action_dim) - 1).to(device))
            self.prior_readout /= probe.square().mean().sqrt().clamp_min(1e-12)
        self.register_buffer("td_ms", torch.zeros((), device=device))
        self.dist = dist
        if dist == "hlgauss":
            support = hl_support(bins, lo, hi)
            self.hl_delta = float((hi - lo) / (bins - 1))
            self.hl_sigma = float(sigma_ratio * self.hl_delta)
            self.hl_lo, self.hl_hi, self.hl_bins = float(lo), float(hi), int(bins)
            self.hl_tilt = zero_mean_maxent_tilt(support)
            with torch.random.fork_rng(devices=[]), torch.no_grad():
                torch.random.default_generator.manual_seed(seed + 100057)
                w = torch.stack([nn.Linear(hdim, bins).weight.T for _ in range(heads)])
            bias = (-self.hl_tilt * support).expand(heads, 1, bins)
            self.q3_w = nn.Parameter(w.to(device).contiguous())
            self.q3_b = nn.Parameter(bias.to(device).contiguous())
            self.register_buffer("hl_support", support.to(device))
        elif dist != "scalar":
            raise ValueError(f"unknown critic dist {dist!r}")

    def prior(self, state, action):
        """Unit-RMS frozen zero-sum p_k(s, a) on shared (broadcastable) inputs: (..., K)."""
        mixed = (state @ self.prior_s.T + action @ self.prior_a.T) * 2**-0.5 + (state @ self.prior_ms.T) * (action @ self.prior_ma.T)
        p = torch.tanh(mixed) @ self.prior_readout.T
        return p - p.mean(-1, keepdim=True)  # exact zero sum despite readout rounding

    def prior_scale(self):
        return self.prior_coef * self.td_ms.sqrt()

    def forward(self, state, action, zsa, zs):
        """Plain fp32 reference: (N, K) including the prior."""
        k = self.heads
        sa = torch.cat((state, action), -1).expand(k, -1, -1)
        emb = torch.cat((zsa, zs), -1).expand(k, -1, -1)
        h0 = avg_l1_norm(torch.baddbmm(self.q0_b, sa, self.q0_w))
        h1 = F.elu(torch.baddbmm(self.q1_b, torch.cat((h0, emb), -1), self.q1_w))
        h2 = F.elu(torch.baddbmm(self.q2_b, h1, self.q2_w))
        q = torch.baddbmm(self.q3_b, h2, self.q3_w).squeeze(-1).T if self.dist == "scalar" else critic_readout(self, h2).T
        if self.prior_coef:
            q = q + self.prior_scale() * self.prior(state, action)
        return q


class IndexHead(nn.Module):
    """logits_j = sum_k out(even(x, z))_{jk} z_k: exactly zero at z = 0 and odd in z (qsd_opt_v3)."""

    def __init__(self, in_dim, d_z, width, out_dim):
        super().__init__()
        self.out_dim, self.d_z = out_dim, d_z
        self.x = nn.Linear(in_dim, width)
        self.z = nn.Linear(d_z, width, bias=False)
        self.out = nn.Linear(width, out_dim * d_z, bias=False)
        nn.init.zeros_(self.out.weight)

    def forward(self, x, z):
        h, u = self.x(x), self.z(z)
        even = 0.5 * (F.relu(h + u) + F.relu(h - u))
        return (self.out(even).unflatten(-1, (self.out_dim, self.d_z)) * z.unsqueeze(-2)).sum(-1)


class IndexedZsActor(ZsActor):
    """ZsActor plus an odd index head on [stem(s), zs], indexed by the continuous K-dim z."""

    def __init__(self, state_dim, action_dim, args):
        super().__init__(state_dim, action_dim, args)
        self.index = IndexHead(args.actor_width + args.zs_dim, args.ensemble_heads, args.index_width, 2 * action_dim)

    def forward(self, observations, zs, z=None):
        joint = torch.cat((self.stem(observations), zs), -1)
        logits = self.head(self.trunk(joint))
        return logits if z is None else logits + self.index(joint, z)


INDEXED_ACTOR_PARAMETERS = (
    "stem.0.weight", "stem.0.bias", "trunk.0.weight", "trunk.0.bias", "head.weight", "head.bias",
    "index.x.weight", "index.x.bias", "index.z.weight", "index.out.weight",
)


class FastEnsAgent(FastAgent):
    """FastAgent with the packed twin widened to a K-head ensemble (critic and target) and qsd_opt_v3's
    indexed actor (index head from its own RNG stream, seed + 100019; base weights transferred)."""

    def __init__(self, envs, args):
        super().__init__(envs, args)
        self.critic = PackedEnsembleCritic(
            self.critic, self.state_dim, self.action_dim, args.zs_dim, args.hidden_dim,
            args.ensemble_heads, args.prior_coef, args.prior_width, args.seed,
            dist=args.critic_dist, bins=args.hl_bins, lo=args.hl_min, hi=args.hl_max, sigma_ratio=args.hl_sigma_ratio,
        )
        self.critic_target = copy.deepcopy(self.critic).requires_grad_(False)
        if args.actor_arch != "tanh":
            raise ValueError("the indexed fast actor supports actor_arch='tanh'")
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(args.seed + 100019)
            actor = IndexedZsActor(self.state_dim, self.action_dim, args)
        missing, unexpected = actor.load_state_dict(self.actor.state_dict(), strict=False)
        if unexpected or any(not name.startswith("index.") for name in missing):
            raise RuntimeError(f"indexed actor weight transfer mismatch: {missing} {unexpected}")
        self.actor = actor
        if tuple(name for name, _ in self.actor.named_parameters()) != INDEXED_ACTOR_PARAMETERS:
            raise RuntimeError("unexpected indexed actor parameter order")

    def policy(self, observations, zs=None, z=None):
        zs = self.actor_encoder.zs(observations) if zs is None else zs
        return beta_shapes(self.actor(observations, zs, z), self.actor.beta_head)


def policy_std_mean(alpha, beta):
    """Mean physical (on [-1, 1]) std of a Beta law over rows and action dims."""
    total = alpha + beta
    return (2.0 * (alpha * beta / (total.square() * (total + 1.0))).sqrt()).mean()


def physical_mean_action(alpha, beta):
    """Mean action of a Beta law on the [-1, 1] box."""
    return 2.0 * alpha / (alpha + beta) - 1.0


def sample_centered_gaussian_z(shape_prefix, heads, *, device, dtype=torch.float32, generator=None):
    """Uniform on the sphere ||z|| = sqrt(K-1) in {sum z = 0}; Cov z = I_K - 11'/K exactly."""
    u = torch.randn((*shape_prefix, heads), device=device, dtype=dtype, generator=generator)
    u = u - u.mean(-1, keepdim=True)
    return u * (math.sqrt(heads - 1) / torch.linalg.vector_norm(u, dim=-1, keepdim=True).clamp_min(1e-30))


def continuous_span_weights(z, c_cal):
    """w = 1/K + c_cal / sqrt(K-1) * (z - mean z): sums to 1 for any z, Qbar at z = 0."""
    heads = z.shape[-1]
    return 1.0 / heads + (c_cal / math.sqrt(heads - 1)) * (z - z.mean(-1, keepdim=True))


def indexed_logits(weights, observations, zs, z, start):
    """Functional IndexedZsActor logits; rows [start, N) carry z (the index head is exactly 0 at z = 0)."""
    w1, b1, w2, b2, w3, b3, wx, bx, wz, wout = weights
    joint = torch.cat((torch.tanh(F.linear(observations, w1, b1)), zs), -1)
    logits = F.linear(torch.tanh(F.linear(joint, w2, b2)), w3, b3)
    if start >= logits.shape[0]:  # no indexed rows
        return logits
    joint_i, z_i = joint[start:], z[start:]
    h, u = F.linear(joint_i, wx, bx), F.linear(z_i, wz)
    even = 0.5 * (F.relu(h + u) + F.relu(h - u))
    index = (F.linear(even, wout).view(len(z_i), logits.shape[-1], -1) * z_i.unsqueeze(-2)).sum(-1)
    return torch.cat((logits[:start], logits[start:] + index))


def _chunked_outer(a, b, chunks):
    """a' b summed over rows as `chunks` fp32 partial products (summed in fp32, as the base kernels)."""
    n = a.shape[0]
    return torch.bmm(a.view(chunks, n // chunks, -1).transpose(1, 2), b.view(chunks, n // chunks, -1)).sum(0).double()


def _index_tangent(index_basis, v_x_w, v_x_b, v_z_w, v_out_w, d_hidden):
    """Forward tangent of the index logits on the indexed rows; d_hidden = stem-output tangent there."""
    joint, z, even, mask_sum, mask_diff, wx_hidden, w_out = index_basis
    dhx = F.linear(joint, v_x_w, v_x_b) + F.linear(d_hidden, wx_hidden)
    deven = mask_sum * dhx + mask_diff * F.linear(z, v_z_w)
    rows = F.linear(even, v_out_w) + F.linear(deven, w_out)
    return (rows.view(z.shape[0], -1, z.shape[1]) * z.unsqueeze(1)).sum(-1)


def _index_pullback(index_basis, g_logits, chunks):
    """Index-head parameter cotangents (x.w, x.b, z.w, out.w) and the extra stem-output cotangent."""
    joint, z, even, mask_sum, mask_diff, wx_hidden, w_out = index_basis
    expanded = (g_logits.unsqueeze(-1) * z.unsqueeze(1)).flatten(1)
    g_even = expanded @ w_out
    g_hx, g_u = mask_sum * g_even, mask_diff * g_even
    grads = (
        _chunked_outer(g_hx, joint, chunks), g_hx.sum(0).double(),
        _chunked_outer(g_u, z, chunks), _chunked_outer(expanded, even, chunks),
    )
    return grads, g_hx @ wx_hidden


def _no_index_pullback(templates, chunks_unused=None):
    """--no-indexed: zero index-head cotangents (no indexed rows) and no extra stem cotangent."""
    return tuple(torch.zeros_like(t, dtype=torch.float64) for t in templates[6:]), 0.0


def _indexed_fv_fp32_exact(w3, stem_w, obs_c, joint_c, hidden_c, stem_jac_c, trunk_jac, xx, yy, xy, index_basis, vec64, templates,
                           indexed=True):
    """fast_v3's exact FP32 J'FJv with qsd_opt_v3's index head (IndexedFisherBasis) on 2S rows: rows [0, S)
    are the mean head, rows [S, 2S) the same S states with z. The stem/trunk buffers hold the S states once:
    the base tangent is shared and the two halves' trunk cotangents are summed before the shared pullback."""
    C, M = obs_c.shape[0], obs_c.shape[1]
    S, w = C * M, stem_jac_c.shape[-1]
    v1, b1, v2, b2, v3, b3, vxw, vxb, vzw, voutw = split_actor(vec64.float(), templates)
    d1 = F.linear(obs_c.view(S, -1), v1, b1) * stem_jac_c.view(S, w)
    d2 = (F.linear(joint_c.view(S, -1), v2, b2) + F.linear(d1, stem_w)) * trunk_jac
    dl = F.linear(hidden_c.view(S, w), v3, b3) + F.linear(d2, w3)
    if indexed:
        dl = torch.cat((dl, dl + _index_tangent(index_basis, vxw, vxb, vzw, voutw, d1)))
    dx, dy = dl.chunk(2, -1)
    inv_n = 1.0 / float(dl.shape[0])
    g3 = torch.cat(((xx * dx + xy * dy) * inv_n, (xy * dx + yy * dy) * inv_n), -1)
    if indexed:
        g_index, extra = _index_pullback(index_basis, g3[S:], C)
        g3 = g3[:S] + g3[S:]
    else:
        g_index, extra = _no_index_pullback(templates)
    gw3 = torch.bmm(g3.view(C, M, -1).transpose(1, 2), hidden_c).sum(0).double()
    gb3 = g3.sum(0).double()
    g2 = (g3 @ w3) * trunk_jac
    g1 = (g2 @ stem_w + extra) * stem_jac_c.view(S, w)
    gw2 = torch.bmm(g2.view(C, M, w).transpose(1, 2), joint_c).sum(0).double()
    gb2 = g2.sum(0).double()
    gw1 = torch.bmm(g1.view(C, M, w).transpose(1, 2), obs_c).sum(0).double()
    gb1 = g1.sum(0).double()
    return flat_actor((gw1, gb1, gw2, gb2, gw3, gb3, *g_index))


def _indexed_fv_fp16_scaled(w3_f32, stem_w_f16, obs_c, joint_c, hidden_f32_c, stem_jac_c, trunk_jac_f32,
                            xx_f32, yy_f32, xy_f32, index_basis, vec64, templates, indexed=True):
    """fast_v5's scale-normalized FP16-trunk J'FJv plus the FP32 index head, on 2S rows sharing S states as in
    _indexed_fv_fp32_exact. The index head's stem-output cotangent joins the FP16 pullback under one shared
    fp32 pullback before the stem's FP16 bmm (own max-abs scale), so a large index cotangent never pushes
    the trunk cotangents into FP16 subnormals."""
    C, M = obs_c.shape[0], obs_c.shape[1]
    S, w = C * M, stem_jac_c.shape[-1]
    scale = vec64.abs().amax().clamp_min(1e-30)
    u = vec64 * (1.0 / scale)
    v1, b1, v2, b2, v3, b3, vxw, vxb, vzw, voutw = split_actor(u, templates)
    d1 = F.linear(obs_c.view(S, -1), v1.half(), b1.half()) * stem_jac_c.view(S, w)
    d2 = (F.linear(joint_c.view(S, -1), v2.half(), b2.half()) + F.linear(d1, stem_w_f16)).float() * trunk_jac_f32
    dl = F.linear(hidden_f32_c.view(S, w), v3.float(), b3.float()) + F.linear(d2, w3_f32)
    if indexed:
        index_dl = _index_tangent(index_basis, vxw.float(), vxb.float(), vzw.float(), voutw.float(), d1.float())
        dl = torch.cat((dl, dl + index_dl))
    dx, dy = dl.chunk(2, -1)
    inv_n = 1.0 / float(dl.shape[0])
    g3 = torch.cat(((xx_f32 * dx + xy_f32 * dy) * inv_n, (xy_f32 * dx + yy_f32 * dy) * inv_n), -1)
    if indexed:
        g_index, extra = _index_pullback(index_basis, g3[S:], C)
        g3 = g3[:S] + g3[S:]
    else:
        g_index, extra = _no_index_pullback(templates)
    gw3 = torch.bmm(g3.view(C, M, -1).transpose(1, 2), hidden_f32_c).sum(0).double()
    gb3 = g3.sum(0).double()
    g2_f32 = (g3 @ w3_f32) * trunk_jac_f32
    g2_scale = g2_f32.abs().amax().clamp_min(1e-30)
    g2_h = (g2_f32 * (1.0 / g2_scale)).half()
    # The index head's stem cotangent joins in fp32; g1 then gets its own max-abs scale for the FP16 bmm.
    g1_f32 = ((g2_h @ stem_w_f16).float() * g2_scale + extra) * stem_jac_c.view(S, w).float()
    g1_scale = g1_f32.abs().amax().clamp_min(1e-30)
    g1_h = (g1_f32 * (1.0 / g1_scale)).half()
    gw2 = torch.bmm(g2_h.view(C, M, w).transpose(1, 2), joint_c).sum(0).double() * g2_scale.double()
    gb2 = g2_f32.sum(0).double()
    gw1 = torch.bmm(g1_h.view(C, M, w).transpose(1, 2), obs_c).sum(0).double() * g1_scale.double()
    gb1 = g1_f32.sum(0).double()
    return flat_actor((gw1, gb1, gw2, gb2, gw3, gb3, *g_index)) * scale


def precompute_ensemble_state_terms(encoder, critic, states: torch.Tensor, *, dtype: torch.dtype):
    """State-only projections for all K heads: zs, zsa1 base [N, h], q0_s / q1_zs [K, N, h]."""
    heads, state_dim = critic.q0_w.shape[0], states.shape[-1]
    zs_dim = encoder.zs3.out_features
    with torch.no_grad():
        s_dt = states.to(dtype)
        with torch.autocast("cuda", dtype=dtype, enabled=(dtype != torch.float32)):
            zs = encoder.zs(states).to(dtype)
        zsa1_base = F.linear(zs, encoder.zsa1.weight[:, :zs_dim].to(dtype), encoder.zsa1.bias.to(dtype))
        q0_s = torch.bmm(s_dt.unsqueeze(0).expand(heads, -1, -1), critic.q0_w[:, :state_dim, :].to(dtype)) + critic.q0_b.to(dtype)
        q1_zs = torch.bmm(zs.unsqueeze(0).expand(heads, -1, -1), critic.q1_w[:, 2 * zs_dim :, :].to(dtype)) + critic.q1_b.to(dtype)
    return zs, zsa1_base, q0_s, q1_zs


def eval_heads_from_terms(
    encoder,
    critic,
    actions_k: torch.Tensor,
    zsa1_base: torch.Tensor,
    q0_s: torch.Tensor,
    q1_zs: torch.Tensor,
    *,
    state_dim: int,
    zs_dim: int,
    dtype: torch.dtype,
) -> torch.Tensor:
    """All K heads [D, N, K] at D action draws (no prior), as one bmm chain over the head axis."""
    D, N, d = actions_k.shape
    H = q0_s.shape[0]
    a_dt = actions_k.to(dtype)
    zsa1_w_a = encoder.zsa1.weight[:, zs_dim:].to(dtype)
    hz1 = F.elu(zsa1_base.unsqueeze(0) + F.linear(a_dt, zsa1_w_a)).reshape(D * N, -1)
    hz2 = F.elu(F.linear(hz1, encoder.zsa2.weight.to(dtype), encoder.zsa2.bias.to(dtype)))
    zsa = F.linear(hz2, encoder.zsa3.weight.to(dtype), encoder.zsa3.bias.to(dtype))  # [D*N, zs_dim]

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
    # fp32 readout: an fp16 Q has ULP 1 at |Q| >= 1024, which erases paired per-head gains.
    return critic_readout(critic, h2).view(H, D, N).permute(1, 2, 0)


def draws_per_chunk(total: int, heads: int, budget: int) -> int:
    """Largest divisor of `total` draws with draws x heads <= budget (at least 1)."""
    return max([c for c in range(1, total + 1) if total % c == 0 and c * heads <= budget] or [1])


@torch.no_grad()
def fast_diagnostic_values_ens(
    agent: FastEnsAgent,
    qbar_fn,
    chunk: int,
    b_obs: torch.Tensor,
    b_critic_obs: torch.Tensor,
    b_next_obs: torch.Tensor,
    b_critic_next_obs: torch.Tensor,
    terminations: torch.Tensor,
    truncations: torch.Tensor,
    *,
    baseline_samples: int,
    dtype: torch.dtype,
):
    N = b_obs.shape[0]
    zs_dim = agent.encoder.zs1.weight.shape[0]

    def eval_v(actor_obs, critic_obs):
        alpha, beta = agent.policy(actor_obs)
        _, zsa1_b, q0_s, q1_zs = precompute_ensemble_state_terms(agent.fixed_encoder, agent.critic, critic_obs, dtype=dtype)
        dist = Beta(alpha, beta, validate_args=False)
        acc = torch.zeros(N, device=b_obs.device, dtype=torch.float32)
        n_chunks = baseline_samples // chunk
        for _ in range(n_chunks):
            nat = dist.sample((chunk,)).clamp(1e-6, 1.0 - 1e-6)
            acc.add_(qbar_fn(2.0 * nat - 1.0, zsa1_b, q0_s, q1_zs).mean(0))
        return acc * (1.0 / float(n_chunks))

    values = eval_v(b_obs, b_critic_obs)
    next_values = torch.zeros_like(values)
    trunc_mask = truncations.flatten() > 0.5
    if trunc_mask.any():
        idx = trunc_mask.nonzero(as_tuple=False).squeeze(-1)
        a_n, b_n = agent.policy(b_next_obs[idx])
        _, zsa1_b, q0_s, q1_zs = precompute_ensemble_state_terms(agent.fixed_encoder, agent.critic, b_critic_next_obs[idx], dtype=dtype)
        nat_n = Beta(a_n, b_n, validate_args=False).sample((baseline_samples,)).clamp(1e-6, 1.0 - 1e-6)
        q_n = eval_heads_from_terms(
            agent.fixed_encoder, agent.critic, 2.0 * nat_n - 1.0, zsa1_b, q0_s, q1_zs,
            state_dim=agent.state_dim, zs_dim=zs_dim, dtype=dtype,
        ).mean(-1).mean(0)
        next_values[idx] = q_n
    return values, next_values


# =============================================================================
# FUSED dW + FP32-MASTER ADAM + BF16 SHADOW KERNELS (ZERO grad_buf!)
# =============================================================================
@triton.jit
def _adam_inline(p_ptr, s_ptr, m_ptr, v_ptr, g, step_f, lr, beta1, beta2, eps, offs, mask):
    p = tl.load(p_ptr + offs, mask=mask, other=0.0)
    m = tl.load(m_ptr + offs, mask=mask, other=0.0)
    v = tl.load(v_ptr + offs, mask=mask, other=0.0)
    m = beta1 * m + (1.0 - beta1) * g
    v = beta2 * v + (1.0 - beta2) * (g * g)
    bc1 = 1.0 - tl.exp(step_f * tl.log(beta1))
    bc2 = 1.0 - tl.exp(step_f * tl.log(beta2))
    p = p - (lr / bc1) * (m / (tl.sqrt(v / bc2) + eps))
    tl.store(p_ptr + offs, p, mask=mask)
    tl.store(s_ptr + offs, p.to(tl.bfloat16), mask=mask)
    tl.store(m_ptr + offs, m, mask=mask)
    tl.store(v_ptr + offs, v, mask=mask)


@triton.jit
def _critic_dw_adam_fused_kernel(
    sa_ptr,
    in1_ptr,
    h1_ptr,
    h2_ptr,
    dp0_ptr,
    dp1_ptr,
    dp2_ptr,
    dpred_ptr,
    master_ptr,
    shadow_ptr,
    m_ptr,
    v_ptr,
    step_base_ptr,
    step_off: tl.constexpr,
    lr,
    beta1,
    beta2,
    eps,
    OFF_Q0W: tl.constexpr,
    OFF_Q0B: tl.constexpr,
    OFF_Q1W: tl.constexpr,
    OFF_Q1B: tl.constexpr,
    OFF_Q2W: tl.constexpr,
    OFF_Q2B: tl.constexpr,
    OFF_Q3W: tl.constexpr,
    OFF_Q3B: tl.constexpr,
    SA_DIM: tl.constexpr,
):
    twin = tl.program_id(0)
    tid = tl.program_id(1)
    r64 = tl.arange(0, 64)
    r32 = tl.arange(0, 32)
    step_f = (tl.load(step_base_ptr) + step_off).to(tl.float32)

    if tid < 48:
        tm, tn = tid // 4, tid % 4
        mo, no = tm * 64 + r64, tn * 64 + r64
        acc = tl.zeros((64, 64), dtype=tl.float32)
        b_acc = tl.zeros((64,), dtype=tl.float32)
        in1_t = in1_ptr + twin * (256 * 768)
        dp1_t = dp1_ptr + twin * (256 * 256)
        for k in tl.static_range(0, 4):
            ko = k * 64 + r64
            a_t = tl.load(in1_t + ko[None, :] * 768 + mo[:, None])
            b = tl.load(dp1_t + ko[:, None] * 256 + no[None, :])
            acc += tl.dot(a_t, b)
            if tm == 0:
                b_acc += tl.sum(b.to(tl.float32), axis=0)
        w_offs = OFF_Q1W + twin * (768 * 256) + mo[:, None] * 256 + no[None, :]
        _adam_inline(master_ptr, shadow_ptr, m_ptr, v_ptr, acc, step_f, lr, beta1, beta2, eps, w_offs, True)
        if tm == 0:
            b_offs = OFF_Q1B + twin * 256 + no
            _adam_inline(master_ptr, shadow_ptr, m_ptr, v_ptr, b_acc, step_f, lr, beta1, beta2, eps, b_offs, True)
    elif tid < 64:
        lt = tid - 48
        tm, tn = lt // 4, lt % 4
        mo, no = tm * 64 + r64, tn * 64 + r64
        acc = tl.zeros((64, 64), dtype=tl.float32)
        b_acc = tl.zeros((64,), dtype=tl.float32)
        h1_t = h1_ptr + twin * (256 * 256)
        dp2_t = dp2_ptr + twin * (256 * 256)
        for k in tl.static_range(0, 4):
            ko = k * 64 + r64
            a_t = tl.load(h1_t + ko[None, :] * 256 + mo[:, None])
            b = tl.load(dp2_t + ko[:, None] * 256 + no[None, :])
            acc += tl.dot(a_t, b)
            if tm == 0:
                b_acc += tl.sum(b.to(tl.float32), axis=0)
        w_offs = OFF_Q2W + twin * (256 * 256) + mo[:, None] * 256 + no[None, :]
        _adam_inline(master_ptr, shadow_ptr, m_ptr, v_ptr, acc, step_f, lr, beta1, beta2, eps, w_offs, True)
        if tm == 0:
            b_offs = OFF_Q2B + twin * 256 + no
            _adam_inline(master_ptr, shadow_ptr, m_ptr, v_ptr, b_acc, step_f, lr, beta1, beta2, eps, b_offs, True)
    elif tid < 68:
        tn0 = tid - 64
        no0 = tn0 * 64 + r64
        acc0 = tl.zeros((32, 64), dtype=tl.float32)
        b_acc0 = tl.zeros((64,), dtype=tl.float32)
        dp0_t = dp0_ptr + twin * (256 * 256)
        m_mask = r32[:, None] < SA_DIM
        for k in tl.static_range(0, 4):
            ko0 = k * 64 + r64
            a_t0 = tl.load(sa_ptr + ko0[None, :] * SA_DIM + r32[:, None], mask=m_mask, other=0.0)
            b0 = tl.load(dp0_t + ko0[:, None] * 256 + no0[None, :])
            acc0 += tl.dot(a_t0, b0)
            b_acc0 += tl.sum(b0.to(tl.float32), axis=0)
        w_offs0 = OFF_Q0W + twin * (SA_DIM * 256) + r32[:, None] * 256 + no0[None, :]
        _adam_inline(master_ptr, shadow_ptr, m_ptr, v_ptr, acc0, step_f, lr, beta1, beta2, eps, w_offs0, m_mask)
        b_offs0 = OFF_Q0B + twin * 256 + no0
        _adam_inline(master_ptr, shadow_ptr, m_ptr, v_ptr, b_acc0, step_f, lr, beta1, beta2, eps, b_offs0, True)
    else:
        tm3 = tid - 68
        mo3 = tm3 * 64 + r64
        r256 = tl.arange(0, 256)
        h2_t = h2_ptr + twin * (256 * 256)
        dp = tl.load(dpred_ptr + twin * 256 + r256).to(tl.float32)
        h2_slice = tl.load(h2_t + r256[:, None] * 256 + mo3[None, :]).to(tl.float32)
        dq3 = tl.sum(h2_slice * dp[:, None], axis=0)
        w_offs3 = OFF_Q3W + twin * 256 + mo3
        _adam_inline(master_ptr, shadow_ptr, m_ptr, v_ptr, dq3, step_f, lr, beta1, beta2, eps, w_offs3, True)
        if tm3 == 0:
            dq3b = tl.sum(dp, axis=0)
            b_off3 = OFF_Q3B + twin
            p = tl.load(master_ptr + b_off3)
            m = tl.load(m_ptr + b_off3)
            v = tl.load(v_ptr + b_off3)
            m = beta1 * m + (1.0 - beta1) * dq3b
            v = beta2 * v + (1.0 - beta2) * (dq3b * dq3b)
            bc1 = 1.0 - tl.exp(step_f * tl.log(beta1))
            bc2 = 1.0 - tl.exp(step_f * tl.log(beta2))
            p = p - (lr / bc1) * (m / (tl.sqrt(v / bc2) + eps))
            tl.store(master_ptr + b_off3, p)
            tl.store(shadow_ptr + b_off3, p.to(tl.bfloat16))
            tl.store(m_ptr + b_off3, m)
            tl.store(v_ptr + b_off3, v)


@triton.jit
def _enc_dw_adam_fused_kernel(
    obs_ptr,
    h1_ptr,
    h2_ptr,
    zain_ptr,
    zh1_ptr,
    zh2_ptr,
    dp1_ptr,
    dp2_ptr,
    dp3_ptr,
    dzp1_ptr,
    dzp2_ptr,
    dpred_ptr,
    master_ptr,
    shadow_ptr,
    m_ptr,
    v_ptr,
    step_base_ptr,
    step_off: tl.constexpr,
    lr,
    beta1,
    beta2,
    eps,
    OFF_ZS1W: tl.constexpr,
    OFF_ZS1B: tl.constexpr,
    OFF_ZS2W: tl.constexpr,
    OFF_ZS2B: tl.constexpr,
    OFF_ZS3W: tl.constexpr,
    OFF_ZS3B: tl.constexpr,
    OFF_ZSA1W: tl.constexpr,
    OFF_ZSA1B: tl.constexpr,
    OFF_ZSA2W: tl.constexpr,
    OFF_ZSA2B: tl.constexpr,
    OFF_ZSA3W: tl.constexpr,
    OFF_ZSA3B: tl.constexpr,
    S_DIM: tl.constexpr,
    ZSA_IN_DIM: tl.constexpr,
):
    tid = tl.program_id(0)
    r64 = tl.arange(0, 64)
    r32 = tl.arange(0, 32)
    step_f = (tl.load(step_base_ptr) + step_off).to(tl.float32)

    if tid < 16:
        tm, tn = tid // 4, tid % 4
        mo, no = tm * 64 + r64, tn * 64 + r64
        acc = tl.zeros((64, 64), dtype=tl.float32)
        b_acc = tl.zeros((64,), dtype=tl.float32)
        for k in tl.static_range(0, 4):
            ko = k * 64 + r64
            g_t = tl.load(dpred_ptr + ko[None, :] * 256 + mo[:, None])
            x = tl.load(zh2_ptr + ko[:, None] * 256 + no[None, :])
            acc += tl.dot(g_t, x)
            if tn == 0:
                b_acc += tl.sum(g_t.to(tl.float32), axis=1)
        _adam_inline(master_ptr, shadow_ptr, m_ptr, v_ptr, acc, step_f, lr, beta1, beta2, eps, OFF_ZSA3W + mo[:, None] * 256 + no[None, :], True)
        if tn == 0:
            _adam_inline(master_ptr, shadow_ptr, m_ptr, v_ptr, b_acc, step_f, lr, beta1, beta2, eps, OFF_ZSA3B + mo, True)
    elif tid < 32:
        lt = tid - 16
        tm, tn = lt // 4, lt % 4
        mo, no = tm * 64 + r64, tn * 64 + r64
        acc = tl.zeros((64, 64), dtype=tl.float32)
        b_acc = tl.zeros((64,), dtype=tl.float32)
        for k in tl.static_range(0, 4):
            ko = k * 64 + r64
            g_t = tl.load(dzp2_ptr + ko[None, :] * 256 + mo[:, None])
            x = tl.load(zh1_ptr + ko[:, None] * 256 + no[None, :])
            acc += tl.dot(g_t, x)
            if tn == 0:
                b_acc += tl.sum(g_t.to(tl.float32), axis=1)
        _adam_inline(master_ptr, shadow_ptr, m_ptr, v_ptr, acc, step_f, lr, beta1, beta2, eps, OFF_ZSA2W + mo[:, None] * 256 + no[None, :], True)
        if tn == 0:
            _adam_inline(master_ptr, shadow_ptr, m_ptr, v_ptr, b_acc, step_f, lr, beta1, beta2, eps, OFF_ZSA2B + mo, True)
    elif tid < 52:
        lt = tid - 32
        tm, tn = lt // 5, lt % 5
        mo, no = tm * 64 + r64, tn * 64 + r64
        n_mask = no[None, :] < ZSA_IN_DIM
        acc = tl.zeros((64, 64), dtype=tl.float32)
        b_acc = tl.zeros((64,), dtype=tl.float32)
        for k in tl.static_range(0, 4):
            ko = k * 64 + r64
            g_t = tl.load(dzp1_ptr + ko[None, :] * 256 + mo[:, None])
            x = tl.load(zain_ptr + ko[:, None] * ZSA_IN_DIM + no[None, :], mask=n_mask, other=0.0)
            acc += tl.dot(g_t, x)
            if tn == 0:
                b_acc += tl.sum(g_t.to(tl.float32), axis=1)
        _adam_inline(master_ptr, shadow_ptr, m_ptr, v_ptr, acc, step_f, lr, beta1, beta2, eps, OFF_ZSA1W + mo[:, None] * ZSA_IN_DIM + no[None, :], n_mask)
        if tn == 0:
            _adam_inline(master_ptr, shadow_ptr, m_ptr, v_ptr, b_acc, step_f, lr, beta1, beta2, eps, OFF_ZSA1B + mo, True)
    elif tid < 68:
        lt = tid - 52
        tm, tn = lt // 4, lt % 4
        mo, no = tm * 64 + r64, tn * 64 + r64
        acc = tl.zeros((64, 64), dtype=tl.float32)
        b_acc = tl.zeros((64,), dtype=tl.float32)
        for k in tl.static_range(0, 4):
            ko = k * 64 + r64
            g_t = tl.load(dp3_ptr + ko[None, :] * 256 + mo[:, None])
            x = tl.load(h2_ptr + ko[:, None] * 256 + no[None, :])
            acc += tl.dot(g_t, x)
            if tn == 0:
                b_acc += tl.sum(g_t.to(tl.float32), axis=1)
        _adam_inline(master_ptr, shadow_ptr, m_ptr, v_ptr, acc, step_f, lr, beta1, beta2, eps, OFF_ZS3W + mo[:, None] * 256 + no[None, :], True)
        if tn == 0:
            _adam_inline(master_ptr, shadow_ptr, m_ptr, v_ptr, b_acc, step_f, lr, beta1, beta2, eps, OFF_ZS3B + mo, True)
    elif tid < 84:
        lt = tid - 68
        tm, tn = lt // 4, lt % 4
        mo, no = tm * 64 + r64, tn * 64 + r64
        acc = tl.zeros((64, 64), dtype=tl.float32)
        b_acc = tl.zeros((64,), dtype=tl.float32)
        for k in tl.static_range(0, 4):
            ko = k * 64 + r64
            g_t = tl.load(dp2_ptr + ko[None, :] * 256 + mo[:, None])
            x = tl.load(h1_ptr + ko[:, None] * 256 + no[None, :])
            acc += tl.dot(g_t, x)
            if tn == 0:
                b_acc += tl.sum(g_t.to(tl.float32), axis=1)
        _adam_inline(master_ptr, shadow_ptr, m_ptr, v_ptr, acc, step_f, lr, beta1, beta2, eps, OFF_ZS2W + mo[:, None] * 256 + no[None, :], True)
        if tn == 0:
            _adam_inline(master_ptr, shadow_ptr, m_ptr, v_ptr, b_acc, step_f, lr, beta1, beta2, eps, OFF_ZS2B + mo, True)
    else:
        tm1 = tid - 84
        mo1 = tm1 * 64 + r64
        n_mask1 = r32[None, :] < S_DIM
        acc1 = tl.zeros((64, 32), dtype=tl.float32)
        b_acc1 = tl.zeros((64,), dtype=tl.float32)
        for k in tl.static_range(0, 4):
            ko1 = k * 64 + r64
            g_t1 = tl.load(dp1_ptr + ko1[None, :] * 256 + mo1[:, None])
            x1 = tl.load(obs_ptr + ko1[:, None] * S_DIM + r32[None, :], mask=n_mask1, other=0.0)
            acc1 += tl.dot(g_t1, x1)
            b_acc1 += tl.sum(g_t1.to(tl.float32), axis=1)
        _adam_inline(master_ptr, shadow_ptr, m_ptr, v_ptr, acc1, step_f, lr, beta1, beta2, eps, OFF_ZS1W + mo1[:, None] * S_DIM + r32[None, :], n_mask1)
        _adam_inline(master_ptr, shadow_ptr, m_ptr, v_ptr, b_acc1, step_f, lr, beta1, beta2, eps, OFF_ZS1B + mo1, True)


@triton.jit
def _ens_update_priorities_kernel(
    idx_ptr,
    td_ptr,
    tgt_ptr,
    raw_i32_ptr,
    eff_i32_ptr,
    rec_ptr,
    bsum_ptr,
    rmin_ptr,
    rmax_ptr,
    td_ms_ptr,
    min_prio,
    lap_alpha,
    td_ms_weight,
    B: tl.constexpr,
    NH: tl.constexpr,
    NHP: tl.constexpr,
):
    """LAP priority OVERWRITE on heads 0/1 (td is [B, NH]) + td_ms EMA over all heads.

    q_sale_hist_v1's scatter_reduce(amax, include_self=False): a sampled row's raw and effective priorities
    are replaced by the max over its intra-batch duplicates (never max'ed with the old value). The lowest
    lane of each duplicate group writes, and adds the signed eff delta to its 256-row block sum."""
    offs = tl.arange(0, B)
    idx = tl.load(idx_ptr + offs)
    td0 = tl.load(td_ptr + offs * NH)
    td1 = tl.load(td_ptr + offs * NH + 1)
    abs_td = tl.maximum(td0, td1)
    p = tl.exp(tl.log(tl.maximum(abs_td, min_prio)) * lap_alpha)  # > 0
    same = idx[:, None] == idx[None, :]
    p = tl.max(tl.where(same, p[None, :], 0.0), axis=1)
    leader = tl.min(tl.where(same, offs[None, :], B), axis=1) == offs
    eff = p * tl.load(rec_ptr + idx)
    old_eff = tl.load(eff_i32_ptr + idx).to(tl.float32, bitcast=True)
    tl.store(raw_i32_ptr + idx, p.to(tl.int32, bitcast=True), mask=leader)
    tl.store(eff_i32_ptr + idx, eff.to(tl.int32, bitcast=True), mask=leader)
    tl.atomic_add(bsum_ptr + (idx >> 8), eff - old_eff, mask=leader)
    tgts = tl.load(tgt_ptr + offs)
    tl.store(rmin_ptr, tl.minimum(tl.load(rmin_ptr), tl.min(tgts, axis=0)))
    tl.store(rmax_ptr, tl.maximum(tl.load(rmax_ptr), tl.max(tgts, axis=0)))
    rh = tl.arange(0, NHP)
    tile = tl.load(td_ptr + offs[:, None] * NH + rh[None, :], mask=rh[None, :] < NH, other=0.0)
    msq = tl.sum(tl.sum(tile * tile, axis=1), axis=0) * (1.0 / (B * NH))
    old = tl.load(td_ms_ptr)
    tl.store(td_ms_ptr, old + td_ms_weight * (msq - old))  # td_ms.lerp_(mean td^2, 1 - decay)


@triton.jit
def _ens_critic_fwd_fused_kernel(
    sa_emb_ptr,
    idx_ptr,
    tgt_ptr,
    prior_ptr,
    td_ms_ptr,
    q0w_ptr,
    q0b_ptr,
    q1w_ptr,
    q1b_ptr,
    q2w_ptr,
    q2b_ptr,
    q3w_ptr,
    q3b_ptr,
    sa_out_ptr,
    p0_out_ptr,
    d0inv_out_ptr,
    h0_out_ptr,
    in1_out_ptr,
    p1_out_ptr,
    h1_out_ptr,
    p2_out_ptr,
    h2_out_ptr,
    dpred_out_ptr,
    td_out_ptr,
    pred_out_ptr,
    tgt_out_ptr,
    inv_b,
    min_prio,
    prior_coef,
    SA_DIM: tl.constexpr,
    SA_EMB_DIM: tl.constexpr,
    BLOCK_B: tl.constexpr,
    NH: tl.constexpr,
    HAS_PRIOR: tl.constexpr,
):
    """fast_v4's twin forward with the head axis in grid dim 0 (NH heads) and the frozen prior:
    pred_k += prior_coef sqrt(td_ms) p_k(s, a), p_k read from the per-row prior cache [cap, NH]."""
    twin = tl.program_id(0)
    blk = tl.program_id(1)
    rb = blk * BLOCK_B + tl.arange(0, BLOCK_B)
    idx = tl.load(idx_ptr + rb)
    r256 = tl.arange(0, 256)
    r32 = tl.arange(0, 32)
    r64 = tl.arange(0, 64)

    sa_mask = r32[None, :] < SA_DIM
    sa = tl.load(sa_emb_ptr + idx[:, None] * SA_EMB_DIM + r32[None, :], mask=sa_mask, other=0.0)
    if twin == 0:
        tl.store(sa_out_ptr + rb[:, None] * SA_DIM + r32[None, :], sa, mask=sa_mask)

    q0w = tl.load(q0w_ptr + twin * (SA_DIM * 256) + r32[:, None] * 256 + r256[None, :], mask=r32[:, None] < SA_DIM, other=0.0)
    q0b = tl.load(q0b_ptr + twin * 256 + r256).to(tl.float32)
    p0 = tl.dot(sa, q0w) + q0b[None, :]
    d0 = tl.maximum(tl.sum(tl.abs(p0), axis=1) * (1.0 / 256.0), 1e-8)
    d0inv = 1.0 / d0
    h0 = (p0 * d0inv[:, None]).to(tl.bfloat16)

    base256 = twin * (256 * 256) + rb[:, None] * 256 + r256[None, :]
    tl.store(p0_out_ptr + base256, p0)
    tl.store(d0inv_out_ptr + twin * 256 + rb, d0inv)
    tl.store(h0_out_ptr + base256, h0)
    base768 = twin * (256 * 768) + rb[:, None] * 768
    tl.store(in1_out_ptr + base768 + r256[None, :], h0)
    tl.debug_barrier()

    q1b = tl.load(q1b_ptr + twin * 256 + r256).to(tl.float32)
    p1_acc = q1b[None, :] + tl.zeros((BLOCK_B, 256), dtype=tl.float32)
    q1_twin = q1w_ptr + twin * (768 * 256)
    for k in tl.static_range(0, 4):
        ko = k * 64
        hk = tl.load(h0_out_ptr + twin * (256 * 256) + rb[:, None] * 256 + (ko + r64[None, :]))
        wk = tl.load(q1_twin + (ko + r64[:, None]) * 256 + r256[None, :])
        p1_acc += tl.dot(hk, wk)
    for k in tl.static_range(0, 8):
        ko = k * 64
        ek = tl.load(sa_emb_ptr + idx[:, None] * SA_EMB_DIM + (SA_DIM + ko + r64[None, :]))
        tl.store(in1_out_ptr + base768 + (256 + ko + r64[None, :]), ek)
        wk = tl.load(q1_twin + (256 + ko + r64[:, None]) * 256 + r256[None, :])
        p1_acc += tl.dot(ek, wk)

    h1 = tl.where(p1_acc > 0.0, p1_acc, tl.exp(p1_acc) - 1.0).to(tl.bfloat16)
    tl.store(p1_out_ptr + base256, p1_acc.to(tl.bfloat16))
    tl.store(h1_out_ptr + base256, h1)
    tl.debug_barrier()

    q2b = tl.load(q2b_ptr + twin * 256 + r256).to(tl.float32)
    p2_acc = q2b[None, :] + tl.zeros((BLOCK_B, 256), dtype=tl.float32)
    q2_twin = q2w_ptr + twin * (256 * 256)
    for k in tl.static_range(0, 4):
        ko = k * 64
        hk = tl.load(h1_out_ptr + twin * (256 * 256) + rb[:, None] * 256 + (ko + r64[None, :]))
        wk = tl.load(q2_twin + (ko + r64[:, None]) * 256 + r256[None, :])
        p2_acc += tl.dot(hk, wk)

    h2 = tl.where(p2_acc > 0.0, p2_acc, tl.exp(p2_acc) - 1.0).to(tl.bfloat16)
    tl.store(p2_out_ptr + base256, p2_acc.to(tl.bfloat16))
    tl.store(h2_out_ptr + base256, h2)

    q3w = tl.load(q3w_ptr + twin * 256 + r256).to(tl.float32)
    q3b = tl.load(q3b_ptr + twin).to(tl.float32)
    pred = tl.sum(h2.to(tl.float32) * q3w[None, :], axis=1) + q3b
    if HAS_PRIOR:
        pred += (prior_coef * tl.sqrt(tl.load(td_ms_ptr))) * tl.load(prior_ptr + idx * NH + twin)
    tgt = tl.load(tgt_ptr + idx)
    if twin == 0:
        tl.store(tgt_out_ptr + rb, tgt)
    diff = pred - tgt
    abs_td = tl.abs(diff)
    dpred = (tl.minimum(tl.maximum(diff, -min_prio), min_prio) * inv_b).to(tl.bfloat16)
    tl.store(dpred_out_ptr + twin * 256 + rb, dpred)
    tl.store(td_out_ptr + rb * NH + twin, abs_td)
    tl.store(pred_out_ptr + rb * NH + twin, pred)


@triton.jit
def _signed_sqrt_tl(x):
    return tl.where(x >= 0.0, 1.0, -1.0) * (tl.sqrt(tl.abs(x) + 1.0) - 1.0)


@triton.jit
def _ens_critic_fwd_hl_kernel(
    sa_emb_ptr,
    idx_ptr,
    tgt_ptr,
    prior_ptr,
    td_ms_ptr,
    q0w_ptr,
    q0b_ptr,
    q1w_ptr,
    q1b_ptr,
    q2w_ptr,
    q2b_ptr,
    q3w_ptr,
    q3b_ptr,
    sa_out_ptr,
    p0_out_ptr,
    d0inv_out_ptr,
    h0_out_ptr,
    in1_out_ptr,
    p1_out_ptr,
    h1_out_ptr,
    p2_out_ptr,
    h2_out_ptr,
    dlog_out_ptr,
    td_out_ptr,
    pred_out_ptr,
    tgt_out_ptr,
    stat_out_ptr,
    inv_b,
    prior_coef,
    U_LO: tl.constexpr,
    U_HI: tl.constexpr,
    DU: tl.constexpr,
    SIGMA: tl.constexpr,
    NB: tl.constexpr,
    BP: tl.constexpr,
    SA_DIM: tl.constexpr,
    SA_EMB_DIM: tl.constexpr,
    BLOCK_B: tl.constexpr,
    NH: tl.constexpr,
    HAS_PRIOR: tl.constexpr,
):
    """_ens_critic_fwd_fused_kernel's trunk with the HL-Gauss head: fp32-accumulated 256 -> NB logits (bins
    padded to BP in registers), Q_k = h^-1(E_p[u]) + delta_k, and the CE gradient (p - q) / B against
    HL-Gauss(h(y - delta_k)) in dlog [NH, 256, BP] (padding = 0). Per (row, head) stats: E_p[u], Var_p[u], CE,
    target-near-boundary flag (stat [4, 256, NH])."""
    twin = tl.program_id(0)
    blk = tl.program_id(1)
    rb = blk * BLOCK_B + tl.arange(0, BLOCK_B)
    idx = tl.load(idx_ptr + rb)
    r256 = tl.arange(0, 256)
    r32 = tl.arange(0, 32)
    r64 = tl.arange(0, 64)

    sa_mask = r32[None, :] < SA_DIM
    sa = tl.load(sa_emb_ptr + idx[:, None] * SA_EMB_DIM + r32[None, :], mask=sa_mask, other=0.0)
    if twin == 0:
        tl.store(sa_out_ptr + rb[:, None] * SA_DIM + r32[None, :], sa, mask=sa_mask)

    q0w = tl.load(q0w_ptr + twin * (SA_DIM * 256) + r32[:, None] * 256 + r256[None, :], mask=r32[:, None] < SA_DIM, other=0.0)
    q0b = tl.load(q0b_ptr + twin * 256 + r256).to(tl.float32)
    p0 = tl.dot(sa, q0w) + q0b[None, :]
    d0 = tl.maximum(tl.sum(tl.abs(p0), axis=1) * (1.0 / 256.0), 1e-8)
    d0inv = 1.0 / d0
    h0 = (p0 * d0inv[:, None]).to(tl.bfloat16)

    base256 = twin * (256 * 256) + rb[:, None] * 256 + r256[None, :]
    tl.store(p0_out_ptr + base256, p0)
    tl.store(d0inv_out_ptr + twin * 256 + rb, d0inv)
    tl.store(h0_out_ptr + base256, h0)
    base768 = twin * (256 * 768) + rb[:, None] * 768
    tl.store(in1_out_ptr + base768 + r256[None, :], h0)
    tl.debug_barrier()

    q1b = tl.load(q1b_ptr + twin * 256 + r256).to(tl.float32)
    p1_acc = q1b[None, :] + tl.zeros((BLOCK_B, 256), dtype=tl.float32)
    q1_twin = q1w_ptr + twin * (768 * 256)
    for k in tl.static_range(0, 4):
        ko = k * 64
        hk = tl.load(h0_out_ptr + twin * (256 * 256) + rb[:, None] * 256 + (ko + r64[None, :]))
        wk = tl.load(q1_twin + (ko + r64[:, None]) * 256 + r256[None, :])
        p1_acc += tl.dot(hk, wk)
    for k in tl.static_range(0, 8):
        ko = k * 64
        ek = tl.load(sa_emb_ptr + idx[:, None] * SA_EMB_DIM + (SA_DIM + ko + r64[None, :]))
        tl.store(in1_out_ptr + base768 + (256 + ko + r64[None, :]), ek)
        wk = tl.load(q1_twin + (256 + ko + r64[:, None]) * 256 + r256[None, :])
        p1_acc += tl.dot(ek, wk)

    h1 = tl.where(p1_acc > 0.0, p1_acc, tl.exp(p1_acc) - 1.0).to(tl.bfloat16)
    tl.store(p1_out_ptr + base256, p1_acc.to(tl.bfloat16))
    tl.store(h1_out_ptr + base256, h1)
    tl.debug_barrier()

    q2b = tl.load(q2b_ptr + twin * 256 + r256).to(tl.float32)
    p2_acc = q2b[None, :] + tl.zeros((BLOCK_B, 256), dtype=tl.float32)
    q2_twin = q2w_ptr + twin * (256 * 256)
    for k in tl.static_range(0, 4):
        ko = k * 64
        hk = tl.load(h1_out_ptr + twin * (256 * 256) + rb[:, None] * 256 + (ko + r64[None, :]))
        wk = tl.load(q2_twin + (ko + r64[:, None]) * 256 + r256[None, :])
        p2_acc += tl.dot(hk, wk)

    h2 = tl.where(p2_acc > 0.0, p2_acc, tl.exp(p2_acc) - 1.0).to(tl.bfloat16)
    tl.store(p2_out_ptr + base256, p2_acc.to(tl.bfloat16))
    tl.store(h2_out_ptr + base256, h2)

    tl.debug_barrier()

    # HL-Gauss head: bf16 x bf16 products accumulated in fp32 (exact fp32 math on the stored weights), in
    # 64-row K chunks like the trunk (a whole [256, BP] weight tile in registers spills).
    rbp = tl.arange(0, BP)
    bmask = rbp < NB
    q3b = tl.load(q3b_ptr + twin * NB + rbp, mask=bmask, other=0.0).to(tl.float32)
    logits = q3b[None, :] + tl.zeros((BLOCK_B, BP), dtype=tl.float32)
    q3_twin = q3w_ptr + twin * (256 * NB)
    for k in tl.static_range(0, 4):
        ko = k * 64
        hk = tl.load(h2_out_ptr + twin * (256 * 256) + rb[:, None] * 256 + (ko + r64[None, :]))
        wk = tl.load(q3_twin + (ko + r64[:, None]) * NB + rbp[None, :], mask=bmask[None, :], other=0.0)
        logits += tl.dot(hk, wk)
    logits = tl.where(bmask[None, :], logits, -float("inf"))
    mx = tl.max(logits, axis=1)
    e = tl.exp(logits - mx[:, None])
    se = tl.sum(e, axis=1)
    p = e / se[:, None]
    logp = tl.where(bmask[None, :], logits - (mx + tl.log(se))[:, None], 0.0)
    ub = tl.where(bmask, U_LO + rbp.to(tl.float32) * DU, 0.0)
    u_mean = tl.sum(p * ub[None, :], axis=1)
    u_var = tl.maximum(tl.sum(p * (ub * ub)[None, :], axis=1) - u_mean * u_mean, 0.0)
    pred = tl.where(u_mean >= 0.0, 1.0, -1.0) * ((tl.abs(u_mean) + 1.0) * (tl.abs(u_mean) + 1.0) - 1.0)
    tgt = tl.load(tgt_ptr + idx)
    y_net = tgt
    if HAS_PRIOR:
        delta = (prior_coef * tl.sqrt(tl.load(td_ms_ptr))) * tl.load(prior_ptr + idx * NH + twin)
        pred += delta
        y_net = tgt - delta
    u_y = _signed_sqrt_tl(y_net)
    near = ((u_y < U_LO + 3.0 * SIGMA) | (u_y > U_HI - 3.0 * SIGMA)).to(tl.float32)
    u_y = tl.minimum(tl.maximum(u_y, U_LO), U_HI)
    # Bin edges e_b = U_LO + (b - 1/2) DU from one expression, so neighbouring bins share them exactly.
    inv_s = 1.0 / (SIGMA * 1.4142135623730951)
    bf = rbp.to(tl.float32)
    cdf_hi = tl.math.erf((U_LO + (bf[None, :] + 0.5) * DU - u_y[:, None]) * inv_s)
    cdf_lo = tl.math.erf((U_LO + (bf[None, :] - 0.5) * DU - u_y[:, None]) * inv_s)
    z = tl.math.erf((U_LO + (NB - 0.5) * DU - u_y) * inv_s) - tl.math.erf((U_LO - 0.5 * DU - u_y) * inv_s)
    q = tl.where(bmask[None, :], (cdf_hi - cdf_lo) / z[:, None], 0.0)
    ce = -tl.sum(q * logp, axis=1)
    dlog = ((p - q) * inv_b).to(tl.bfloat16)
    tl.store(dlog_out_ptr + twin * (256 * BP) + rb[:, None] * BP + rbp[None, :], dlog)
    if twin == 0:
        tl.store(tgt_out_ptr + rb, tgt)
    tl.store(td_out_ptr + rb * NH + twin, tl.abs(pred - tgt))
    tl.store(pred_out_ptr + rb * NH + twin, pred)
    tl.store(stat_out_ptr + rb * NH + twin, u_mean)
    tl.store(stat_out_ptr + 256 * NH + rb * NH + twin, u_var)
    tl.store(stat_out_ptr + 2 * 256 * NH + rb * NH + twin, ce)
    tl.store(stat_out_ptr + 3 * 256 * NH + rb * NH + twin, near)


@triton.jit
def _critic_bwd_dx_hl_kernel(
    q1w_ptr,
    q2w_ptr,
    q3w_ptr,
    p0_ptr,
    d0inv_ptr,
    h0_ptr,
    p1_ptr,
    h1_ptr,
    p2_ptr,
    h2_ptr,
    dlog_ptr,
    dp2_out_ptr,
    dp1_out_ptr,
    dp0_out_ptr,
    NB: tl.constexpr,
    BP: tl.constexpr,
    BLOCK_B: tl.constexpr,
):
    """fast_v4's _critic_bwd_dx_fused_kernel with dh2 = dlog [B, BP] @ q3_w^T [BP, 256] (HL-Gauss head)."""
    twin = tl.program_id(0)
    blk = tl.program_id(1)
    rb = blk * BLOCK_B + tl.arange(0, BLOCK_B)
    r256 = tl.arange(0, 256)
    r64 = tl.arange(0, 64)
    rbp = tl.arange(0, BP)
    base256 = twin * (256 * 256) + rb[:, None] * 256 + r256[None, :]

    dlog = tl.load(dlog_ptr + twin * (256 * BP) + rb[:, None] * BP + rbp[None, :])
    for c in tl.static_range(0, 4):  # dh2 in 64-column chunks: a whole [BP, 256] weight tile spills
        co = c * 64
        q3w_t = tl.load(q3w_ptr + twin * (256 * NB) + (co + r64[None, :]) * NB + rbp[:, None], mask=rbp[:, None] < NB, other=0.0)
        dh2 = tl.dot(dlog, q3w_t)
        offs = twin * (256 * 256) + rb[:, None] * 256 + (co + r64[None, :])
        p2 = tl.load(p2_ptr + offs).to(tl.float32)
        h2 = tl.load(h2_ptr + offs).to(tl.float32)
        tl.store(dp2_out_ptr + offs, (dh2 * tl.where(p2 > 0.0, 1.0, h2 + 1.0)).to(tl.bfloat16))
    tl.debug_barrier()

    dh1 = tl.zeros((BLOCK_B, 256), dtype=tl.float32)
    q2_twin = q2w_ptr + twin * (256 * 256)
    for k in tl.static_range(0, 4):
        ko = k * 64
        dp2_k = tl.load(dp2_out_ptr + twin * (256 * 256) + rb[:, None] * 256 + (ko + r64[None, :]))
        w_t = tl.load(q2_twin + r256[None, :] * 256 + (ko + r64[:, None]))
        dh1 += tl.dot(dp2_k, w_t)
    p1 = tl.load(p1_ptr + base256).to(tl.float32)
    h1 = tl.load(h1_ptr + base256).to(tl.float32)
    dp1 = (dh1 * tl.where(p1 > 0.0, 1.0, h1 + 1.0)).to(tl.bfloat16)
    tl.store(dp1_out_ptr + base256, dp1)
    tl.debug_barrier()

    dh0 = tl.zeros((BLOCK_B, 256), dtype=tl.float32)
    q1_twin = q1w_ptr + twin * (768 * 256)
    for k in tl.static_range(0, 4):
        ko = k * 64
        dp1_k = tl.load(dp1_out_ptr + twin * (256 * 256) + rb[:, None] * 256 + (ko + r64[None, :]))
        w_t = tl.load(q1_twin + r256[None, :] * 256 + (ko + r64[:, None]))
        dh0 += tl.dot(dp1_k, w_t)

    p0 = tl.load(p0_ptr + base256)
    h0 = tl.load(h0_ptr + base256).to(tl.float32)
    d0inv = tl.load(d0inv_ptr + twin * 256 + rb)
    dot_gh = tl.sum(dh0 * h0, axis=1) * (1.0 / 256.0)
    sgn = tl.where(p0 > 0.0, 1.0, tl.where(p0 < 0.0, -1.0, 0.0))
    dp0 = ((dh0 - sgn * dot_gh[:, None]) * d0inv[:, None]).to(tl.bfloat16)
    tl.store(dp0_out_ptr + base256, dp0)


@triton.jit
def _critic_dw_adam_hl_kernel(
    sa_ptr,
    in1_ptr,
    h1_ptr,
    h2_ptr,
    dp0_ptr,
    dp1_ptr,
    dp2_ptr,
    dlog_ptr,
    master_ptr,
    shadow_ptr,
    m_ptr,
    v_ptr,
    step_base_ptr,
    step_off: tl.constexpr,
    lr,
    beta1,
    beta2,
    eps,
    OFF_Q0W: tl.constexpr,
    OFF_Q0B: tl.constexpr,
    OFF_Q1W: tl.constexpr,
    OFF_Q1B: tl.constexpr,
    OFF_Q2W: tl.constexpr,
    OFF_Q2B: tl.constexpr,
    OFF_Q3W: tl.constexpr,
    OFF_Q3B: tl.constexpr,
    SA_DIM: tl.constexpr,
    NB: tl.constexpr,
    BP: tl.constexpr,
):
    """Grid (K, 68 + 4 * BP / 64): programs < 68 are v6's q0..q2 dW+Adam tiles (the inlined v6 kernel); the
    rest are 64x64 tiles of dq3_w = h2^T dlog [256, NB] (+ dq3_b = column sums of dlog on the first row tile)."""
    tid = tl.program_id(1)
    if tid < 68:
        _critic_dw_adam_fused_kernel(
            sa_ptr, in1_ptr, h1_ptr, h2_ptr, dp0_ptr, dp1_ptr, dp2_ptr, dlog_ptr,
            master_ptr, shadow_ptr, m_ptr, v_ptr, step_base_ptr, step_off, lr, beta1, beta2, eps,
            OFF_Q0W, OFF_Q0B, OFF_Q1W, OFF_Q1B, OFF_Q2W, OFF_Q2B, OFF_Q3W, OFF_Q3B, SA_DIM,
        )
    else:
        twin = tl.program_id(0)
        r64 = tl.arange(0, 64)
        step_f = (tl.load(step_base_ptr) + step_off).to(tl.float32)
        lt = tid - 68
        tm, tn = lt // (BP // 64), lt % (BP // 64)
        mo, no = tm * 64 + r64, tn * 64 + r64
        n_mask = no < NB
        acc = tl.zeros((64, 64), dtype=tl.float32)
        b_acc = tl.zeros((64,), dtype=tl.float32)
        h2_t = h2_ptr + twin * (256 * 256)
        dl_t = dlog_ptr + twin * (256 * BP)
        for k in tl.static_range(0, 4):
            ko = k * 64 + r64
            a_t = tl.load(h2_t + ko[None, :] * 256 + mo[:, None])
            b = tl.load(dl_t + ko[:, None] * BP + no[None, :])
            acc += tl.dot(a_t, b)
            if tm == 0:
                b_acc += tl.sum(b.to(tl.float32), axis=0)
        w_offs = OFF_Q3W + twin * (256 * NB) + mo[:, None] * NB + no[None, :]
        _adam_inline(master_ptr, shadow_ptr, m_ptr, v_ptr, acc, step_f, lr, beta1, beta2, eps, w_offs, n_mask[None, :])
        if tm == 0:
            b_offs = OFF_Q3B + twin * NB + no
            _adam_inline(master_ptr, shadow_ptr, m_ptr, v_ptr, b_acc, step_f, lr, beta1, beta2, eps, b_offs, n_mask)


# =============================================================================
# H-STEP SALE DYNAMICS LOSS (v8 --zsa-horizon): fused Triton fwd / BPTT / dW+Adam, 16 row-blocks of 16
# (each program owns its rows across all H steps, so the unroll needs no cross-program sync).
# =============================================================================
@triton.jit
def _ms_zs_fwd_kernel(
    oano_ptr, seg_idx_ptr, cursor_ptr, cont_ptr, rtilde_ptr,
    zs1w_ptr, zs1b_ptr, zs2w_ptr, zs2b_ptr, zs3w_ptr, zs3b_ptr,
    obs_out_ptr, p1_out_ptr, h1_out_ptr, p2_out_ptr, h2_out_ptr, p3_out_ptr, dinv_out_ptr, zso_out_ptr,
    zain_out_ptr, zsnext_out_ptr, m_out_ptr, rt_out_ptr,
    STEP_OFF: tl.constexpr, S_DIM: tl.constexpr, A_DIM: tl.constexpr, OANO_DIM: tl.constexpr,
    ZSA_IN_DIM: tl.constexpr, H: tl.constexpr, E: tl.constexpr, T: tl.constexpr, SLOT: tl.constexpr,
    BLOCK_B: tl.constexpr,
):
    """Programs [0, 16): zs(s_t) of the sampled starts (+ the per-step mask, standardized reward and action
    columns of zain for h < H). Programs [16, 16 + 16 H): the stop-gradient targets zs(s'_(t+h)), h < H.
    Row t + h of a start is idx + h E while it stays in the start's rollout slot, else idx (masked)."""
    pid = tl.program_id(0)
    is_next = pid >= 16
    hn = tl.maximum(pid // 16 - 1, 0)
    rb = (pid % 16) * BLOCK_B + tl.arange(0, BLOCK_B)
    idx = tl.load(seg_idx_ptr + (tl.load(cursor_ptr) + STEP_OFF) * 256 + rb)
    step = (idx % SLOT) // E
    r256 = tl.arange(0, 256)
    r32 = tl.arange(0, 32)
    r64 = tl.arange(0, 64)
    r8 = tl.arange(0, 8)
    amask = r8[None, :] < A_DIM

    row = tl.where(step + hn < T, idx + hn * E, idx)
    in_col_off = (S_DIM + A_DIM) if is_next else 0
    x_mask = r32[None, :] < S_DIM
    x = tl.load(oano_ptr + row[:, None] * OANO_DIM + (in_col_off + r32[None, :]), mask=x_mask, other=0.0)
    if not is_next:
        tl.store(obs_out_ptr + rb[:, None] * S_DIM + r32[None, :], x, mask=x_mask)
        alive = tl.full((BLOCK_B,), 1.0, tl.float32)
        for h in tl.static_range(H):
            ok = step + h < T
            row_h = tl.where(ok, idx + h * E, idx)
            tl.store(m_out_ptr + h * 256 + rb, tl.where(ok, alive, 0.0))
            tl.store(rt_out_ptr + h * 256 + rb, tl.load(rtilde_ptr + row_h))
            act = tl.load(oano_ptr + row_h[:, None] * OANO_DIM + (S_DIM + r8[None, :]), mask=amask, other=0.0)
            tl.store(zain_out_ptr + (h * 256 + rb[:, None]) * ZSA_IN_DIM + (256 + r8[None, :]), act, mask=amask)
            alive = alive * tl.load(cont_ptr + row_h)

    w1_t = tl.load(zs1w_ptr + r256[None, :] * S_DIM + r32[:, None], mask=r32[:, None] < S_DIM, other=0.0)
    b1 = tl.load(zs1b_ptr + r256).to(tl.float32)
    p1 = tl.dot(x, w1_t) + b1[None, :]
    h1 = tl.where(p1 > 0.0, p1, tl.exp(p1) - 1.0).to(tl.bfloat16)
    rowb = pid * BLOCK_B + tl.arange(0, BLOCK_B)
    baseb = rowb[:, None] * 256 + r256[None, :]
    tl.store(h1_out_ptr + baseb, h1)
    if not is_next:
        tl.store(p1_out_ptr + rb[:, None] * 256 + r256[None, :], p1.to(tl.bfloat16))
    tl.debug_barrier()

    b2 = tl.load(zs2b_ptr + r256).to(tl.float32)
    p2 = b2[None, :] + tl.zeros((BLOCK_B, 256), dtype=tl.float32)
    for k in tl.static_range(0, 4):
        ko = k * 64
        hk = tl.load(h1_out_ptr + rowb[:, None] * 256 + (ko + r64[None, :]))
        wk_t = tl.load(zs2w_ptr + r256[None, :] * 256 + (ko + r64[:, None]))
        p2 += tl.dot(hk, wk_t)
    h2 = tl.where(p2 > 0.0, p2, tl.exp(p2) - 1.0).to(tl.bfloat16)
    tl.store(h2_out_ptr + baseb, h2)
    if not is_next:
        tl.store(p2_out_ptr + rb[:, None] * 256 + r256[None, :], p2.to(tl.bfloat16))
    tl.debug_barrier()

    b3 = tl.load(zs3b_ptr + r256).to(tl.float32)
    p3 = b3[None, :] + tl.zeros((BLOCK_B, 256), dtype=tl.float32)
    for k in tl.static_range(0, 4):
        ko = k * 64
        hk = tl.load(h2_out_ptr + rowb[:, None] * 256 + (ko + r64[None, :]))
        wk_t = tl.load(zs3w_ptr + r256[None, :] * 256 + (ko + r64[:, None]))
        p3 += tl.dot(hk, wk_t)
    d = tl.maximum(tl.sum(tl.abs(p3), axis=1) * (1.0 / 256.0), 1e-8)
    dinv = 1.0 / d
    zs_f = p3 * dinv[:, None]
    if is_next:
        tl.store(zsnext_out_ptr + (hn * 256 + rb[:, None]) * 256 + r256[None, :], zs_f)
    else:
        zs_bf = zs_f.to(tl.bfloat16)
        tl.store(p3_out_ptr + rb[:, None] * 256 + r256[None, :], p3)
        tl.store(dinv_out_ptr + rb, dinv)
        tl.store(zso_out_ptr + rb[:, None] * 256 + r256[None, :], zs_bf)
        tl.store(zain_out_ptr + rb[:, None] * ZSA_IN_DIM + r256[None, :], zs_bf)


@triton.jit
def _ms_zsa_fwd_kernel(
    zain_ptr, zsnext_ptr, m_ptr, rt_ptr, rhead_ptr,
    zsa1w_ptr, zsa1b_ptr, zsa2w_ptr, zsa2b_ptr, zsa3w_ptr, zsa3b_ptr,
    zp1_out_ptr, zh1_out_ptr, zp2_out_ptr, zh2_out_ptr, pred_out_ptr, dpred_out_ptr, dr_out_ptr, acc_ptr,
    LOG_LOSS: tl.constexpr, A_DIM: tl.constexpr, ZSA_IN_DIM: tl.constexpr, H: tl.constexpr, BLOCK_B: tl.constexpr,
):
    """z^h = zsa(z^(h-1), a_(t+h-1)) for h = 1..H on this program's rows. Writes every step's activations, the
    fp32 prediction, the masked loss gradient dL/dz^h (latent per-dim MSE + reward head) and dL/dr_hat.
    L = sum_h,b m [mean_d (z^h - zs')^2 + (w_r' z^h + b_r - r~)^2] / (H B)."""
    blk = tl.program_id(0)
    rb = blk * BLOCK_B + tl.arange(0, BLOCK_B)
    r256 = tl.arange(0, 256)
    r64 = tl.arange(0, 64)
    r16 = tl.arange(0, 16)
    inv_hb = 1.0 / (H * 256.0)
    wr = tl.load(rhead_ptr + r256)
    br = tl.load(rhead_ptr + 256)
    b1 = tl.load(zsa1b_ptr + r256).to(tl.float32)
    b2 = tl.load(zsa2b_ptr + r256).to(tl.float32)
    b3 = tl.load(zsa3b_ptr + r256).to(tl.float32)
    for h in tl.static_range(H):
        base = (h * 256 + rb[:, None]) * 256 + r256[None, :]
        zin = zain_ptr + (h * 256 + rb[:, None]) * ZSA_IN_DIM
        p1 = b1[None, :] + tl.zeros((BLOCK_B, 256), dtype=tl.float32)
        for k in tl.static_range(0, 4):
            ko = k * 64
            xk = tl.load(zin + (ko + r64[None, :]))
            wk_t = tl.load(zsa1w_ptr + r256[None, :] * ZSA_IN_DIM + (ko + r64[:, None]))
            p1 += tl.dot(xk, wk_t)
        x_tail = tl.load(zin + (256 + r16[None, :]), mask=r16[None, :] < A_DIM, other=0.0)
        w_tail_t = tl.load(zsa1w_ptr + r256[None, :] * ZSA_IN_DIM + (256 + r16[:, None]), mask=r16[:, None] < A_DIM, other=0.0)
        p1 += tl.dot(x_tail, w_tail_t)
        h1 = tl.where(p1 > 0.0, p1, tl.exp(p1) - 1.0).to(tl.bfloat16)
        tl.store(zp1_out_ptr + base, p1.to(tl.bfloat16))
        tl.store(zh1_out_ptr + base, h1)
        tl.debug_barrier()

        p2 = b2[None, :] + tl.zeros((BLOCK_B, 256), dtype=tl.float32)
        for k in tl.static_range(0, 4):
            ko = k * 64
            hk = tl.load(zh1_out_ptr + (h * 256 + rb[:, None]) * 256 + (ko + r64[None, :]))
            wk_t = tl.load(zsa2w_ptr + r256[None, :] * 256 + (ko + r64[:, None]))
            p2 += tl.dot(hk, wk_t)
        h2 = tl.where(p2 > 0.0, p2, tl.exp(p2) - 1.0).to(tl.bfloat16)
        tl.store(zp2_out_ptr + base, p2.to(tl.bfloat16))
        tl.store(zh2_out_ptr + base, h2)
        tl.debug_barrier()

        pred = b3[None, :] + tl.zeros((BLOCK_B, 256), dtype=tl.float32)
        for k in tl.static_range(0, 4):
            ko = k * 64
            hk = tl.load(zh2_out_ptr + (h * 256 + rb[:, None]) * 256 + (ko + r64[None, :]))
            wk_t = tl.load(zsa3w_ptr + r256[None, :] * 256 + (ko + r64[:, None]))
            pred += tl.dot(hk, wk_t)

        m = tl.load(m_ptr + h * 256 + rb)
        diff = pred - tl.load(zsnext_ptr + base)
        r_err = tl.sum(pred * wr[None, :], axis=1) + br - tl.load(rt_ptr + h * 256 + rb)
        dr = 2.0 * inv_hb * m * r_err
        dpred = diff * ((2.0 / 256.0) * inv_hb * m)[:, None] + dr[:, None] * wr[None, :]
        tl.store(pred_out_ptr + base, pred)
        tl.store(dpred_out_ptr + base, dpred)
        tl.store(dr_out_ptr + h * 256 + rb, dr)
        if h + 1 < H:
            tl.store(zain_ptr + ((h + 1) * 256 + rb[:, None]) * ZSA_IN_DIM + r256[None, :], pred.to(tl.bfloat16))
            tl.debug_barrier()
        if LOG_LOSS:
            tl.atomic_add(acc_ptr, tl.sum(m * tl.sum(diff * diff, axis=1)) * (inv_hb / 256.0))
            tl.atomic_add(acc_ptr + 1, tl.sum(m * r_err * r_err) * inv_hb)
            tl.atomic_add(acc_ptr + 2, tl.sum(m) * inv_hb)


@triton.jit
def _ms_bwd_dx_kernel(
    zsa3w_ptr, zsa2w_ptr, zsa1w_ptr, zs3w_ptr, zs2w_ptr,
    zp2_ptr, zh2_ptr, zp1_ptr, zh1_ptr, p3_ptr, dinv_ptr, zso_ptr, p2_ptr, h2_ptr, p1_ptr, h1_ptr, dpred_ptr,
    g_out_ptr, dzp2_out_ptr, dzp1_out_ptr, dp3_out_ptr, dp2_out_ptr, dp1_out_ptr,
    ZSA_IN_DIM: tl.constexpr, H: tl.constexpr, BLOCK_B: tl.constexpr,
):
    """BPTT h = H..1 on this program's rows: g_h = dL/dz^h (own loss + the carry from step h+1's z input),
    then the zs encoder (AvgL1Norm included) with the carry into z^0 = zs(s_t)."""
    blk = tl.program_id(0)
    rb = blk * BLOCK_B + tl.arange(0, BLOCK_B)
    r256 = tl.arange(0, 256)
    r64 = tl.arange(0, 64)
    carry = tl.zeros((BLOCK_B, 256), dtype=tl.float32)
    for hh in tl.static_range(H):
        h = H - 1 - hh
        base = (h * 256 + rb[:, None]) * 256 + r256[None, :]
        g = tl.load(dpred_ptr + base) + carry
        tl.store(g_out_ptr + base, g.to(tl.bfloat16))
        tl.debug_barrier()
        dzh2 = tl.zeros((BLOCK_B, 256), dtype=tl.float32)
        for k in tl.static_range(0, 4):
            ko = k * 64
            dk = tl.load(g_out_ptr + (h * 256 + rb[:, None]) * 256 + (ko + r64[None, :]))
            wk = tl.load(zsa3w_ptr + (ko + r64[:, None]) * 256 + r256[None, :])
            dzh2 += tl.dot(dk, wk)
        zp2 = tl.load(zp2_ptr + base).to(tl.float32)
        zh2 = tl.load(zh2_ptr + base).to(tl.float32)
        tl.store(dzp2_out_ptr + base, (dzh2 * tl.where(zp2 > 0.0, 1.0, zh2 + 1.0)).to(tl.bfloat16))
        tl.debug_barrier()
        dzh1 = tl.zeros((BLOCK_B, 256), dtype=tl.float32)
        for k in tl.static_range(0, 4):
            ko = k * 64
            dk = tl.load(dzp2_out_ptr + (h * 256 + rb[:, None]) * 256 + (ko + r64[None, :]))
            wk = tl.load(zsa2w_ptr + (ko + r64[:, None]) * 256 + r256[None, :])
            dzh1 += tl.dot(dk, wk)
        zp1 = tl.load(zp1_ptr + base).to(tl.float32)
        zh1 = tl.load(zh1_ptr + base).to(tl.float32)
        tl.store(dzp1_out_ptr + base, (dzh1 * tl.where(zp1 > 0.0, 1.0, zh1 + 1.0)).to(tl.bfloat16))
        tl.debug_barrier()
        carry = tl.zeros((BLOCK_B, 256), dtype=tl.float32)
        for k in tl.static_range(0, 4):
            ko = k * 64
            dk = tl.load(dzp1_out_ptr + (h * 256 + rb[:, None]) * 256 + (ko + r64[None, :]))
            wk = tl.load(zsa1w_ptr + (ko + r64[:, None]) * ZSA_IN_DIM + r256[None, :])
            carry += tl.dot(dk, wk)

    base256 = rb[:, None] * 256 + r256[None, :]
    p3 = tl.load(p3_ptr + base256)
    zso = tl.load(zso_ptr + base256).to(tl.float32)
    dinv = tl.load(dinv_ptr + rb)
    dot_gz = tl.sum(carry * zso, axis=1) * (1.0 / 256.0)
    sgn = tl.where(p3 > 0.0, 1.0, tl.where(p3 < 0.0, -1.0, 0.0))
    tl.store(dp3_out_ptr + base256, ((carry - sgn * dot_gz[:, None]) * dinv[:, None]).to(tl.bfloat16))
    tl.debug_barrier()
    dh2 = tl.zeros((BLOCK_B, 256), dtype=tl.float32)
    for k in tl.static_range(0, 4):
        ko = k * 64
        dk = tl.load(dp3_out_ptr + rb[:, None] * 256 + (ko + r64[None, :]))
        wk = tl.load(zs3w_ptr + (ko + r64[:, None]) * 256 + r256[None, :])
        dh2 += tl.dot(dk, wk)
    p2 = tl.load(p2_ptr + base256).to(tl.float32)
    h2 = tl.load(h2_ptr + base256).to(tl.float32)
    tl.store(dp2_out_ptr + base256, (dh2 * tl.where(p2 > 0.0, 1.0, h2 + 1.0)).to(tl.bfloat16))
    tl.debug_barrier()
    dh1 = tl.zeros((BLOCK_B, 256), dtype=tl.float32)
    for k in tl.static_range(0, 4):
        ko = k * 64
        dk = tl.load(dp2_out_ptr + rb[:, None] * 256 + (ko + r64[None, :]))
        wk = tl.load(zs2w_ptr + (ko + r64[:, None]) * 256 + r256[None, :])
        dh1 += tl.dot(dk, wk)
    p1 = tl.load(p1_ptr + base256).to(tl.float32)
    h1 = tl.load(h1_ptr + base256).to(tl.float32)
    tl.store(dp1_out_ptr + base256, (dh1 * tl.where(p1 > 0.0, 1.0, h1 + 1.0)).to(tl.bfloat16))


@triton.jit
def _ms_dw_adam_kernel(
    obs_ptr, h1_ptr, h2_ptr, zain_ptr, zh1_ptr, zh2_ptr, pred_ptr, dr_ptr,
    dp1_ptr, dp2_ptr, dp3_ptr, dzp1_ptr, dzp2_ptr, g_ptr,
    master_ptr, shadow_ptr, m_ptr, v_ptr, rh_ptr, rh_shadow_ptr, rh_m_ptr, rh_v_ptr, step_base_ptr,
    step_off: tl.constexpr, lr, beta1, beta2, eps,
    OFF_ZS1W: tl.constexpr, OFF_ZS1B: tl.constexpr, OFF_ZS2W: tl.constexpr, OFF_ZS2B: tl.constexpr,
    OFF_ZS3W: tl.constexpr, OFF_ZS3B: tl.constexpr, OFF_ZSA1W: tl.constexpr, OFF_ZSA1B: tl.constexpr,
    OFF_ZSA2W: tl.constexpr, OFF_ZSA2B: tl.constexpr, OFF_ZSA3W: tl.constexpr, OFF_ZSA3B: tl.constexpr,
    S_DIM: tl.constexpr, ZSA_IN_DIM: tl.constexpr, H: tl.constexpr,
):
    """_enc_dw_adam_fused_kernel with the zsa layers' row reduction over all H * 256 unrolled rows, plus
    program 88: the reward head's dW (sum_rows dr z^h, sum dr) and Adam on its own fp32 state."""
    tid = tl.program_id(0)
    r64 = tl.arange(0, 64)
    r32 = tl.arange(0, 32)
    step_f = (tl.load(step_base_ptr) + step_off).to(tl.float32)

    if tid < 16:
        tm, tn = tid // 4, tid % 4
        mo, no = tm * 64 + r64, tn * 64 + r64
        acc = tl.zeros((64, 64), dtype=tl.float32)
        b_acc = tl.zeros((64,), dtype=tl.float32)
        for k in tl.static_range(0, 4 * H):
            ko = k * 64 + r64
            g_t = tl.load(g_ptr + ko[None, :] * 256 + mo[:, None])
            x = tl.load(zh2_ptr + ko[:, None] * 256 + no[None, :])
            acc += tl.dot(g_t, x)
            if tn == 0:
                b_acc += tl.sum(g_t.to(tl.float32), axis=1)
        _adam_inline(master_ptr, shadow_ptr, m_ptr, v_ptr, acc, step_f, lr, beta1, beta2, eps, OFF_ZSA3W + mo[:, None] * 256 + no[None, :], True)
        if tn == 0:
            _adam_inline(master_ptr, shadow_ptr, m_ptr, v_ptr, b_acc, step_f, lr, beta1, beta2, eps, OFF_ZSA3B + mo, True)
    elif tid < 32:
        lt = tid - 16
        tm, tn = lt // 4, lt % 4
        mo, no = tm * 64 + r64, tn * 64 + r64
        acc = tl.zeros((64, 64), dtype=tl.float32)
        b_acc = tl.zeros((64,), dtype=tl.float32)
        for k in tl.static_range(0, 4 * H):
            ko = k * 64 + r64
            g_t = tl.load(dzp2_ptr + ko[None, :] * 256 + mo[:, None])
            x = tl.load(zh1_ptr + ko[:, None] * 256 + no[None, :])
            acc += tl.dot(g_t, x)
            if tn == 0:
                b_acc += tl.sum(g_t.to(tl.float32), axis=1)
        _adam_inline(master_ptr, shadow_ptr, m_ptr, v_ptr, acc, step_f, lr, beta1, beta2, eps, OFF_ZSA2W + mo[:, None] * 256 + no[None, :], True)
        if tn == 0:
            _adam_inline(master_ptr, shadow_ptr, m_ptr, v_ptr, b_acc, step_f, lr, beta1, beta2, eps, OFF_ZSA2B + mo, True)
    elif tid < 52:
        lt = tid - 32
        tm, tn = lt // 5, lt % 5
        mo, no = tm * 64 + r64, tn * 64 + r64
        n_mask = no[None, :] < ZSA_IN_DIM
        acc = tl.zeros((64, 64), dtype=tl.float32)
        b_acc = tl.zeros((64,), dtype=tl.float32)
        for k in tl.static_range(0, 4 * H):
            ko = k * 64 + r64
            g_t = tl.load(dzp1_ptr + ko[None, :] * 256 + mo[:, None])
            x = tl.load(zain_ptr + ko[:, None] * ZSA_IN_DIM + no[None, :], mask=n_mask, other=0.0)
            acc += tl.dot(g_t, x)
            if tn == 0:
                b_acc += tl.sum(g_t.to(tl.float32), axis=1)
        _adam_inline(master_ptr, shadow_ptr, m_ptr, v_ptr, acc, step_f, lr, beta1, beta2, eps, OFF_ZSA1W + mo[:, None] * ZSA_IN_DIM + no[None, :], n_mask)
        if tn == 0:
            _adam_inline(master_ptr, shadow_ptr, m_ptr, v_ptr, b_acc, step_f, lr, beta1, beta2, eps, OFF_ZSA1B + mo, True)
    elif tid < 68:
        lt = tid - 52
        tm, tn = lt // 4, lt % 4
        mo, no = tm * 64 + r64, tn * 64 + r64
        acc = tl.zeros((64, 64), dtype=tl.float32)
        b_acc = tl.zeros((64,), dtype=tl.float32)
        for k in tl.static_range(0, 4):
            ko = k * 64 + r64
            g_t = tl.load(dp3_ptr + ko[None, :] * 256 + mo[:, None])
            x = tl.load(h2_ptr + ko[:, None] * 256 + no[None, :])
            acc += tl.dot(g_t, x)
            if tn == 0:
                b_acc += tl.sum(g_t.to(tl.float32), axis=1)
        _adam_inline(master_ptr, shadow_ptr, m_ptr, v_ptr, acc, step_f, lr, beta1, beta2, eps, OFF_ZS3W + mo[:, None] * 256 + no[None, :], True)
        if tn == 0:
            _adam_inline(master_ptr, shadow_ptr, m_ptr, v_ptr, b_acc, step_f, lr, beta1, beta2, eps, OFF_ZS3B + mo, True)
    elif tid < 84:
        lt = tid - 68
        tm, tn = lt // 4, lt % 4
        mo, no = tm * 64 + r64, tn * 64 + r64
        acc = tl.zeros((64, 64), dtype=tl.float32)
        b_acc = tl.zeros((64,), dtype=tl.float32)
        for k in tl.static_range(0, 4):
            ko = k * 64 + r64
            g_t = tl.load(dp2_ptr + ko[None, :] * 256 + mo[:, None])
            x = tl.load(h1_ptr + ko[:, None] * 256 + no[None, :])
            acc += tl.dot(g_t, x)
            if tn == 0:
                b_acc += tl.sum(g_t.to(tl.float32), axis=1)
        _adam_inline(master_ptr, shadow_ptr, m_ptr, v_ptr, acc, step_f, lr, beta1, beta2, eps, OFF_ZS2W + mo[:, None] * 256 + no[None, :], True)
        if tn == 0:
            _adam_inline(master_ptr, shadow_ptr, m_ptr, v_ptr, b_acc, step_f, lr, beta1, beta2, eps, OFF_ZS2B + mo, True)
    elif tid < 88:
        tm1 = tid - 84
        mo1 = tm1 * 64 + r64
        n_mask1 = r32[None, :] < S_DIM
        acc1 = tl.zeros((64, 32), dtype=tl.float32)
        b_acc1 = tl.zeros((64,), dtype=tl.float32)
        for k in tl.static_range(0, 4):
            ko1 = k * 64 + r64
            g_t1 = tl.load(dp1_ptr + ko1[None, :] * 256 + mo1[:, None])
            x1 = tl.load(obs_ptr + ko1[:, None] * S_DIM + r32[None, :], mask=n_mask1, other=0.0)
            acc1 += tl.dot(g_t1, x1)
            b_acc1 += tl.sum(g_t1.to(tl.float32), axis=1)
        _adam_inline(master_ptr, shadow_ptr, m_ptr, v_ptr, acc1, step_f, lr, beta1, beta2, eps, OFF_ZS1W + mo1[:, None] * S_DIM + r32[None, :], n_mask1)
        _adam_inline(master_ptr, shadow_ptr, m_ptr, v_ptr, b_acc1, step_f, lr, beta1, beta2, eps, OFF_ZS1B + mo1, True)
    else:
        r256 = tl.arange(0, 256)
        gw = tl.zeros((256,), dtype=tl.float32)
        gb = tl.zeros((64,), dtype=tl.float32)
        for k in tl.static_range(0, 4 * H):
            ko = k * 64 + r64
            dr = tl.load(dr_ptr + ko)
            gw += tl.sum(dr[:, None] * tl.load(pred_ptr + ko[:, None] * 256 + r256[None, :]), axis=0)
            gb += dr
        _adam_inline(rh_ptr, rh_shadow_ptr, rh_m_ptr, rh_v_ptr, gw, step_f, lr, beta1, beta2, eps, r256, True)
        r2 = tl.arange(0, 2)
        _adam_inline(rh_ptr, rh_shadow_ptr, rh_m_ptr, rh_v_ptr, tl.sum(gb, axis=0) + tl.zeros((2,), dtype=tl.float32),
                     step_f, lr, beta1, beta2, eps, 256 + r2, r2 < 1)


class FlatMasterShadowState:
    """Packs module params into flat FP32 master + BF16 shadow + Adam moments (NO grad_buf!)."""

    def __init__(self, module: nn.Module, lr: float, beta1: float = 0.9, beta2: float = 0.999, eps: float = 1e-8):
        self.module = module
        self.lr, self.beta1, self.beta2, self.eps = float(lr), float(beta1), float(beta2), float(eps)
        self.params = list(module.parameters())
        device = self.params[0].device
        self.total = sum(p.numel() for p in self.params)
        self.master = torch.empty(self.total, device=device, dtype=torch.float32)
        self.shadow = torch.empty(self.total, device=device, dtype=torch.bfloat16)
        self.m = torch.zeros(self.total, device=device, dtype=torch.float32)
        self.v = torch.zeros(self.total, device=device, dtype=torch.float32)
        self.step_t = torch.zeros((), device=device, dtype=torch.int64)
        self.offsets = {}
        self._slices = []
        off = 0
        with torch.no_grad():
            for name, p in module.named_parameters():
                n = p.numel()
                self.master[off : off + n].copy_(p.detach().float().reshape(-1))
                self.shadow[off : off + n].copy_(self.master[off : off + n].bfloat16())
                p.data = self.shadow[off : off + n].view_as(p)
                self.offsets[name] = off
                self._slices.append((off, off + n, p.shape))
                off += n

    def advance_step(self, delta: int):
        _add_step_kernel[(1,)](self.step_t, delta)

    @torch.no_grad()
    def copy_master_to_module(self, target_module: nn.Module):
        for p_tgt, (s, e, shape) in zip(target_module.parameters(), self._slices):
            p_tgt.copy_(self.master[s:e].view(shape).to(p_tgt.dtype))

    @torch.no_grad()
    def snapshot_state(self):
        return (self.master.clone(), self.shadow.clone(), self.m.clone(), self.v.clone(), self.step_t.clone())

    @torch.no_grad()
    def restore_state(self, snap):
        master, shadow, m, v, step_t = snap
        self.master.copy_(master)
        self.shadow.copy_(shadow)
        self.m.copy_(m)
        self.v.copy_(v)
        self.step_t.copy_(step_t)


# =============================================================================
# K-HEAD CRITIC + ENCODER TRAINER: fast_v6's fused engine with the head axis in the grid
# =============================================================================
class FastEnsCriticV1:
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

    def __init__(self, agent: FastAgent, buffer: RecencyLAPBuffer, args: Args, device):
        if args.critic_batch_size != 256 or args.zs_dim != 256 or agent.critic.q0_w.shape[-1] != 256:
            raise ValueError("FastEnsCriticV1 requires critic_batch_size=256, zs_dim=256, critic_width=256")
        cap = buffer.capacity
        if cap % 256 != 0 or ((cap // 256) & ((cap // 256) - 1)) != 0:
            raise ValueError("FastEnsCriticV1 block-sum tree requires buffer.capacity = 256 * power_of_2")
        K = self.heads = agent.critic.q0_w.shape[0]
        self.hl = agent.critic.dist == "hlgauss"
        self.horizon = int(args.zsa_horizon)
        self.metric_names = self.metric_names + (
            ("aleatoric_u_std", "epistemic_u_std", "hl_clip_frac") if self.hl else ()
        ) + (("zsa_reward_loss", "zsa_valid_frac") if self.horizon > 1 else ())

        self.agent, self.buffer, self.args, self.device = agent, buffer, args, device
        self.s_dim, self.a_dim, self.z_dim = agent.state_dim, agent.action_dim, args.zs_dim
        self.sa_dim = self.s_dim + self.a_dim
        self.sa_emb_dim = self.sa_dim + 2 * self.z_dim
        self.oano_dim = 2 * self.s_dim + self.a_dim
        self.zsa_in_dim = self.z_dim + self.a_dim
        self.n_blocks = cap // 256

        self.critic_opt = FlatMasterShadowState(
            agent.critic, lr=args.critic_lr, beta1=args.critic_adam_beta1, beta2=args.critic_adam_beta2, eps=1e-8
        )
        self.encoder_opt = FlatMasterShadowState(
            agent.encoder, lr=args.encoder_lr, beta1=args.critic_adam_beta1, beta2=args.critic_adam_beta2, eps=1e-8
        )
        self.enc_layout = [(name, self.encoder_opt.offsets[name], p.shape) for name, p in agent.encoder.named_parameters()]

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

        self.cached_sa_emb = torch.empty(cap, self.sa_emb_dim, device=device, dtype=torch.bfloat16)
        self.cached_oano = torch.empty(cap, self.oano_dim, device=device, dtype=torch.bfloat16)
        self.cached_target_zs = torch.empty(cap, self.z_dim, device=device, dtype=torch.bfloat16)
        self.cached_alpha = torch.empty(cap, self.a_dim, device=device, dtype=torch.float32)
        self.cached_beta = torch.empty(cap, self.a_dim, device=device, dtype=torch.float32)
        self.cached_rew = torch.empty(cap, 1, device=device, dtype=torch.float32)
        self.cached_term = torch.empty(cap, 1, device=device, dtype=torch.float32)
        self.cached_targets = torch.zeros(cap, device=device, dtype=torch.float32)
        self.cached_prior = torch.zeros(cap, K, device=device, dtype=torch.float32)
        # ens_pess: base = lerp(twin_min, Qbar - beta sigma_ens, gate); beta/gate set from hindsight.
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

        # Private scratch buffers
        self.crit_idx = torch.zeros(256, device=device, dtype=torch.int64)
        self.sa_s = torch.zeros(256, self.sa_dim, device=device, dtype=torch.bfloat16)
        self.p0_s = torch.zeros(K, 256, 256, device=device, dtype=torch.float32)
        self.d0i_s = torch.zeros(K, 256, device=device, dtype=torch.float32)
        self.h0_s = torch.zeros(K, 256, 256, device=device, dtype=torch.bfloat16)
        self.in1_s = torch.zeros(K, 256, 768, device=device, dtype=torch.bfloat16)
        self.p1_s = torch.zeros(K, 256, 256, device=device, dtype=torch.bfloat16)
        self.h1_s = torch.zeros(K, 256, 256, device=device, dtype=torch.bfloat16)
        self.p2_s = torch.zeros(K, 256, 256, device=device, dtype=torch.bfloat16)
        self.h2_s = torch.zeros(K, 256, 256, device=device, dtype=torch.bfloat16)
        self.dpred_s = torch.zeros(K, 256, device=device, dtype=torch.bfloat16)
        self.td_s = torch.zeros(256, K, device=device, dtype=torch.float32)
        self.pred_s = torch.zeros(256, K, device=device, dtype=torch.float32)
        self.tgt_s = torch.zeros(256, device=device, dtype=torch.float32)
        self.dp2_s = torch.zeros(K, 256, 256, device=device, dtype=torch.bfloat16)
        self.dp1_s = torch.zeros(K, 256, 256, device=device, dtype=torch.bfloat16)
        self.dp0_s = torch.zeros(K, 256, 256, device=device, dtype=torch.bfloat16)
        if self.hl:
            c = agent.critic
            self.hl_bp = max(64, triton.next_power_of_2(c.hl_bins))
            self.dlog_s = torch.zeros(K, 256, self.hl_bp, device=device, dtype=torch.bfloat16)
            self.hl_stat_s = torch.zeros(4, 256, K, device=device, dtype=torch.float32)  # E_p u, Var_p u, CE, near-edge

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

        if self.horizon > 1:
            # H-step dynamics loss: per-row continuation flag, standardized reward, linear reward head (fp32
            # master [w_r; b_r] + Adam moments; it steps with the encoder's step counter).
            self.cached_cont = torch.zeros(cap, device=device, dtype=torch.float32)
            self.cached_rtilde = torch.zeros(cap, device=device, dtype=torch.float32)
            self.rhead = torch.zeros(self.z_dim + 1, device=device, dtype=torch.float32)
            self.rhead_shadow = torch.zeros_like(self.rhead, dtype=torch.bfloat16)
            self.rhead_m = torch.zeros_like(self.rhead)
            self.rhead_v = torch.zeros_like(self.rhead)
            self.rew_loss_acc = torch.zeros((), device=device)
            self.valid_acc = torch.zeros((), device=device)
            # Fused-kernel scratch: the unrolled zsa rows are [H * 256], step-major (row h * 256 + b).
            HB, bf, f32 = self.horizon * 256, torch.bfloat16, torch.float32
            self.ms_h1_s = torch.zeros(HB + 256, 256, device=device, dtype=bf)
            self.ms_h2_s = torch.zeros(HB + 256, 256, device=device, dtype=bf)
            self.ms_zain_s = torch.zeros(HB, self.zsa_in_dim, device=device, dtype=bf)
            self.ms_zsn_s = torch.zeros(HB, 256, device=device, dtype=f32)
            self.ms_m_s = torch.zeros(HB, device=device, dtype=f32)
            self.ms_rt_s = torch.zeros(HB, device=device, dtype=f32)
            self.ms_dr_s = torch.zeros(HB, device=device, dtype=f32)
            self.ms_pred_s = torch.zeros(HB, 256, device=device, dtype=f32)
            self.ms_dpred_s = torch.zeros(HB, 256, device=device, dtype=f32)
            self.ms_zp1_s, self.ms_zh1_s, self.ms_zp2_s, self.ms_zh2_s, self.ms_g_s, self.ms_dzp2_s, self.ms_dzp1_s = (
                torch.zeros(HB, 256, device=device, dtype=bf) for _ in range(7)
            )
            self.ms_acc = torch.zeros(3, device=device, dtype=f32)  # sum m*lat, sum m*rew, sum m (all / (H B))
        self.enc_stream = torch.cuda.Stream(device=device) if args.encoder_dual_stream else None
        self.joint_single_graph = None
        self.joint_block_graph = None

        self.cache_feature_fn = graph_compile(self._cache_features) if args.compile else self._cache_features
        self.cache_policy_fn = graph_compile(agent.policy) if args.compile else agent.policy
        self.target_chunk_fn = graph_compile(self._eval_target_chunk) if args.compile else self._eval_target_chunk
        self.log_crit_fn = graph_compile(self._log_critic_metrics) if args.compile else self._log_critic_metrics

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

    def _eval_target_chunk(self, next_obs_bf, target_zs_bf, alpha, beta, rew, term):
        agent, args = self.agent, self.args
        dt = torch.float16
        enc_t, crit_t = agent.fixed_encoder_target, agent.critic_target
        sd, zd = self.s_dim, self.z_dim
        no_dt = next_obs_bf.to(dt)
        tzs_dt = target_zs_bf.to(dt)
        zsa1_base = F.linear(tzs_dt, enc_t.zsa1.weight[:, :zd].to(dt), enc_t.zsa1.bias.to(dt))
        noK = no_dt.unsqueeze(0).expand(self.heads, -1, -1)
        q0_s = torch.bmm(noK, crit_t.q0_w[:, :sd, :].to(dt)) + crit_t.q0_b.to(dt)
        tzsK = tzs_dt.unsqueeze(0).expand(self.heads, -1, -1)
        q1_zs = torch.bmm(tzsK, crit_t.q1_w[:, 2 * zd :, :].to(dt)) + crit_t.q1_b.to(dt)

        native = Beta(alpha, beta, validate_args=False).sample((args.next_policy_samples,)).clamp(1e-6, 1.0 - 1e-6)
        physical = 2.0 * native - 1.0
        q = eval_heads_from_terms(enc_t, crit_t, physical, zsa1_base, q0_s, q1_zs, state_dim=sd, zs_dim=zd, dtype=dt)
        if crit_t.prior_coef:
            q = q + crit_t.prior_scale() * crit_t.prior(next_obs_bf.float().unsqueeze(0), physical)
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
        for start in range(0, self.buffer.size, chunk):
            end = start + chunk
            if refresh_norm:
                obs, act, next_obs, rew, term = normalize_rows(
                    self.buffer.data[start:end], self.buffer.fields, self.obs_means, self.obs_scales, self.reward_scales
                )
                obs_bf, act_bf, nobs_bf = obs.bfloat16(), act.bfloat16(), next_obs.bfloat16()
                oano_bf = torch.cat((obs_bf, act_bf, nobs_bf), -1)
                self.cached_oano[start:end].copy_(oano_bf)
                self.cached_sa_emb[start:end, : self.sa_dim].copy_(oano_bf[:, : self.sa_dim])
                self.cached_rew[start:end].copy_(rew)
                self.cached_term[start:end].copy_(term)
                self.cached_prior[start:end].copy_(self.agent.critic.prior(obs, act))
                next_obs_f32 = next_obs
            else:
                oano_bf = self.cached_oano[start:end]
                next_obs_f32 = oano_bf[:, self.sa_dim :].float() if refresh_policy else None
            if need_features:
                emb_bf, tzs_bf = self.cache_feature_fn(oano_bf)
                self.cached_sa_emb[start:end, self.sa_dim :].copy_(emb_bf)
                self.cached_target_zs[start:end].copy_(tzs_bf)
            if refresh_policy:
                alpha, beta = self.cache_policy_fn(next_obs_f32)
                self.cached_alpha[start:end].copy_(alpha)
                self.cached_beta[start:end].copy_(beta)
            tgt, stats = self.target_chunk_fn(
                oano_bf[:, self.sa_dim :],
                self.cached_target_zs[start:end],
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
        if refresh_norm and self.horizon > 1:
            self._refresh_dynamics_targets()
        self.cache_generation += 1

    @torch.no_grad()
    def _refresh_dynamics_targets(self):
        """Continuation flags (no termination/truncation on the row) and the buffer-standardized reward."""
        n, f = self.buffer.size, self.buffer.fields
        rows = self.buffer.data[:n]
        done = torch.maximum(rows[:, f["terminations"]], rows[:, f["truncations"]]).squeeze(-1)
        self.cached_cont[:n].copy_(1.0 - done)
        r = self.cached_rew[:n, 0]
        self.cached_rtilde[:n].copy_((r - r.mean()) / r.std().clamp_min(1e-6))

    @torch.no_grad()
    def _log_critic_metrics(self):
        td = self.td_s
        abs_td = td[:, :2].max(1).values
        extra = []
        if self.hl:
            u_mean, u_var, ce, near = self.hl_stat_s.unbind(0)
            c_loss = ce.sum(1).mean()  # CE summed over heads, as the Huber loss
            extra += [u_var.mean().sqrt(), u_mean.std(-1).mean(), near.mean()]
        else:
            c_loss = lap_huber(td, self.args.min_priority)  # sums heads: each head's gradient is independent of K
        if self.horizon > 1:
            extra += [torch.zeros_like(c_loss), torch.zeros_like(c_loss)]  # filled by train_segment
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
                self.agent.critic.td_ms.sqrt(),
                self.pred_s.std(-1).mean(),
                self.cached_twin_gap,
                *extra,
            ))
        )
        self.metrics_accumulator.add_(self.metrics)

    def _crit_step_5k(self, step_off: int, *, log_metrics: bool):
        c = self.agent.critic
        oc = self.critic_opt
        om = oc.offsets
        u = torch.rand(256, device=self.device)
        _sample_block_tree_kernel[(256,)](
            self.buffer.eff_priority, self.block_sums, u, self.last_scalar, self.crit_idx,
            N_BLK=self.n_blocks, BLK_SZ=256,
        )
        K = self.heads
        if self.hl:
            self._crit_step_hl(step_off, log_metrics=log_metrics)
            return
        _ens_critic_fwd_fused_kernel[(K, 16)](
            self.cached_sa_emb, self.crit_idx, self.cached_targets, self.cached_prior, c.td_ms,
            c.q0_w, c.q0_b, c.q1_w, c.q1_b, c.q2_w, c.q2_b, c.q3_w, c.q3_b,
            self.sa_s, self.p0_s, self.d0i_s, self.h0_s, self.in1_s,
            self.p1_s, self.h1_s, self.p2_s, self.h2_s,
            self.dpred_s, self.td_s, self.pred_s, self.tgt_s,
            1.0 / 256.0, float(self.args.min_priority), float(c.prior_coef),
            SA_DIM=self.sa_dim, SA_EMB_DIM=self.sa_emb_dim, BLOCK_B=16, NH=K, HAS_PRIOR=bool(c.prior_coef),
        )
        _critic_bwd_dx_fused_kernel[(K, 16)](
            c.q1_w, c.q2_w, c.q3_w,
            self.p0_s, self.d0i_s, self.h0_s, self.p1_s, self.h1_s, self.p2_s, self.h2_s, self.dpred_s,
            self.dp2_s, self.dp1_s, self.dp0_s, BLOCK_B=16,
        )
        _critic_dw_adam_fused_kernel[(K, 72)](
            self.sa_s, self.in1_s, self.h1_s, self.h2_s,
            self.dp0_s, self.dp1_s, self.dp2_s, self.dpred_s,
            oc.master, oc.shadow, oc.m, oc.v, oc.step_t,
            step_off, oc.lr, oc.beta1, oc.beta2, oc.eps,
            OFF_Q0W=om["q0_w"], OFF_Q0B=om["q0_b"],
            OFF_Q1W=om["q1_w"], OFF_Q1B=om["q1_b"],
            OFF_Q2W=om["q2_w"], OFF_Q2B=om["q2_b"],
            OFF_Q3W=om["q3_w"], OFF_Q3B=om["q3_b"],
            SA_DIM=self.sa_dim,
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

    def _crit_step_hl(self, step_off: int, *, log_metrics: bool):
        """_crit_step_5k with the HL-Gauss head (the LAP sample is drawn by the caller)."""
        c = self.agent.critic
        oc = self.critic_opt
        om = oc.offsets
        K, NB, BP = self.heads, c.hl_bins, self.hl_bp
        _ens_critic_fwd_hl_kernel[(K, 16)](
            self.cached_sa_emb, self.crit_idx, self.cached_targets, self.cached_prior, c.td_ms,
            c.q0_w, c.q0_b, c.q1_w, c.q1_b, c.q2_w, c.q2_b, c.q3_w, c.q3_b,
            self.sa_s, self.p0_s, self.d0i_s, self.h0_s, self.in1_s,
            self.p1_s, self.h1_s, self.p2_s, self.h2_s,
            self.dlog_s, self.td_s, self.pred_s, self.tgt_s, self.hl_stat_s,
            1.0 / 256.0, float(c.prior_coef),
            U_LO=c.hl_lo, U_HI=c.hl_hi, DU=c.hl_delta, SIGMA=c.hl_sigma, NB=NB, BP=BP,
            SA_DIM=self.sa_dim, SA_EMB_DIM=self.sa_emb_dim, BLOCK_B=16, NH=K, HAS_PRIOR=bool(c.prior_coef),
        )
        _critic_bwd_dx_hl_kernel[(K, 16)](
            c.q1_w, c.q2_w, c.q3_w,
            self.p0_s, self.d0i_s, self.h0_s, self.p1_s, self.h1_s, self.p2_s, self.h2_s, self.dlog_s,
            self.dp2_s, self.dp1_s, self.dp0_s, NB=NB, BP=BP, BLOCK_B=16,
        )
        _critic_dw_adam_hl_kernel[(K, 68 + 4 * (BP // 64))](
            self.sa_s, self.in1_s, self.h1_s, self.h2_s,
            self.dp0_s, self.dp1_s, self.dp2_s, self.dlog_s,
            oc.master, oc.shadow, oc.m, oc.v, oc.step_t,
            step_off, oc.lr, oc.beta1, oc.beta2, oc.eps,
            OFF_Q0W=om["q0_w"], OFF_Q0B=om["q0_b"],
            OFF_Q1W=om["q1_w"], OFF_Q1B=om["q1_b"],
            OFF_Q2W=om["q2_w"], OFF_Q2B=om["q2_b"],
            OFF_Q3W=om["q3_w"], OFF_Q3B=om["q3_b"],
            SA_DIM=self.sa_dim, NB=NB, BP=BP,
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

    def _ms_loss(self, master, rhead, idx):
        """H-step latent rollout + reward loss on sub-trajectories starting at buffer rows idx [256].
        z^0 = zs(s_t), z^h = zsa(z^(h-1), a_(t+h-1)) vs sg(zs(s'_(t+h-1))), r_hat_h = w_r' z^h + b_r vs the
        standardized r_(t+h-1). Mask m_h: rows t..t+h-1 lie in the start's rollout slot and t..t+h-2 neither
        terminated nor truncated (the target s'_(t+h-1) is the transition's own next state, valid at an end).
        Latent error is the per-dim MSE (v6's unit), so the unit-variance reward term has a commensurate weight."""
        bf = torch.bfloat16
        w = {name: master[off : off + shape.numel()].view(shape) for name, off, shape in self.enc_layout}

        def lin(x, name):
            return F.linear(x, w[f"{name}.weight"].to(bf), w[f"{name}.bias"].to(bf))

        def zs(x):
            return avg_l1_norm(lin(F.elu(lin(F.elu(lin(x, "zs1")), "zs2")), "zs3").float())

        def zsa(z, a):
            return lin(F.elu(lin(F.elu(lin(torch.cat((z.to(bf), a), -1), "zsa1")), "zsa2")), "zsa3").float()

        H, B = self.horizon, idx.shape[0]
        S, SA = self.s_dim, self.sa_dim
        rows, m = self._ms_rows(idx)
        oano = self.cached_oano
        acts = oano[rows, S:SA]
        target = zs(oano[rows, SA:].reshape(B * H, S)).view(B, H, -1).detach()
        z, preds = zs(oano[idx, :S]), []
        for h in range(H):
            z = zsa(z, acts[:, h])
            preds.append(z)
        pred = torch.stack(preds, 1)
        lat = (pred - target).square().mean(-1)
        rew = (pred @ rhead[:-1] + rhead[-1] - self.cached_rtilde[rows]).square()
        valid = m > 0
        lat, rew = torch.where(valid, lat, 0.0), torch.where(valid, rew, 0.0)
        loss = (lat + rew).sum() * (1.0 / (H * B))
        count = m.sum()
        return loss, (lat.sum() / count, rew.sum() / count, count * (1.0 / (H * B)))

    def _ms_rows(self, idx):
        """Rows t + h (h < H) of each start's env stream [B, H] and the validity mask m [B, H] (see _ms_loss)."""
        H, E = self.horizon, self.args.num_envs
        hs = torch.arange(H, device=idx.device)
        in_slot = (idx % self.buffer.batch_size // E)[:, None] + hs < self.args.num_steps
        # Out-of-slot steps read the start row instead: the next slot may be unwritten (uninitialized) memory.
        rows = torch.where(in_slot, idx[:, None] + hs * E, idx[:, None])
        cont = self.cached_cont[rows]
        alive = torch.cumprod(torch.cat((torch.ones_like(cont[:, :1]), cont[:, :-1]), 1), 1)
        return rows, in_slot.float() * alive

    def _ms_grad(self, master, rhead, idx):
        grads, aux = torch.func.grad(self._ms_loss, argnums=(0, 1), has_aux=True)(master, rhead, idx)
        return (*grads, *aux)

    def _enc_step_ms(self, step_off: int, *, log_loss: bool):
        """Fused H-step encoder step (4 launches, no host work): the Triton form of _ms_loss + Adam."""
        e = self.agent.encoder
        oe = self.encoder_opt
        om = oe.offsets
        H = self.horizon
        if log_loss:
            self.ms_acc.zero_()
        _ms_zs_fwd_kernel[(16 * (1 + H),)](
            self.cached_oano, self.enc_seg_idx, self.enc_cursor, self.cached_cont, self.cached_rtilde,
            e.zs1.weight, e.zs1.bias, e.zs2.weight, e.zs2.bias, e.zs3.weight, e.zs3.bias,
            self.obs_s, self.ep1_s, self.ms_h1_s, self.ep2_s, self.ms_h2_s, self.ep3_s, self.edinv_s, self.ezso_s,
            self.ms_zain_s, self.ms_zsn_s, self.ms_m_s, self.ms_rt_s,
            STEP_OFF=step_off - 1, S_DIM=self.s_dim, A_DIM=self.a_dim, OANO_DIM=self.oano_dim,
            ZSA_IN_DIM=self.zsa_in_dim, H=H, E=self.args.num_envs, T=self.args.num_steps,
            SLOT=self.buffer.batch_size, BLOCK_B=16,
        )
        _ms_zsa_fwd_kernel[(16,)](
            self.ms_zain_s, self.ms_zsn_s, self.ms_m_s, self.ms_rt_s, self.rhead,
            e.zsa1.weight, e.zsa1.bias, e.zsa2.weight, e.zsa2.bias, e.zsa3.weight, e.zsa3.bias,
            self.ms_zp1_s, self.ms_zh1_s, self.ms_zp2_s, self.ms_zh2_s, self.ms_pred_s, self.ms_dpred_s,
            self.ms_dr_s, self.ms_acc,
            LOG_LOSS=log_loss, A_DIM=self.a_dim, ZSA_IN_DIM=self.zsa_in_dim, H=H, BLOCK_B=16,
        )
        _ms_bwd_dx_kernel[(16,)](
            e.zsa3.weight, e.zsa2.weight, e.zsa1.weight, e.zs3.weight, e.zs2.weight,
            self.ms_zp2_s, self.ms_zh2_s, self.ms_zp1_s, self.ms_zh1_s,
            self.ep3_s, self.edinv_s, self.ezso_s, self.ep2_s, self.ms_h2_s, self.ep1_s, self.ms_h1_s,
            self.ms_dpred_s, self.ms_g_s, self.ms_dzp2_s, self.ms_dzp1_s, self.edp3_s, self.edp2_s, self.edp1_s,
            ZSA_IN_DIM=self.zsa_in_dim, H=H, BLOCK_B=16,
        )
        _ms_dw_adam_kernel[(89,)](
            self.obs_s, self.ms_h1_s, self.ms_h2_s, self.ms_zain_s, self.ms_zh1_s, self.ms_zh2_s,
            self.ms_pred_s, self.ms_dr_s,
            self.edp1_s, self.edp2_s, self.edp3_s, self.ms_dzp1_s, self.ms_dzp2_s, self.ms_g_s,
            oe.master, oe.shadow, oe.m, oe.v, self.rhead, self.rhead_shadow, self.rhead_m, self.rhead_v, oe.step_t,
            step_off, oe.lr, oe.beta1, oe.beta2, oe.eps,
            OFF_ZS1W=om["zs1.weight"], OFF_ZS1B=om["zs1.bias"],
            OFF_ZS2W=om["zs2.weight"], OFF_ZS2B=om["zs2.bias"],
            OFF_ZS3W=om["zs3.weight"], OFF_ZS3B=om["zs3.bias"],
            OFF_ZSA1W=om["zsa1.weight"], OFF_ZSA1B=om["zsa1.bias"],
            OFF_ZSA2W=om["zsa2.weight"], OFF_ZSA2B=om["zsa2.bias"],
            OFF_ZSA3W=om["zsa3.weight"], OFF_ZSA3B=om["zsa3.bias"],
            S_DIM=self.s_dim, ZSA_IN_DIM=self.zsa_in_dim, H=H,
        )
        if log_loss:
            count = self.ms_acc[2].clamp_min(1e-12)
            self.enc_loss_acc.add_(self.ms_acc[0] / count)
            self.rew_loss_acc.add_(self.ms_acc[1] / count)
            self.valid_acc.add_(self.ms_acc[2])

    def _enc_step_4k(self, step_off: int, *, log_loss: bool):
        if self.horizon > 1:
            self._enc_step_ms(step_off, log_loss=log_loss)
            return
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
        """Run `count` critic steps + `count` encoder steps inside ONE captured graph via internal stream fork/join."""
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
                    self._crit_step_5k(i + 1, log_metrics=(i == count - 1))
                self.critic_opt.advance_step(count)
                ev_join = torch.cuda.Event()
                ev_join.record(self.enc_stream)
                main_s.wait_event(ev_join)
            else:
                for i in range(count):
                    self._crit_step_5k(i + 1, log_metrics=(i == count - 1))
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
            self.agent.critic.td_ms,
            self.metrics,
            self.metrics_accumulator,
            self.enc_loss_acc,
        ]
        if self.horizon > 1:
            state += [self.rhead, self.rhead_shadow, self.rhead_m, self.rhead_v, self.rew_loss_acc, self.valid_acc]
        # Capture on private stream (with internal fork/join to self.enc_stream!)
        device = self.device
        opt_snaps = [o.snapshot_state() for o in (self.critic_opt, self.encoder_opt)]
        t_snaps = [t.detach().clone() for t in state]
        rng = torch.cuda.get_rng_state(device)
        caller = torch.cuda.current_stream(device)
        cap_s = torch.cuda.Stream(device=device)
        cap_s.wait_stream(caller)
        fns = [lambda: self._run_joint_steps(1), lambda: self._run_joint_steps(self.args.critic_graph_block_size)]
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
                for o, snap in zip((self.critic_opt, self.encoder_opt), opt_snaps):
                    o.restore_state(snap)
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
        self.joint_block_graph = PacedGraph(graphs[1]) if torch.version.hip else graphs[1]

    @torch.no_grad()
    def hard_update(self, *, refresh_policy: bool = False, refresh_norm: bool = False):
        self.critic_opt.copy_master_to_module(self.agent.critic_target)
        self.agent.critic_target.td_ms.copy_(self.agent.critic.td_ms)
        self.agent.fixed_encoder_target.load_state_dict(self.agent.fixed_encoder.state_dict())
        self.encoder_opt.copy_master_to_module(self.agent.fixed_encoder)
        self.min_target.copy_(self.running_min)
        self.max_target.copy_(self.running_max)
        self.target_version += 1
        self.refresh_feature_cache(refresh_policy=refresh_policy, refresh_norm=refresh_norm)

    def train_segment(self, num_steps: int, *, refresh_policy: bool = True, refresh_norm: bool = True):
        if self.updates > 0 and self.sampled_examples >= self.next_target_update:
            self.hard_update(refresh_policy=refresh_policy, refresh_norm=refresh_norm)
            self.next_target_update += self.args.target_update_samples
        else:
            self.refresh_feature_cache(refresh_policy=refresh_policy, refresh_norm=refresh_norm)
        _recompute_block_sums_kernel[(self.n_blocks,)](self.buffer.eff_priority, self.block_sums, BLOCK=256)
        if self.joint_single_graph is None:
            self.capture()
        self.metrics_accumulator.zero_()
        self.enc_loss_acc.zero_()
        if self.horizon > 1:
            self.rew_loss_acc.zero_()
            self.valid_acc.zero_()
        logged_samples = 0
        remaining = num_steps
        block = self.args.critic_graph_block_size
        need_enc_snapshot = True

        while remaining > 0:
            if self.updates > 0 and self.sampled_examples >= self.next_target_update:
                self.hard_update(refresh_policy=False, refresh_norm=False)
                self.next_target_update += self.args.target_update_samples
                # Re-sync exact block_sums once per 256-step segment to prevent FP32 delta drift!
                _recompute_block_sums_kernel[(self.n_blocks,)](self.buffer.eff_priority, self.block_sums, BLOCK=256)
                need_enc_snapshot = True
            if need_enc_snapshot:
                self._prepare_enc_segment()
                need_enc_snapshot = False
            until_target = (self.next_target_update - self.sampled_examples) // self.args.critic_batch_size
            if until_target < 1:
                raise ValueError("target cadence counters must point to a future full critic update")
            count = block if min(remaining, until_target) >= block else 1
            if count > 1:
                self.joint_block_graph.replay()
            else:
                self.joint_single_graph.replay()
            logged_samples += 1
            remaining -= count
            self.updates += count
            self.sampled_examples += count * self.args.critic_batch_size

        out = self.metrics_accumulator / float(max(1, logged_samples))
        out[0] = self.enc_loss_acc / float(max(1, logged_samples))
        if self.horizon > 1:
            out[-2] = self.rew_loss_acc / float(max(1, logged_samples))
            out[-1] = self.valid_acc / float(max(1, logged_samples))
        return out


# =============================================================================
# ACTOR TRAINER: fast_v6's graphed Fisher/CG/KL engine, pathwise on Qbar = mean over K heads
# (draw-chunked so draws x K stays within head_draw_budget)
# =============================================================================
class FastEnsActorV1:
    def __init__(self, agent: FastAgent, args: Args, device):
        self.agent, self.args, self.device = agent, args, device
        self.parameters = tuple(agent.actor.parameters())
        self.size = sum(p.numel() for p in self.parameters)
        self.N0 = args.batch_size  # mean rows [0, N0); indexed rows [N0, 2 N0)
        self.indexed = bool(args.indexed)
        self.N = (2 if self.indexed else 1) * self.N0
        self.C = args.fisher_chunks
        self.M = self.N0 // self.C  # state chunks: both row halves share stem/trunk/zs
        self.d = agent.action_dim
        self.s_dim = agent.state_dim
        self.w = args.actor_width
        self.zs_dim = args.zs_dim
        self.q_dtype = torch.float16 if args.actor_q_dtype == "fp16" else torch.bfloat16

        self.observations = torch.empty(self.N, self.s_dim, device=device, dtype=torch.float32)
        self.critic_observations = torch.empty_like(self.observations)
        self.native_actions = torch.empty(self.N, self.d, device=device, dtype=torch.float32)
        self.old_logprobs = torch.empty(self.N, device=device, dtype=torch.float32)
        self.actor_zs = torch.empty(self.N, self.zs_dim, device=device, dtype=torch.float32)
        K, iw = args.ensemble_heads, args.index_width
        self.state_z = torch.zeros(self.N, K, device=device)
        self.row_weights = torch.full((self.N, K), 1.0 / K, device=device)
        self.index_generator = torch.Generator(device=device).manual_seed(args.seed + 3)
        self.c_cal = 1.0
        n0 = self.N0
        self.index_basis = (
            torch.empty(n0, self.w + self.zs_dim, device=device),  # joint
            torch.empty(n0, K, device=device),  # z
            torch.empty(n0, iw, device=device),  # even
            torch.empty(n0, iw, device=device),  # mask_sum
            torch.empty(n0, iw, device=device),  # mask_diff
            torch.empty(iw, self.w, device=device),  # index.x.weight[:, :w] at the basis
            torch.empty(2 * self.d * K, iw, device=device),  # index.out.weight at the basis
        )

        self.base_weights = tuple(p.detach().clone() for p in self.parameters)
        self.stem_w_f32 = torch.empty(self.w, self.w, device=device, dtype=torch.float32)
        self.stem_w_f16 = torch.empty(self.w, self.w, device=device, dtype=torch.float16)
        self.w3_f32 = torch.empty(2 * self.d, self.w, device=device, dtype=torch.float32)
        self.rollback_weights = tuple(p.detach().clone() for p in self.parameters)
        self.behavior_weights = tuple(p.detach().clone() for p in self.parameters)
        self.snapshot_parameters = tuple(agent.actor_encoder.parameters())
        self.rollback_snapshot = tuple(p.detach().clone() for p in self.snapshot_parameters)
        self.snapshot_version, self.zs_report, self.distill_cg_residual = 0, {}, None
        self._last_distill_tau = 0.0
        self._tau_up_cooldown = 0
        self.last_report, self.burst_number = {}, 0
        self.metrics_history = torch.zeros(1, 4, device=device, dtype=torch.float64)
        self.gradient_sum = torch.zeros(self.size, device=device, dtype=torch.float64)
        self.validation_generator = torch.Generator(device=device)

        C, M = self.C, self.M
        self.obs_c = torch.empty(C, M, self.s_dim, device=device, dtype=torch.float16)
        self.joint_c = torch.empty(C, M, self.w + self.zs_dim, device=device, dtype=torch.float16)
        self.stem_jac_c = torch.empty(C, M, self.w, device=device, dtype=torch.float16)
        self.obs_f32_c = torch.empty(C, M, self.s_dim, device=device, dtype=torch.float32)
        self.joint_f32_c = torch.empty(C, M, self.w + self.zs_dim, device=device, dtype=torch.float32)
        self.hidden_f32_c = torch.empty(C, M, self.w, device=device, dtype=torch.float32)
        self.stem_jac_f32_c = torch.empty(C, M, self.w, device=device, dtype=torch.float32)
        self.trunk_jac_f32 = torch.empty(self.N0, self.w, device=device, dtype=torch.float32)
        self.xx_f32 = torch.empty(self.N, self.d, device=device, dtype=torch.float32)
        self.yy_f32 = torch.empty(self.N, self.d, device=device, dtype=torch.float32)
        self.xy_f32 = torch.empty(self.N, self.d, device=device, dtype=torch.float32)
        self.basis_alpha = torch.empty(self.N, self.d, device=device, dtype=torch.float64)
        self.basis_beta = torch.empty(self.N, self.d, device=device, dtype=torch.float64)

        self.cg_x = torch.zeros(self.size, device=device, dtype=torch.float64)
        self.cg_r = torch.zeros_like(self.cg_x)
        self.cg_p = torch.zeros_like(self.cg_x)
        self.cg_rs = torch.zeros((), device=device, dtype=torch.float64)
        self.cg_init = torch.zeros_like(self.cg_rs)
        self.cg_active = torch.zeros((), device=device, dtype=torch.bool)
        self.cg_failed = torch.zeros_like(self.cg_active)
        self.cg_count = torch.zeros((), device=device, dtype=torch.long)
        self.probe_vector = torch.zeros_like(self.cg_x)
        self.probe_result = torch.zeros_like(self.cg_x)

        self._kl_old_a = torch.empty(self.N, self.d, device=device, dtype=torch.float64)
        self._kl_old_b = torch.empty(self.N, self.d, device=device, dtype=torch.float64)
        self._kl_old_const = torch.empty(self.N, self.d, device=device, dtype=torch.float64)
        self._kl_old_pa = torch.empty(self.N, self.d, device=device, dtype=torch.float64)
        self._kl_old_pb = torch.empty(self.N, self.d, device=device, dtype=torch.float64)

        self._ls_dir = torch.zeros(self.size, device=device, dtype=torch.float32)
        self._ls_lo = torch.zeros((), device=device, dtype=torch.float64)
        self._ls_hi = torch.zeros((), device=device, dtype=torch.float64)
        self._ls_limit = torch.zeros((), device=device, dtype=torch.float64)
        self._ls_scale_buf = torch.zeros((), device=device, dtype=torch.float64)
        self._ls_kl_out = torch.zeros((), device=device, dtype=torch.float64)
        self._cur_kl_out = torch.zeros((), device=device, dtype=torch.float64)

        self._pre_zsa1 = None
        self._pre_q0_s = None
        self._pre_q1_zs = None

        self.policy_statistics = graph_compile(agent.policy) if args.compile else agent.policy  # (obs, zs, z)
        damp = float(args.actor_fisher_damping)
        tol_sq = float(args.actor_cg_tolerance) ** 2

        def compiled_cg_step(x, r, p, rs, init, act, fail, cnt):
            fv = _indexed_fv_fp16_scaled(
                self.w3_f32, self.stem_w_f16, self.obs_c, self.joint_c, self.hidden_f32_c,
                self.stem_jac_c, self.trunk_jac_f32, self.xx_f32, self.yy_f32, self.xy_f32,
                self.index_basis, p, self.base_weights, self.indexed,
            )
            prod = fv + damp * p
            curv = p @ prod
            valid = torch.isfinite(curv) & (curv > 0)
            run = act & valid
            step = torch.where(run, rs / torch.where(run, curv, torch.ones_like(curv)), torch.zeros_like(curv))
            nx = x + torch.where(run, step * p, torch.zeros_like(p))
            nr = r - torch.where(run, step * prod, torch.zeros_like(prod))
            nrs = nr @ nr
            cont = run & (nrs > tol_sq * init)
            np_ = torch.where(cont, nr + (nrs / rs.clamp_min(1e-300)) * p, torch.zeros_like(p))
            return nx, nr, np_, nrs, cont, fail | (act & ~valid), cnt + act.long()

        def exact_fv(vec):
            return _indexed_fv_fp32_exact(
                self.w3_f32, self.stem_w_f32, self.obs_f32_c, self.joint_f32_c, self.hidden_f32_c,
                self.stem_jac_f32_c, self.trunk_jac_f32, self.xx_f32, self.yy_f32, self.xy_f32,
                self.index_basis, vec, self.base_weights, self.indexed,
            )

        def eval_kl_from_flat_delta(delta_f32, scale_scalar):
            parts = split_actor(delta_f32, self.parameters)
            sc = scale_scalar.float()
            weights = tuple(base + sc * d_p for base, d_p in zip(self.rollback_weights, parts))
            logits = indexed_logits(weights, self.observations, self.actor_zs, self.state_z, self.N0)
            alpha, beta = beta_shapes(logits, self.agent.actor.beta_head)
            a, b = alpha.double(), beta.double()
            log_norm = torch.lgamma(a) + torch.lgamma(b) - torch.lgamma(a + b)
            kl = log_norm - self._kl_old_const + (self._kl_old_a - a) * self._kl_old_pa + (self._kl_old_b - b) * self._kl_old_pb
            return kl.sum(-1).mean()

        def gpu_bisect_step(lo, hi, limit, delta_f32):
            mid = 0.5 * (lo + hi)
            measured = eval_kl_from_flat_delta(delta_f32, mid)
            ok = torch.isfinite(measured) & (measured <= limit)
            return torch.where(ok, mid, lo), torch.where(ok, hi, mid)

        def eval_current_policy_kl():
            alpha, beta = self.agent.policy(self.observations, self.actor_zs, self.state_z)
            a, b = alpha.double(), beta.double()
            log_norm = torch.lgamma(a) + torch.lgamma(b) - torch.lgamma(a + b)
            kl = log_norm - self._kl_old_const + (self._kl_old_a - a) * self._kl_old_pa + (self._kl_old_b - b) * self._kl_old_pb
            return kl.sum(-1).mean()

        q_dt = self.q_dtype
        self.heads = agent.critic.q0_w.shape[0]

        def fast_qbar(actions_k, zsa1_b, q0_s, q1_zs):
            """Qbar = mean over K heads [D, N]; the zero-sum prior cancels exactly in the head mean."""
            return eval_heads_from_terms(
                agent.fixed_encoder, agent.critic, actions_k, zsa1_b, q0_s, q1_zs,
                state_dim=self.s_dim, zs_dim=self.zs_dim, dtype=q_dt,
            ).mean(-1)

        def fast_head_sums(actions_k, states, zsa1_b, q0_s, q1_zs):
            """Per-head Q_k + prior summed over the D draws: [N, K] fp64."""
            q = eval_heads_from_terms(
                agent.fixed_encoder, agent.critic, actions_k, zsa1_b, q0_s, q1_zs,
                state_dim=self.s_dim, zs_dim=self.zs_dim, dtype=q_dt,
            )
            critic = agent.critic
            if critic.prior_coef:
                q = q + critic.prior_scale() * critic.prior(states.float(), actions_k.float())
            return q.double().sum(0)

        def fast_qw(actions_k, states, weights, zsa1_b, q0_s, q1_zs):
            """Per-row weighted sum_k w_k (Q_k + prior_k) [D, 2N]: Qbar on the mean rows (the zero-sum prior
            cancels under uniform weights), Q_z^cal on the indexed rows."""
            q = eval_heads_from_terms(
                agent.fixed_encoder, agent.critic, actions_k, zsa1_b, q0_s, q1_zs,
                state_dim=self.s_dim, zs_dim=self.zs_dim, dtype=q_dt,
            )
            critic = agent.critic
            if critic.prior_coef:
                q = q + critic.prior_scale() * critic.prior(states, actions_k.float())
            return (q * weights).sum(-1)

        self.q_head_fn = graph_compile(fast_head_sums) if args.compile else fast_head_sums
        total_draws = args.actor_gradient_passes * args.pathwise_samples
        # 2N rows per differentiated chunk: halve the draw budget to keep the activation footprint.
        budget = max(self.heads, args.head_draw_budget // 2) if self.indexed else args.head_draw_budget
        self.grad_chunk = draws_per_chunk(total_draws, self.heads, budget)
        self.val_chunk = draws_per_chunk(args.actor_validation_samples, self.heads, 2 * args.head_draw_budget)
        self.diag_chunk = draws_per_chunk(args.baseline_samples, self.heads, 2 * args.head_draw_budget)

        self.compiled_cg_step = graph_compile(compiled_cg_step) if args.compile else compiled_cg_step
        self.exact_fv_fn = graph_compile(exact_fv) if args.compile else exact_fv
        self.eval_kl_delta_fn = graph_compile(eval_kl_from_flat_delta) if args.compile else eval_kl_from_flat_delta
        self.gpu_bisect_step_fn = graph_compile(gpu_bisect_step) if args.compile else gpu_bisect_step
        self.eval_cur_kl_fn = graph_compile(eval_current_policy_kl) if args.compile else eval_current_policy_kl
        # One compiled instance per call-site shape (dynamic=False specializes on the draw count).
        self.q_grad_fn = graph_compile(fast_qw) if args.compile else fast_qw
        self.q_val_fn = graph_compile(fast_qbar) if args.compile else fast_qbar
        self.q_diag_fn = graph_compile(fast_qbar) if args.compile else fast_qbar
        self.graphs = None
        self._ref_values, self._ref_key = None, None

    @torch.no_grad()
    def _set_kl_reference(self, old_alpha, old_beta):
        a, b = old_alpha.double(), old_beta.double()
        tot = a + b
        psi_tot = torch.digamma(tot)
        self._kl_old_a.copy_(a)
        self._kl_old_b.copy_(b)
        self._kl_old_const.copy_(torch.lgamma(a) + torch.lgamma(b) - torch.lgamma(tot))
        self._kl_old_pa.copy_(torch.digamma(a) - psi_tot)
        self._kl_old_pb.copy_(torch.digamma(b) - psi_tot)

    @torch.no_grad()
    def load_rollout(self, observations, native_actions, old_logprobs, critic_observations=None):
        self.observations.copy_(observations)
        self.critic_observations.copy_(observations if critic_observations is None else critic_observations)
        self.native_actions.copy_(native_actions)
        self.old_logprobs.copy_(old_logprobs)
        self.gradient_sum.zero_()
        self.metrics_history.zero_()
        self.obs_f32_c.copy_(self.observations[: self.N0].view(self.C, self.M, self.s_dim))
        self.obs_c.copy_(self.obs_f32_c.half())
        self._load_basis(need_fp32_basis=True)

    @torch.no_grad()
    def _load_basis(self, *, need_fp32_basis: bool = True):
        self.actor_zs.copy_(self.agent.actor_encoder.zs(self.observations))
        self._load_fisher_basis(need_fp32_basis=need_fp32_basis)

    @torch.no_grad()
    def _load_fisher_basis(self, *, need_fp32_basis: bool = True):
        actor = self.agent.actor
        for s32, p in zip(self.base_weights, self.parameters):
            s32.copy_(p)
        self.stem_w_f32.copy_(self.base_weights[2][:, : self.w])
        self.stem_w_f16.copy_(self.stem_w_f32.half())
        self.w3_f32.copy_(self.base_weights[4])

        obs = self.observations
        stem = actor.stem(obs)
        joint = torch.cat((stem, self.actor_zs), -1)
        hidden = actor.trunk(joint)
        logits = actor.head(hidden)
        n0, index = self.N0, actor.index
        if self.indexed:
            joint_i, z_i = joint[n0:], self.state_z[n0:]
            hx, u = index.x(joint_i), index.z(z_i)
            plus, minus = ((hx + u) > 0).float(), ((hx - u) > 0).float()
            b_joint, b_z, b_even, b_sum, b_diff, b_wx, b_out = self.index_basis
            b_joint.copy_(joint_i)
            b_z.copy_(z_i)
            b_even.copy_(0.5 * (F.relu(hx + u) + F.relu(hx - u)))
            b_sum.copy_(0.5 * (plus + minus))
            b_diff.copy_(0.5 * (plus - minus))
            b_wx.copy_(self.base_weights[6][:, : self.w])
            b_out.copy_(self.base_weights[9])
            logits = torch.cat((logits[:n0], logits[n0:] + index(joint_i, z_i)))
        alpha, beta = beta_shapes(logits, actor.beta_head)
        a64, b64 = alpha.double(), beta.double()
        self.basis_alpha.copy_(a64)
        self.basis_beta.copy_(b64)

        common = -torch.polygamma(1, a64 + b64)
        aa = torch.polygamma(1, a64) + common
        bb = torch.polygamma(1, b64) + common
        xx, yy, xy = _logit_metric(logits, actor.beta_head, aa, bb, common)

        C, M = self.C, self.M
        stem, hidden, joint = stem[:n0], hidden[:n0], joint[:n0]  # identical in both row halves
        sjac = 1.0 - stem.square()
        tjac = 1.0 - hidden.square()
        self.hidden_f32_c.copy_(hidden.view(C, M, self.w))
        self.trunk_jac_f32.copy_(tjac)
        self.xx_f32.copy_(xx.float())
        self.yy_f32.copy_(yy.float())
        self.xy_f32.copy_(xy.float())
        self.joint_c.copy_(joint.view(C, M, self.w + self.zs_dim).half())
        self.stem_jac_c.copy_(sjac.view(C, M, self.w).half())
        if need_fp32_basis:
            self.joint_f32_c.copy_(joint.view(C, M, self.w + self.zs_dim))
            self.stem_jac_f32_c.copy_(sjac.view(C, M, self.w))

    @torch.no_grad()
    def _kl_descent(self, old_alpha, old_beta):
        a, b = old_alpha.double(), old_beta.double()
        alpha, beta = self.basis_alpha, self.basis_beta
        old_total, total = torch.digamma(a + b), torch.digamma(alpha + beta)
        rows = float(self.N)
        ga = -(torch.digamma(alpha) - total - torch.digamma(a) + old_total) / rows
        gb = -(torch.digamma(beta) - total - torch.digamma(b) + old_total) / rows
        actor = self.agent.actor
        with torch.enable_grad():
            logits = actor(self.observations, self.actor_zs, self.state_z)
            ca, cb = beta_shapes(logits, actor.beta_head)
            grads = torch.autograd.grad((ca, cb), self.parameters, (ga.float(), gb.float()))
        return flat_actor(grads).double()

    def _cg_block_step(self):
        for _ in range(self.args.actor_cg_block_size):
            nx, nr, np_, nrs, cont, fail, cnt = self.compiled_cg_step(
                self.cg_x, self.cg_r, self.cg_p, self.cg_rs, self.cg_init,
                self.cg_active, self.cg_failed, self.cg_count,
            )
            self.cg_x.copy_(nx)
            self.cg_r.copy_(nr)
            self.cg_p.copy_(np_)
            self.cg_rs.copy_(nrs)
            self.cg_active.copy_(cont)
            self.cg_failed.copy_(fail)
            self.cg_count.copy_(cnt)

    @torch.no_grad()
    def _probe_step(self):
        self.probe_result.copy_(self.exact_fv_fn(self.probe_vector))

    @torch.no_grad()
    def _bisect_8_step(self):
        for _ in range(self.args.actor_kl_refinements):
            nlo, nhi = self.gpu_bisect_step_fn(self._ls_lo, self._ls_hi, self._ls_limit, self._ls_dir)
            self._ls_lo.copy_(nlo)
            self._ls_hi.copy_(nhi)

    @torch.no_grad()
    def _kl_probe_step(self):
        self._ls_kl_out.copy_(self.eval_kl_delta_fn(self._ls_dir, self._ls_scale_buf))

    @torch.no_grad()
    def _cur_kl_step(self):
        self._cur_kl_out.copy_(self.eval_cur_kl_fn())

    def capture(self):
        graphs = capture_steps(
            [self._cg_block_step, self._probe_step, self._bisect_8_step, self._kl_probe_step, self._cur_kl_step],
            optimizers=[],
            state_tensors=[
                self.cg_x, self.cg_r, self.cg_p, self.cg_rs, self.cg_init,
                self.cg_active, self.cg_failed, self.cg_count,
                self.probe_vector, self.probe_result,
                self._ls_dir, self._ls_lo, self._ls_hi, self._ls_limit,
                self._ls_scale_buf, self._ls_kl_out, self._cur_kl_out,
            ],
        )
        # Note: kl_probe & cur_kl are single-shot sync calls -> no PacedGraph needed on [3],[4] (zero overhead!)
        if torch.version.hip:
            self.graphs = [PacedGraph(graphs[0]), PacedGraph(graphs[1]), PacedGraph(graphs[2]), graphs[3], graphs[4]]
        else:
            self.graphs = graphs

    @torch.no_grad()
    def solve(self, gradient, iterations=None, *, compute_probe: bool = True):
        iters = self.args.actor_cg_iterations if iterations is None else iterations
        blk = self.args.actor_cg_block_size
        n_blocks = max(1, (iters + blk - 1) // blk)
        self.cg_x.zero_()
        self.cg_r.copy_(gradient)
        self.cg_p.copy_(gradient)
        self.cg_init.copy_(gradient @ gradient)
        self.cg_rs.copy_(self.cg_init)
        self.cg_active.copy_(self.cg_init > 0)
        self.cg_failed.zero_()
        self.cg_count.zero_()
        for _ in range(n_blocks):
            self.graphs[0].replay()
        if not compute_probe:
            return self.cg_x, None, None
        self.probe_vector.copy_(self.cg_x)
        self.graphs[1].replay()
        true_residual = gradient - (self.probe_result + self.args.actor_fisher_damping * self.cg_x)
        relative = true_residual.norm() / gradient.norm().clamp_min(1e-300)
        return self.cg_x, self.probe_result, relative

    @torch.no_grad()
    def _set_candidate(self, direction, scale):
        parts = split_actor(direction, self.parameters)
        for parameter, base, tangent in zip(self.parameters, self.rollback_weights, parts):
            parameter.copy_(base + scale * tangent.to(parameter.dtype))

    @torch.no_grad()
    def _restore_actor(self):
        for parameter, saved in zip(self.parameters, self.rollback_weights):
            parameter.copy_(saved)

    @torch.no_grad()
    def _restore_snapshot(self):
        for parameter, saved in zip(self.snapshot_parameters, self.rollback_snapshot):
            parameter.copy_(saved)
        self._load_basis(need_fp32_basis=True)

    @torch.no_grad()
    def _restore_behavior(self):
        for parameter, saved in zip(self.parameters, self.behavior_weights):
            parameter.copy_(saved)
        self._restore_snapshot()

    def _policy(self):
        return self.policy_statistics(self.observations, self.actor_zs, self.state_z)

    @torch.no_grad()
    def _current_kl(self) -> float:
        if self.graphs is not None:
            self.graphs[4].replay()
            return float(self._cur_kl_out.item())
        return float(self.eval_cur_kl_fn().item())

    @torch.no_grad()
    def _candidate_kl(self, scale: float) -> float:
        # Caller must have already copied direction into self._ls_dir!
        self._ls_scale_buf.fill_(scale)
        self.graphs[3].replay()
        return float(self._ls_kl_out.item())

    @torch.no_grad()
    def _distill_switch(self, old_alpha, old_beta, limit):
        for saved, parameter in zip(self.rollback_snapshot, self.snapshot_parameters):
            saved.copy_(parameter)
        distill_limit = min(limit, self.args.zs_distill_budget) if self.args.zs_distill_budget > 0.0 else limit
        all_taus = (1.0, 0.5, 0.25, 0.125, 0.0625) if self.args.zs_polyak_taus else (1.0,)
        probed_up = False
        if self.args.zs_smart_tau_start and self._last_distill_tau > 0.0:
            if self._tau_up_cooldown > 0 or self._last_distill_tau >= 1.0:
                start_tau = self._last_distill_tau
                self._tau_up_cooldown = max(0, self._tau_up_cooldown - 1)
            else:
                start_tau = min(1.0, 2.0 * self._last_distill_tau)
                probed_up = start_tau > self._last_distill_tau + 1e-9
            taus = tuple(t for t in all_taus if t <= start_tau + 1e-9) or all_taus
        else:
            taus = all_taus
        first_before = math.nan
        last_after = math.nan
        for tau in taus:
            for parameter, saved in zip(self.parameters, self.behavior_weights):
                parameter.copy_(saved)
            for parameter, old_p, new_p in zip(
                self.snapshot_parameters, self.rollback_snapshot, self.agent.fixed_encoder.parameters()
            ):
                if tau == 1.0:
                    parameter.copy_(new_p)
                else:
                    parameter.copy_(old_p).lerp_(new_p, tau)
            self._load_basis(need_fp32_basis=False)
            before = current = self._current_kl()
            if math.isnan(first_before):
                first_before = before
            last_after = before
            if not math.isfinite(before) or before > self.args.zs_distill_max_kl:
                continue
            steps, self.distill_cg_residual = 0, None
            for step_i in range(self.args.zs_distill_steps):
                if current <= distill_limit * 0.25:
                    break
                for saved, parameter in zip(self.rollback_weights, self.parameters):
                    saved.copy_(parameter)
                if step_i > 0:
                    self._load_fisher_basis(need_fp32_basis=False)
                direction, _, _ = self.solve(
                    self._kl_descent(old_alpha, old_beta),
                    self.args.zs_distill_cg_iterations,
                    compute_probe=False,
                )
                self._ls_dir.copy_(direction.float())
                scale, improved = 1.0, False
                for _ in range(self.args.actor_kl_backtracks):
                    measured = self._candidate_kl(scale)
                    if math.isfinite(measured) and measured < current:
                        self._set_candidate(direction, scale)
                        current, improved = measured, True
                        break
                    scale *= 0.5
                if not improved:
                    self._restore_actor()
                    break
                steps += 1
            last_after = current
            if math.isfinite(current) and current <= distill_limit:
                self._load_fisher_basis(need_fp32_basis=True)
                if probed_up and tau <= self._last_distill_tau + 1e-9:
                    self._tau_up_cooldown = max(0, self.args.zs_tau_probe_cooldown - 1)
                elif current < 0.35 * distill_limit or tau < self._last_distill_tau - 1e-9:
                    self._tau_up_cooldown = 0
                self._last_distill_tau = float(tau)
                return first_before, current, steps, True
        self._restore_behavior()
        self._last_distill_tau = 0.0
        self._tau_up_cooldown = 0
        return first_before, last_after, 0, False

    def _compute_actor_gradient(self):
        args = self.args
        zsa1_b, q0_s, q1_zs = self._pre_zsa1, self._pre_q0_s, self._pre_q1_zs
        alpha, beta = self.agent.policy(self.observations, self.actor_zs, self.state_z)
        a_leaf = alpha.detach().requires_grad_(True)
        b_leaf = beta.detach().requires_grad_(True)
        dist = Beta(a_leaf, b_leaf, validate_args=False)
        total_draws = args.actor_gradient_passes * args.pathwise_samples
        chunk = self.grad_chunk
        if chunk == total_draws:
            native = dist.rsample((chunk,)).clamp(1e-6, 1.0 - 1e-6)
            q = self.q_grad_fn(2.0 * native - 1.0, self.critic_observations, self.row_weights, zsa1_b, q0_s, q1_zs)
            ga, gb = torch.autograd.grad(q.mean(), (a_leaf, b_leaf))
            grad = flat_actor(torch.autograd.grad((alpha, beta), self.parameters, (ga, gb)))
        else:
            da_acc = torch.zeros_like(alpha, dtype=torch.float64)
            db_acc = torch.zeros_like(beta, dtype=torch.float64)
            n_chunks = total_draws // chunk
            inv_chunks = 1.0 / float(n_chunks)
            for _ in range(n_chunks):
                native = dist.rsample((chunk,)).clamp(1e-6, 1.0 - 1e-6)
                q = self.q_grad_fn(2.0 * native - 1.0, self.critic_observations, self.row_weights, zsa1_b, q0_s, q1_zs)
                ga, gb = torch.autograd.grad(q.mean(), (a_leaf, b_leaf))
                da_acc.add_(ga.double(), alpha=inv_chunks)
                db_acc.add_(gb.double(), alpha=inv_chunks)
            grad = flat_actor(torch.autograd.grad((alpha, beta), self.parameters, (da_acc.float(), db_acc.float())))
        self.gradient_sum.copy_(grad.double())

    @torch.no_grad()
    def draw_values(self, terms, alpha, beta, seed):
        """Qbar at the validation draw stream (count, N) fp64: the same seed gives the same draws for any law."""
        count = self.args.actor_validation_samples
        zsa1_b, q0_s, q1_zs = terms
        self.validation_generator.manual_seed(seed)
        concentration = torch.stack((alpha, beta), -1)[None].expand(count, -1, -1, -1)
        native = torch._sample_dirichlet(concentration, generator=self.validation_generator)[..., 0]
        actions = 2.0 * native.clamp(1e-6, 1.0 - 1e-6) - 1.0
        c = self.val_chunk
        return torch.cat([self.q_val_fn(actions[i : i + c], zsa1_b, q0_s, q1_zs).double() for i in range(0, count, c)], 0)

    @torch.no_grad()
    def head_draw_means(self, states, terms, alpha, beta, seed):
        """draw_values with the head axis kept: per-state, per-head mean of Q_k + prior over the validation
        draw stream [N, K] fp64 (same seed, same draws as draw_values; their head mean is Qbar's)."""
        count = self.args.actor_validation_samples
        zsa1_b, q0_s, q1_zs = terms
        self.validation_generator.manual_seed(seed)
        concentration = torch.stack((alpha, beta), -1)[None].expand(count, -1, -1, -1)
        native = torch._sample_dirichlet(concentration, generator=self.validation_generator)[..., 0]
        actions = 2.0 * native.clamp(1e-6, 1.0 - 1e-6) - 1.0
        c = self.val_chunk
        total = sum(self.q_head_fn(actions[i : i + c], states, zsa1_b, q0_s, q1_zs) for i in range(0, count, c))
        return total / count

    @torch.no_grad()
    def paired_gains(self, states, reference, candidates, seed):
        """Mean paired Qbar gain of each candidate law over `reference` on `states`, all at the same draws
        (the step-time expected_q_gain seed), under the current critic and fixed encoder, plus sigma_Delta:
        the RMS over states of the unbiased across-head std of the LAST candidate's per-head gain."""
        terms = self.state_terms(states)
        ref = self.head_draw_means(states, terms, *reference, seed)
        deltas = [self.head_draw_means(states, terms, *candidate, seed) - ref for candidate in candidates]
        sigma_delta = deltas[-1].var(-1, unbiased=True).mean().sqrt()
        return torch.stack([d.mean() for d in deltas]), sigma_delta

    @torch.no_grad()
    def state_terms(self, states):
        _, zsa1_b, q0_s, q1_zs = precompute_ensemble_state_terms(
            self.agent.fixed_encoder, self.agent.critic, states, dtype=self.q_dtype
        )
        return zsa1_b, q0_s, q1_zs

    @torch.no_grad()
    def expected_q_gain(self, reference_alpha, reference_beta, candidate_alpha, candidate_beta, seed):
        count, n = self.args.actor_validation_samples, self.N0
        terms = self._mean_terms
        reference_alpha, reference_beta, candidate_alpha, candidate_beta = (
            x[:n] for x in (reference_alpha, reference_beta, candidate_alpha, candidate_beta)
        )
        # The reference law, seed and critic are fixed within one train_rollout: evaluate its draws once.
        if self._ref_values is None or self._ref_key != seed:
            self._ref_values, self._ref_key = self.draw_values(terms, reference_alpha, reference_beta, seed), seed
        paired = self.draw_values(terms, candidate_alpha, candidate_beta, seed) - self._ref_values
        return paired.mean(), (paired.var(0, unbiased=True).sum() / count).sqrt() / n

    @torch.no_grad()
    def predicted_head_gains(self, reference, candidate, seed):
        """Step-time per-state, per-head gain [N0, K] of `candidate` over `reference` (mean-head laws on the
        mean rows) under the current critic, at the expected_q_gain draws of `seed`."""
        states, terms = self.critic_observations[: self.N0], self._mean_terms
        return self.head_draw_means(states, terms, *candidate, seed) - self.head_draw_means(states, terms, *reference, seed)

    def predicted_head_gains_many(self, reference, candidates, seed):
        """predicted_head_gains for several candidates sharing one reference evaluation."""
        states, terms = self.critic_observations[: self.N0], self._mean_terms
        ref = self.head_draw_means(states, terms, *reference, seed)
        return [self.head_draw_means(states, terms, *candidate, seed) - ref for candidate in candidates]

    def train_rollout(self, observations, native_actions, old_logprobs, *, critic_observations=None,
                      old_alpha=None, old_beta=None, **kwargs):
        """qsd_opt_v3's rows: duplicate the N states into mean rows (z = 0, weights 1/K) and indexed rows with a
        fresh z per row (weights w(z, c_cal)). Every row anchors at its own pre-step policy (the passed behavior
        statistics are ignored: the behavior rows carried the rollout's per-env z)."""
        if not self.indexed:  # ens_v3: the N rollout rows, anchored at the behavior (= mean-head) statistics
            return self._train_rows(
                observations, native_actions, old_logprobs, critic_observations=critic_observations,
                old_alpha=old_alpha, old_beta=old_beta, **kwargs,
            )
        n, heads, agent = self.N0, self.heads, self.agent
        with torch.no_grad():
            z = sample_centered_gaussian_z((n,), heads, device=self.state_z.device, generator=self.index_generator)
            self.state_z[:n].zero_()
            self.state_z[n:].copy_(z)
            self.row_weights[:n].fill_(1.0 / heads)
            self.row_weights[n:].copy_(continuous_span_weights(z, self.c_cal))
            critic_observations = observations if critic_observations is None else critic_observations
            rows_obs, rows_native, rows_critic = (x.repeat(2, 1) for x in (observations, native_actions, critic_observations))
            anchor_alpha, anchor_beta = (
                x.clone() for x in self.policy_statistics(rows_obs, agent.actor_encoder.zs(rows_obs), self.state_z)
            )
            logprobs = (Beta(anchor_alpha, anchor_beta, validate_args=False).log_prob(rows_native) - agent.log_action_scale).sum(-1)
        return self._train_rows(
            rows_obs, rows_native, logprobs, critic_observations=rows_critic,
            old_alpha=anchor_alpha, old_beta=anchor_beta, **kwargs,
        )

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
            limit = self.args.actor_kl_target - self.args.actor_kl_margin
            if self.graphs is None:
                self.capture()
            initial_kl = self._current_kl()
            if not math.isfinite(initial_kl) or initial_kl > limit:
                raise ValueError(f"stored behavior law outside KL budget at init: {initial_kl:.6f} > {limit:.6f}")
            for saved, parameter in zip(self.behavior_weights, self.parameters):
                saved.copy_(parameter)
            self._pre_zsa1, self._pre_q0_s, self._pre_q1_zs = self.state_terms(self.critic_observations)
            n0 = self.N0
            self._mean_terms = tuple(
                t.narrow(t.dim() - 2, 0, n0).contiguous() for t in (self._pre_zsa1, self._pre_q0_s, self._pre_q1_zs)
            )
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
                    "zs_distill_steps": distill_steps,
                    "zs_distill_fallback": fallback,
                }
            self.last_report = {
                "accepted": int(accepted),
                "joint_kl": joint,
                "budget_utilization": joint / self.args.actor_kl_target,
                "accepted_scale": scale,
                "estimated_q_gain": gain,
                "paired_action_mc_se": sem,
                "cg_iterations": cg_iters_val,
                "cg_true_relative_residual": residual_value,
                "raw_gradient_norm": raw_norm_val,
            }
        return int(accepted)


# =============================================================================
# Lag-free hindsight trust radius: probe-space Kalman / Shumway-Stoffer EM (pure NumPy float64).
# Per rollout, z1 = G_full / G_hat and z2 = (r1 / rh) G_half / G_hat observe x = (A, B) (G normalized by the
# predicted slope G_hat / r1) through H = [[1, -r1], [1, -rh]]; x follows a random walk whose Q (and the
# correlated probe noise R) EM learns, so memory is data-set rather than a fixed EMA lag. The radius
# maximizes E[A r - B r^2 | z, B >= 0] (truncated-Gaussian posterior on B).
# =============================================================================
_PROBE_MU0 = (1.0, 0.5)
_PROBE_P0 = ((1.0, 0.0), (0.0, 1.0))
_PROBE_Q0 = (0.01, 0.01)
_PROBE_R0 = ((0.05, 0.04), (0.04, 0.05))


def inverse_mills_ratio(z):
    """phi(z) / Phi(z), stable on the whole real line (erfcx for z <= 0, no 0/0 or overflow)."""
    z = float(z)
    if z <= 0.0:
        return math.sqrt(2.0 / math.pi) / float(erfcx(-z / math.sqrt(2.0)))
    phi = math.exp(-0.5 * z * z) / math.sqrt(2.0 * math.pi)
    return phi / (0.5 * math.erfc(-z / math.sqrt(2.0)))


def _probe_matrix(r1, rh):
    return np.array([[1.0, -r1], [1.0, -rh]], dtype=np.float64)


def _symmetric(m):
    return 0.5 * (m + m.T)


def probe_kalman_rts(z1, z2, r1, rh, Q, R, mu0, P0):
    """2D local-level Kalman filter (Joseph form) + RTS smoother with lag-one cross covariances."""
    z = np.stack([np.asarray(z1, np.float64), np.asarray(z2, np.float64)], -1)
    r1, rh = np.asarray(r1, np.float64), np.asarray(rh, np.float64)
    Q, R = np.asarray(Q, np.float64), np.asarray(R, np.float64)
    T, eye = len(z), np.eye(2)
    mu_pred, P_pred = np.empty((T, 2)), np.empty((T, 2, 2))
    mu_filt, P_filt = np.empty((T, 2)), np.empty((T, 2, 2))
    nis = np.empty(T)
    loglik = 0.0
    mu, P = np.asarray(mu0, np.float64).copy(), np.asarray(P0, np.float64).copy()
    for t in range(T):
        if t:
            mu, P = mu_filt[t - 1], P_filt[t - 1] + Q
        mu_pred[t], P_pred[t] = mu, P
        H = _probe_matrix(r1[t], rh[t])
        e = z[t] - H @ mu
        PH = P @ H.T
        S = _symmetric(H @ PH + R)
        L = np.linalg.cholesky(S)
        w = np.linalg.solve(L, e)
        nis[t] = w @ w
        loglik -= math.log(2.0 * math.pi) + math.log(L[0, 0] * L[1, 1]) + 0.5 * nis[t]
        K = np.linalg.solve(S, PH.T).T
        IKH = eye - K @ H
        mu_filt[t] = mu + K @ e
        P_filt[t] = _symmetric(IKH @ P @ IKH.T + K @ R @ K.T)
    mu_s, P_s, P_c = mu_filt.copy(), P_filt.copy(), np.zeros((T, 2, 2))
    for t in range(T - 2, -1, -1):
        J = np.linalg.solve(P_pred[t + 1], P_filt[t]).T  # P_filt[t] P_pred[t+1]^-1 (both symmetric)
        mu_s[t] = mu_filt[t] + J @ (mu_s[t + 1] - mu_pred[t + 1])
        P_s[t] = _symmetric(P_filt[t] + J @ (P_s[t + 1] - P_pred[t + 1]) @ J.T)
        P_c[t + 1] = P_s[t + 1] @ J.T
    return {
        "mu_pred": mu_pred, "P_pred": P_pred, "mu_filt": mu_filt, "P_filt": P_filt,
        "mu_smooth": mu_s, "P_smooth": P_s, "P_cross": P_c, "loglik": float(loglik), "nis": nis,
    }


def probe_em_step(z1, z2, r1, rh, Q, R, mu0, P0, *, floor=1e-6):
    """One Shumway-Stoffer EM step on (Q diagonal, R full); returns (Q_new, R_new, loglik at (Q, R))."""
    out = probe_kalman_rts(z1, z2, r1, rh, Q, R, mu0, P0)
    mu_s, P_s, P_c = out["mu_smooth"], out["P_smooth"], out["P_cross"]
    z = np.stack([np.asarray(z1, np.float64), np.asarray(z2, np.float64)], -1)
    H = np.zeros((len(z), 2, 2))
    H[:, :, 0] = 1.0
    H[:, 0, 1], H[:, 1, 1] = -np.asarray(r1, np.float64), -np.asarray(rh, np.float64)
    residual = z - np.einsum("tij,tj->ti", H, mu_s)
    R_new = np.einsum("ti,tj->ij", residual, residual) + np.einsum("tij,tjk,tlk->il", H, P_s, H)
    R_new = _symmetric(R_new / len(z)) + floor * np.eye(2)
    if len(z) > 1:
        dx = mu_s[1:] - mu_s[:-1]
        q = (dx * dx + np.einsum("tii->ti", P_s[1:] + P_s[:-1] - 2.0 * P_c[1:])).mean(0)
        Q_new = np.diag(np.maximum(q, floor))
    else:
        Q_new = np.asarray(Q, np.float64).copy()
    return Q_new, R_new, out["loglik"]


def bayes_trust_radius(mu, P, eps_min=0.005, eps_max=0.5):
    """argmax_r E[A r - B r^2 | B >= 0] = E[A | B >= 0] / (2 E[B | B >= 0]), squared and clipped."""
    s_b = math.sqrt(float(P[1, 1]))
    lam = inverse_mills_ratio(float(mu[1]) / s_b)
    b_pos = float(mu[1]) + s_b * lam
    a_cond = float(mu[0]) + float(P[0, 1]) / s_b * lam
    r_star = max(0.0, a_cond) / (2.0 * b_pos)
    return min(max(r_star * r_star, eps_min), eps_max), a_cond, b_pos


def probe_trust_step(z1, z2, r1, rh, state=None, *, eps_min=0.005, eps_max=0.5, growth=2.0, em_iters=3, warmup=3, eps_init=0.03):
    """Causal radius update from the full probe history; `state` carries (Q, R) and the last radius."""
    state = {} if state is None else dict(state)
    Q = np.asarray(state.get("Q", np.diag(_PROBE_Q0)), np.float64)
    R = np.asarray(state.get("R", _PROBE_R0), np.float64)
    mu0 = np.asarray(state.get("mu0", _PROBE_MU0), np.float64)
    P0 = np.asarray(state.get("P0", _PROBE_P0), np.float64)
    prev = float(state.get("eps", eps_init))
    if len(z1) > warmup:
        for _ in range(em_iters):
            Q, R, _ = probe_em_step(z1, z2, r1, rh, Q, R, mu0, P0)
    out = probe_kalman_rts(z1, z2, r1, rh, Q, R, mu0, P0)
    mu, P = out["mu_filt"][-1], out["P_filt"][-1]
    raw, a_cond, b_pos = bayes_trust_radius(mu, P, eps_min, eps_max)
    eps = min(max(min(max(raw, prev / growth), prev * growth), eps_min), eps_max)
    state.update(Q=Q, R=R, mu0=mu0, P0=P0, eps=eps, raw_eps=raw, mu=mu, P=P, a_cond=a_cond, b_pos=b_pos,
                 loglik=out["loglik"], nis=float(out["nis"][-1]))
    return eps, state


class HindsightTrust:
    """qsd_fast_v1's hindsight Kalman trust radius and qsd_opt_v2's ens_pess beta from ONE probe.

    record() (no host sync) keeps the accepted last-round move's old/half/new Beta laws, the raw
    observations, its divergences as device scalars, and the step-time predicted Qbar gain G_hat with the
    seed of its action draws. update() re-canonicalizes the states under the current normalizers, re-scores
    half and full against the same reference draws under the current (refit) critic, pulls every scalar
    (gains, divergences, target sigma) in one sync, then
      - feeds probe_trust_step (z1 = G_full/G_hat, z2 = (r1/rh) G_half/G_hat); under trust=hindsight it
        writes actor_kl_target and the distill budget (same ratio);
      - updates beta = max(0, 1 - A) / EMA[sigma_Delta / G_hat] (bias-corrected EMA), A the Kalman
        posterior intercept (trust=hindsight) or a bias-corrected EMA of the two-point probe intercept
        (trust=fixed); gate = 1 after two updates.
    ens_v4 (qsd_opt_v3's indexed-actor terms, from the same probe and sync):
      - c_cal = EMA[RMS(c(G_hat_s - G_real_s)) / a] / EMA[RMS(Std_k G_hat_k,s) / a], a = G_hat / r1, c() the
        per-rollout centering, G_hat_k,s the step-time per-head gains of the recorded move;
      - the joint (mean + indexed rows) radius is eps / max(share_ema, 0.25), share = the mean head's round
        divergence / the joint divergence, eps the Kalman radius for the mean head."""

    def __init__(self, args):
        self.args, self.adapt, self.epsilon = args, args.trust == "hindsight", args.actor_kl_target
        self.base_distill_ratio = args.zs_distill_budget / args.actor_kl_target
        self.probes = ([], [], [], [])  # z1, z2, r1, rh per hindsight update
        self.kf_state = None
        self.pending = None
        self.report = {}
        self.ratio_ema = self.a2_ema = 0.0
        self.ratio_weight = self.a2_weight = 0.0
        self.slope = 1.0
        self.pess_updates = 0
        self.share_ema = None
        self.ccal_num = self.ccal_den = 0.0
        self.ccal_raw = 1.0

    @property
    def c_cal(self):
        """Index span calibration; 1 (the raw ensemble spread) until warmup."""
        if self.pess_updates < self.args.ccal_warmup_updates:
            return 1.0
        return min(max(self.ccal_raw, 0.0), self.args.ccal_max)

    def pessimism(self):
        if self.pess_updates < 2 or self.ratio_weight <= 0:
            return 0.0, 0.0
        ratio = self.ratio_ema / self.ratio_weight
        return (max(0.0, 1.0 - self.slope) / ratio if ratio > 0 else 0.0), 1.0

    def record(self, raw_obs, env_ids, old, half, new, g_hat, seed, predicted_heads, joint_div, predicted_half):
        """predicted_half (v8): the step-time (old-critic) per-head gains of the half move, at the same draws."""
        if not (math.isfinite(g_hat) and g_hat > 0):
            return
        divergences = torch.stack([exact_beta_kl_dimensions(*old, *point).sum(-1).mean() for point in (half, new)])
        self.pending = (raw_obs, env_ids, old, half, new, divergences, g_hat, seed, predicted_heads, joint_div,
                        predicted_half.double().mean())

    @torch.no_grad()
    def update(self, actor_trainer, critic_trainer, target_sigma):
        if self.pending is None:
            return
        raw_obs, env_ids, old, half, new, divergences, g_hat, seed, predicted_heads, joint_div, g_half_old = self.pending
        self.pending = None
        states, _ = canonical_observation_pairs(raw_obs, raw_obs, env_ids, critic_trainer.obs_means, critic_trainer.obs_scales)
        terms = actor_trainer.state_terms(states)
        reference = actor_trainer.head_draw_means(states, terms, *old, seed)
        d_half = actor_trainer.head_draw_means(states, terms, *half, seed) - reference
        d_full = actor_trainer.head_draw_means(states, terms, *new, seed) - reference
        sigma_delta = d_full.var(-1, unbiased=True).mean().sqrt()
        delta = predicted_heads.double().mean(-1) - d_full.mean(-1)
        ccal_num = (delta - delta.mean()).square().mean().sqrt()
        ccal_den = predicted_heads.double().var(-1, unbiased=True).mean().sqrt()
        scalars = torch.stack((
            d_half.mean(), d_full.mean(), divergences[0].double(), divergences[1].double(),
            target_sigma.double(), sigma_delta, ccal_num, ccal_den, policy_std_mean(*old).double(),
            g_half_old, predicted_heads.double().mean(),
        ))
        (g_half, g_full, e_half, e_full, sigma, sigma_delta, ccal_num, ccal_den, pol_std,
         g_half_old, g_full_old) = scalars.tolist()  # the one host sync
        if not (math.isfinite(e_full) and e_full > 1.5 * e_half > 0 and math.isfinite(g_half) and math.isfinite(g_full)):
            return
        r1, rh = math.sqrt(e_full), math.sqrt(e_half)
        for history, value in zip(self.probes, (g_full / g_hat, (r1 / rh) * g_half / g_hat, r1, rh)):
            history.append(value)
        state = {} if self.kf_state is None else self.kf_state
        state["eps"] = self.epsilon
        target, self.kf_state = probe_trust_step(
            *map(np.asarray, self.probes), state,
            eps_min=self.args.trust_min_kl, eps_max=self.args.trust_max_kl, growth=self.args.trust_growth,
        )
        decay = self.args.trust_ema
        share = e_full / joint_div if self.args.indexed and joint_div > 0 and math.isfinite(joint_div) else 1.0
        self.share_ema = share if self.share_ema is None else decay * self.share_ema + (1 - decay) * share
        if self.adapt:
            self.epsilon = target
            radius = min(max(target / max(self.share_ema, 0.25), self.args.trust_min_kl), self.args.trust_max_kl)
            self.args.actor_kl_target = radius
            self.args.zs_distill_budget = self.base_distill_ratio * radius
        a_t = g_hat / r1
        if math.isfinite(ccal_num) and math.isfinite(ccal_den):
            self.ccal_num = decay * self.ccal_num + (1 - decay) * ccal_num / a_t
            self.ccal_den = decay * self.ccal_den + (1 - decay) * ccal_den / a_t
            self.ccal_raw = self.ccal_num / self.ccal_den if self.ccal_den > 0 else 1.0
        kf = self.kf_state
        decay = self.args.trust_ema
        z1, z2 = self.probes[0][-1], self.probes[1][-1]
        a_two_point = (r1 * z2 - rh * z1) / (r1 - rh)  # z1 = A - B r1, z2 = A - B rh
        self.a2_ema = decay * self.a2_ema + (1 - decay) * a_two_point
        self.a2_weight = decay * self.a2_weight + (1 - decay)
        self.slope = float(kf["mu"][0]) if self.adapt else self.a2_ema / self.a2_weight
        ratio = sigma_delta / g_hat
        if math.isfinite(ratio):
            self.ratio_ema = decay * self.ratio_ema + (1 - decay) * ratio
            self.ratio_weight = decay * self.ratio_weight + (1 - decay)
        self.pess_updates += 1
        beta, gate = self.pessimism()
        self.report = {
            "trust/g_hat": g_hat,
            "trust/g_real": g_full,
            "trust/g_real_half": g_half,
            "trust/rho": g_full / g_hat,
            "trust/kf_A": float(kf["mu"][0]),
            "trust/kf_B": float(kf["mu"][1]),
            # v8: scale-free gain slope (per policy std) and action-space curvature, B_phys = kf_B a_t, per std^2.
            "trust/g_a": a_t / (math.sqrt(2.0) * pol_std),
            "trust/H_act": float(kf["mu"][1]) * a_t / pol_std**2,
            # v8: the old (step-time) critic's own curvature from its two paired points G(rh), G(r1) on
            # G(r) = A r - B r^2: B_old = (G(rh) r1 - G(r1) rh) / (r1 rh (r1 - rh)) = 2 (2 G(r1/2) - G(r1)) / r1^2 at
            # rh = r1/2 (rh is the measured half-move radius). Physical units, per std^2 like H_act.
            "trust/g_hat_half": g_half_old,
            "trust/g_hat_paired": g_full_old,
            "trust/H_old": (g_half_old * r1 - g_full_old * rh) / (r1 * rh * (r1 - rh)) / pol_std**2,
            "trust/kf_sB": math.sqrt(float(kf["P"][1, 1])),
            "trust/kf_qA": float(kf["Q"][0, 0]),
            "trust/kf_qB": float(kf["Q"][1, 1]),
            "trust/kf_raw_eps": kf["raw_eps"],
            "trust/kf_nis": kf["nis"],
            "trust/round_kl": e_full,
            "trust/half_kl": e_half,
            "critic/pess_beta_calibrated": beta,
            "critic/pess_sigma_target": sigma,
            "trust/sigma_delta": sigma_delta,
            "trust/sigma_delta_ratio": ratio,
            "trust/one_minus_kfA": 1.0 - self.slope,
            "trust/a_two_point": a_two_point,
            "trust/joint_div": joint_div,
            "trust/mean_div_share": share,
            "trust/mean_div_share_ema": self.share_ema,
            "trust/epsilon": self.epsilon,
            "calib/c_cal_raw": self.ccal_raw,
            "calib/c_cal": self.c_cal,
            "calib/ens_sigma_rms": ccal_den,
            "calib/gain_err_rms_centered": ccal_num,
            "critic/pess_gate_calibrated": gate,
        }


def main():
    args = _base_validate_args(tyro.cli(Args))
    if args.estimator != "pathwise_fisher":
        raise ValueError("qsd_fast_ens_v8 implements the pathwise_fisher estimator only")
    if args.ensemble_heads < 2:
        raise ValueError("ensemble_heads must be >= 2")
    if not (0 < args.trust_min_kl <= args.actor_kl_target <= args.trust_max_kl and args.trust_growth >= 1.0):
        raise ValueError("need 0 < trust_min_kl <= actor_kl_target <= trust_max_kl and trust_growth >= 1")
    if not args.critic_feature_cache or args.next_policy_samples != 2:
        raise ValueError("Rank option requires cached features and exactly two next-policy samples")
    if args.batch_size % args.fisher_chunks != 0 or args.fisher_chunks % 2:
        raise ValueError("batch_size must be divisible by an even fisher_chunks (2N rows split at chunk C/2)")
    if args.indexed and not (args.use_fused_c_rollout and args.env_id == "HalfCheetah-v4"):
        raise ValueError("qsd_fast_ens_v4's indexed behavior runs in the fused C rollout (HalfCheetah-v4 only)")
    if not 1 <= args.zsa_horizon <= args.num_steps:
        raise ValueError("zsa_horizon must be in [1, num_steps]")
    if args.critic_dist == "hlgauss" and not (2 <= args.hl_bins <= 256 and args.hl_min < 0.0 < args.hl_max and args.hl_sigma_ratio > 0):
        raise ValueError("hlgauss needs 2 <= hl_bins <= 256, hl_min < 0 < hl_max and hl_sigma_ratio > 0")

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
        agent = FastEnsAgent(envs, args).to(device)
        buffer = RecencyLAPBuffer(args.history_span, args.batch_size, args.history_decay, agent.state_dim, agent.action_dim, device)
        trainer = FastEnsCriticV1(agent, buffer, args, device)
        actor_trainer = FastEnsActorV1(agent, args, device)
        pess_sigma_index = trainer.metric_names.index("pess_sigma")
        trust = HindsightTrust(args)
        policy_statistics = graph_compile(agent.policy) if args.compile else agent.policy
        diagnostic_generator = torch.Generator(device=device).manual_seed(args.seed + 7919)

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
            args.num_steps,
            args.num_envs,
            obs_shape,
            device,
            store_transition_observations=True,
            non_blocking=args.non_blocking_transfers,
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
                envs, obs_norm=obs_norm, rew_norm=rew_norm, act_fn=lambda obs: act(obs)[1], horizon=horizon, phase_offsets=phases, seed=args.seed
            )
            next_obs_np, global_step, suppress = warm.next_obs, warm.transitions, warm.suppress_mask
        else:
            raw, _ = envs.reset(seed=args.seed)
            next_obs_np, global_step = obs_norm.normalize(raw), 0
        writer.add_scalar("timing/warmup_s", time.perf_counter() - start_time, global_step)

        # Bind 16-core zero-Python fused C rollout for HalfCheetah-v4 after staggered warmup!
        # The index head's output weight starts at zero, so the warmup's base-actor host draws are the
        # indexed policy's exactly. From here every env acts with its own sphere z, redrawn at each reset in C.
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
        else:  # ens_v3's engine (the base stem/trunk/head; the actor's index head is never read)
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
            """Keep the accepted last-round move's old/half/new laws (lerp of rollback -> current weights, exact
            restore) plus G_hat and the seed of the step-time paired-gain draws. No host sync."""
            policy_obs = b_critic_obs if rnd else b_obs
            current = tuple(p.detach().clone() for p in actor_trainer.parameters)
            points = []
            for weight in (0.0, 0.5, 1.0):
                for parameter, base, moved in zip(actor_trainer.parameters, actor_trainer.rollback_weights, current):
                    parameter.copy_(torch.lerp(base, moved, weight))
                points.append(tuple(x.clone() for x in policy_statistics(policy_obs)))
            for parameter, moved in zip(actor_trainer.parameters, current):
                parameter.copy_(moved)
            seed = args.seed + 1700003 + 1009 * (actor_trainer.burst_number - 1)  # train_rollout's last draw seed
            predicted_half, predicted_full = actor_trainer.predicted_head_gains_many(points[0], (points[1], points[2]), seed)
            trust.record(
                batch.fields["raw_observations"].flatten(0, 1).clone(),
                batch.fields["env_ids"].flatten(0, 1).clone(),
                *points,
                actor_trainer.last_report.get("estimated_q_gain", math.nan),
                seed,
                predicted_full,
                actor_trainer.last_report.get("joint_kl", math.nan),
                predicted_half,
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
                            step,
                            rewards,
                            terminated,
                            truncated,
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
                b_values, next_values = fast_diagnostic_values_ens(
                    agent, actor_trainer.q_diag_fn, actor_trainer.diag_chunk, b_obs, b_critic_obs,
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
                    batch.terminations,
                    batch.truncations,
                    b_gae_next_values.view(args.num_steps, args.num_envs),
                    args.gamma,
                    args.gae_lambda,
                )
                b_returns = returns.flatten().clone()
                buffer.add(batch.fields, batch.terminations, batch.truncations)
            if stopping["signal"] is not None:
                break

            with torch.no_grad():  # behavior (per-env z) vs the mean head at the same, pre-update weights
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
                                b_obs,
                                b_native,
                                b_logprobs,
                                critic_observations=b_critic_obs,
                                old_alpha=b_alpha,
                                old_beta=b_beta,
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
                                b_critic_obs,
                                b_native,
                                r_logprobs,
                                critic_observations=b_critic_obs,
                                old_alpha=r_alpha,
                                old_beta=r_beta,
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

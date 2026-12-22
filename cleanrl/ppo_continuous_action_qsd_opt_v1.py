# qsd_opt_v1: v7 (K=8 SALE critic ensemble, ens_pess target, indexed rollouts, SOCP
# mean-head step, hindsight trust) with three changes.
# - Trust metric. Beta KL charges a mean shift 1/sigma^2, so as conc -> 150 the radius
#   pins mean motion to ~0.006/round and the logit-space Fisher has cond ~400, degrading
#   CG. --base-metric wmix (default) replaces it with W_mix: D = 0.5 dmu^2 + dlog(sigma)^2
#   per action dim (mu, sigma of the physical action, box half-width 1 as the length scale).
#   It is Euclidean in the mean, geodesically complete in log-scale (sigma = 0 is
#   infinitely far), closed form, and its logit cond is ~2.5 at conc 150. Its exact
#   Hessian replaces the Fisher blocks; SOCP stays layered on top (M = W + ratio Sigma_g).
#   Unit rule: every trust quantity uses one divergence D of the base metric: line search,
#   hindsight r = sqrt(D), the mean-head share, and zs distillation (D descent with the
#   base metric as Gauss-Newton matrix, budget = (0.008/0.03) x radius, residual subtracted
#   from the step budget). Radius, floor, cap and CG damping defaults are per base metric.
# - Continuous posterior index. Behavior and indexed actor rows use z ~ N(0, I_K - 11'/K)
#   and maximize Q_z = sum_k (1/K + c_cal z_k / sqrt(K-1)) Q_k, whose spread over z equals
#   c_cal^2 times the ensemble covariance. The odd actor head takes z directly.
# - c_cal = EMA[RMS(G_hat - G_real)/a_t] / EMA[RMS(Std_k G_k)/a_t] from hindsight: the
#   index spans the critic's measured gain error, not its raw spread.
# Hypothesis: the 4-6M plateau is step throttling by the KL metric; W_mix + calibrated
# continuous index beat opt_fisher by 0.8-1.8k at 2-4M with cg residual 0.005-0.025.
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
import tyro
from torch.distributions import Beta
from torch.utils.tensorboard import SummaryWriter

from cleanrl.ppo_continuous_action_q_sale_matched_actor_precision_v46 import (
    Agent,
    TrackingObsNorm,
    ZsActor,
    ZsHostActor,
    avg_l1_norm,
    canonical_observation_pairs,
    beta_fisher_product,
    beta_kl_descent,
    beta_shapes,
    concentration_vjp,
    exact_beta_kl_dimensions,
    flat_actor,
    lap_huber,
    make_gae_fn,
    make_training_env,
    normalized_gae_inputs,
    raw_transition_observations,
)
from cleanrl.ppo_continuous_action_q_sale_stream_v1 import PacedGraph
from cleanrl.q_sale_hist.ppo_continuous_action_q_sale_hist_v1 import (
    HistoryCriticTrainer,
    RecencyLAPBuffer,
)
from cleanrl.q_sale_hist.ppo_continuous_action_q_sale_hist_v2 import (
    Args as HistoryArgs,
    PolyakDistillActorTrainer,
    validate_args,
)
from cleanrl.shared.ppo_loop import device_minibatches, explained_variance, gather_metrics
from cleanrl.shared.rollout_graph import graph_compile
from cleanrl.shared.rollout_transfer import RolloutTransfer
from cleanrl.shared.runtime import configure_runtime
from cleanrl.shared.sampling import beta_concentrations_host, make_beta_sampler
from cleanrl.shared.staggered_envs import _default_single_reset, compute_phase_offsets, episode_horizon, run_phase_warmup
from cleanrl.shared.timing import PhaseTimer
from cleanrl.shared.vector_norm import VectorRewardNorm


@dataclass
class Args(HistoryArgs):
    exp_name: str = Path(__file__).stem
    next_policy_samples: int = 2
    rank_credit: bool = False
    trust: Literal["fixed", "hindsight"] = "hindsight"
    trust_ema: float = 0.9
    trust_growth: float = 2.0
    base_metric: Literal["fisher", "wmix"] = "wmix"
    """trust divergence and CG metric: Beta KL/Fisher, or W_mix (0.5 dmu^2 + dlog sigma^2)"""
    actor_kl_target: float | None = None
    """initial trust radius in the base metric's divergence; None: 0.03 fisher, 0.015 wmix"""
    trust_min_kl: float | None = None
    """radius floor; None: 0.005 fisher, 1e-5 wmix"""
    trust_max_kl: float | None = None
    """radius cap; None: 0.5 fisher, 0.25 wmix"""
    actor_fisher_damping: float | None = None
    """absolute CG damping on J'BJ; None: 1e-3 fisher, 1e-5 wmix (W_mix blocks are ~100x
    smaller than the Fisher's at conc 150, so equal relative damping late in training)"""
    zs_distill_budget: float | None = None
    """distillation budget in the base divergence; None: (0.008 / 0.03) x initial radius"""
    metric: Literal["fisher", "socp"] = "socp"
    """socp layers the per-state posterior blocks on top of the base metric"""
    ensemble_heads: int = 8
    """critic heads K; K = 2 is the base twin"""
    prior_coef: float = 0.1
    """zero-sum frozen prior scale, in units of the running TD rms"""
    prior_width: int = 64
    td_rms_decay: float = 0.99
    socp_newton_steps: int = 6
    socp_probe_iterations: int = 30
    """CG iterations for the pure-Fisher solve that measures lam_kl = sqrt(g'F^-1 g / 2 eps)"""
    calibration_gate: float = 0.05
    """SOCP is the plain Fisher step unless the ensemble's calibration spearman EMA exceeds this"""
    socp_warmup_updates: int = 2
    ensemble_states: int = 2048
    index_width: int = 64
    ccal_warmup_updates: int = 2
    """c_cal = 1 until this many hindsight updates"""
    ccal_max: float = 4.0
    """cap on the calibrated index span"""
    dither_samples: int = 4
    target: Literal["twin_min", "ens_pess"] = "twin_min"
    """critic bootstrap: base clipped double, or calibrated ensemble LCB (Section 9)"""


def rank_option(q: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Two draws x batch x two twins. E[max Q] - max E[Q] for the two actions."""
    gaps = q[0] - q[1]
    left, right = gaps.unbind(-1)
    reversal = ((left > 0) & (right < 0)) | ((left < 0) & (right > 0))
    # The posterior-mean winner loses under one hypothesis by the smaller gap.
    regret = torch.minimum(left.abs(), right.abs())
    return torch.where(reversal, 0.5 * regret, 0.0), reversal


class PacedActorTrainer(PolyakDistillActorTrainer):
    def capture(self):
        super().capture()
        if torch.version.hip:
            self.graphs = [PacedGraph(graph) for graph in self.graphs]




# ---------------------------------------------------------------------------
# K-head critic ensemble
# ---------------------------------------------------------------------------
class EnsembleCritic(nn.Module):
    """K TD7 critic heads as stacked weights. Heads 0 and 1 copy a twin `Critic` exactly.

    forward(state, action, zsa, zs) -> (N, K). `action` and `zsa` may be shared (N, .)
    or per head (K, N, .), so that per-head action gradients take one backward pass.
    `heads` evaluates only the first heads (the clipped-double target uses two)."""

    def __init__(self, state_dim, action_dim, zs_dim, hdim, heads, prior_coef=0.0, prior_width=64, twin=None):
        super().__init__()
        self.heads, self.prior_coef = heads, prior_coef
        layers = [] if twin is None else [(twin.q01, twin.q1, twin.q2, twin.q3), (twin.q02, twin.q4, twin.q5, twin.q6)]
        while len(layers) < heads:
            layers.append((
                nn.Linear(state_dim + action_dim, hdim),
                nn.Linear(2 * zs_dim + hdim, hdim),
                nn.Linear(hdim, hdim),
                nn.Linear(hdim, 1),
            ))
        layers = layers[:heads]

        def stack(index, name):
            return nn.Parameter(torch.stack([getattr(layer[index], name).detach().clone() for layer in layers]))

        self.w0, self.b0 = stack(0, "weight"), stack(0, "bias")
        self.w1, self.b1 = stack(1, "weight"), stack(1, "bias")
        self.w2, self.b2 = stack(2, "weight"), stack(2, "bias")
        self.w3 = nn.Parameter(stack(3, "weight").data.squeeze(1))  # (K, h)
        self.b3 = nn.Parameter(stack(3, "bias").data.squeeze(1))  # (K,)
        width = prior_width
        self.register_buffer("prior_s", torch.randn(width, state_dim) / math.sqrt(state_dim))
        self.register_buffer("prior_a", torch.randn(width, action_dim) / math.sqrt(action_dim))
        self.register_buffer("prior_ms", torch.randn(width, state_dim) / math.sqrt(state_dim))
        self.register_buffer("prior_ma", torch.randn(width, action_dim) / math.sqrt(action_dim))
        readout = torch.randn(heads, width)
        readout -= readout.mean(0)  # sum_k p_k = 0 for every (s, a)
        self.register_buffer("prior_readout", readout)
        with torch.no_grad():
            probe = self.prior(torch.randn(4096, state_dim), 2 * torch.rand(4096, action_dim) - 1, heads)
            self.prior_readout /= probe.square().mean().sqrt().clamp_min(1e-12)
        self.register_buffer("td_ms", torch.zeros(()))

    def prior(self, state, action, heads):
        """Unit-RMS frozen p_k(s, a): (heads, N). Bilinear in (s, a) so it varies with the action."""
        mixed = (state @ self.prior_s.T + action @ self.prior_a.T) * 2**-0.5 + (state @ self.prior_ms.T) * (action @ self.prior_ma.T)
        features = torch.tanh(mixed)
        if features.dim() == 3:
            # Per-head inputs: no output centering, which would cancel each copy's own gradient.
            return (features * self.prior_readout[:heads, None]).sum(-1)
        prior = self.prior_readout @ features.T
        return (prior - prior.mean(0))[:heads]  # exact zero sum despite readout rounding

    def forward(self, state, action, zsa, zs, heads=None):
        k = self.heads if heads is None else heads
        if action.dim() == 3:
            sa = torch.cat((state.expand(k, -1, -1), action), -1)
            embeddings = torch.cat((zsa, zs.expand(k, -1, -1)), -1)
        else:
            sa = torch.cat((state, action), -1).expand(k, -1, -1)
            embeddings = torch.cat((zsa, zs), -1).expand(k, -1, -1)
        x = avg_l1_norm(torch.baddbmm(self.b0[:k, None], sa, self.w0[:k].mT))
        x = F.elu(torch.baddbmm(self.b1[:k, None], torch.cat((x, embeddings), -1), self.w1[:k].mT))
        x = F.elu(torch.baddbmm(self.b2[:k, None], x, self.w2[:k].mT))
        q = torch.baddbmm(self.b3[:k, None, None], x, self.w3[:k, :, None]).squeeze(-1)  # (k, N)
        if self.prior_coef:
            q = q + (self.prior_coef * self.td_ms.sqrt()) * self.prior(state, action, k)
        return q.mT.contiguous()


class IndexHead(nn.Module):
    """logits_j = sum_k out(even(x, z))_{jk} z_k: exactly zero at z = 0 and odd in z."""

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

    def host_parameters(self):
        return tuple(t.detach().float().cpu().numpy().copy() for t in (self.x.weight, self.x.bias, self.z.weight, self.out.weight))


def host_index_logits(parameters, joint, z, out=None):
    """NumPy IndexHead for the rollout rows; parameters from IndexHead.host_parameters()."""
    wx, bx, wz, wout = parameters
    h = joint @ wx.T + bx
    u = z @ wz.T
    even = 0.5 * (np.maximum(h + u, 0) + np.maximum(h - u, 0))
    rows = even @ wout.T
    result = np.einsum("njk,nk->nj", rows.reshape(len(joint), -1, z.shape[1]), z)
    if out is None:
        return result.astype(np.float32)
    np.copyto(out, result)
    return out


class IndexedZsActor(ZsActor):
    """ZsActor plus an odd index head on [stem(s), zs], indexed by the continuous K-dim z."""

    def __init__(self, state_dim, action_dim, args):
        super().__init__(state_dim, action_dim, args)
        self.index = IndexHead(args.actor_width + args.zs_dim, args.ensemble_heads, args.index_width, 2 * action_dim)

    def forward(self, observations, zs, z=None):
        joint = torch.cat((self.stem(observations), zs), -1)
        logits = self.head(self.trunk(joint))
        return logits if z is None else logits + self.index(joint, z)


class EnsembleAgent(Agent):
    """The base agent with its twin critic widened to K heads and an indexed actor.

    Heads 0 and 1 are the twin the base would build; new heads, the prior and the index
    head come from separate RNG streams."""

    def __init__(self, envs, args):
        super().__init__(envs, args)
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(args.seed + 100043)
            self.critic = EnsembleCritic(
                self.state_dim, self.action_dim, args.zs_dim, args.hidden_dim,
                args.ensemble_heads, args.prior_coef, args.prior_width, twin=self.critic,
            )
        self.critic_target = copy.deepcopy(self.critic).requires_grad_(False)
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(args.seed + 100019)
            actor = IndexedZsActor(self.state_dim, self.action_dim, args)
        missing, unexpected = actor.load_state_dict(self.actor.state_dict(), strict=False)
        if unexpected or any(not name.startswith("index.") for name in missing):
            raise RuntimeError(f"indexed actor weight transfer mismatch: {missing} {unexpected}")
        self.actor = actor

    def policy(self, observations, zs=None, z=None):
        zs = self.actor_encoder.zs(observations) if zs is None else zs
        return beta_shapes(self.actor(observations, zs, z), self.actor.beta_head)


class GaussianIndexSchedule:
    """Behavior index per env: z ~ N(0, I_K - 11'/K) (host NumPy RNG), redrawn at each reset."""

    def __init__(self, num_envs, heads, seed):
        self.rng = np.random.default_rng(seed)
        self.z = np.empty((num_envs, heads), dtype=np.float32)
        self.redraw(np.arange(num_envs))

    def redraw(self, rows):
        rows = np.asarray(rows)
        if rows.dtype == bool:
            rows = np.flatnonzero(rows)
        if len(rows):
            u = self.rng.standard_normal((len(rows), self.z.shape[1]))
            self.z[rows] = u - u.mean(-1, keepdims=True)


class IndexedHostActor:
    """Fused host mirror for the base logits plus the NumPy index head."""

    def __init__(self, agent, num_envs):
        self.agent = agent
        self.base = ZsHostActor(agent.actor, agent.actor_encoder, num_envs)
        self.logits = np.empty((num_envs, 2 * agent.action_dim), dtype=np.float32)
        self.extra = np.empty_like(self.logits)
        self.refresh()

    def refresh(self):
        self.base.refresh()
        self.parameters = self.agent.actor.index.host_parameters()

    def __call__(self, observations, z):
        np.copyto(self.logits, self.base(observations))
        host_index_logits(self.parameters, self.base.joint, z, out=self.extra)
        self.logits += self.extra
        return self.logits


class EnsembleCriticTrainer(HistoryCriticTrainer):
    """Rank-option critic trainer whose target and priorities come from heads 0 and 1
    only, so the base's sampling and targets are unchanged at any K."""

    metric_names = HistoryCriticTrainer.metric_names + (
        "rank_reversal", "rank_option", "rank_option_after_clip", "pess_sigma", "twin_gap",
    )

    def __init__(self, agent, buffer, args, device):
        super().__init__(agent, buffer, args, device)
        # ens_pess: target = lerp(twin_min, Qbar - beta sigma_ens, gate), set from hindsight.
        self.pess_beta = torch.zeros((), device=device)
        self.pess_gate = torch.zeros((), device=device)

    def capture(self):
        super().capture()
        if torch.version.hip:
            self.graph = PacedGraph(self.graph)
            if self.block_graph is not None:
                self.block_graph = PacedGraph(self.block_graph)

    def _cached_critic_loss(self, observations, actions, next_observations, rewards, terminations, indices):
        agent, args = self.agent, self.args
        with torch.no_grad():
            alpha, beta = self.cached_alpha[indices], self.cached_beta[indices]
            native = Beta(alpha, beta, validate_args=False).sample((args.next_policy_samples,)).clamp(1e-6, 1 - 1e-6)
            draws, batch, dim = native.shape
            repeated = next_observations.unsqueeze(0).expand(draws, -1, -1).reshape(draws * batch, -1)
            physical = (2 * native - 1).reshape(draws * batch, dim)
            target_zs = self.cached_target_zs[indices][None].expand(draws, -1, -1).reshape(draws * batch, -1)
            target_zsa = agent.fixed_encoder_target.zsa(target_zs, physical)
            pessimistic = args.target == "ens_pess"
            q = agent.critic_target(repeated, physical, target_zsa, target_zs, heads=None if pessimistic else 2)
            q = q.view(draws, batch, -1)
            twin = q[..., :2]
            option, reversal = rank_option(twin)
            twin_min = twin.amin(-1)
            twin_gap = 0.5 * (twin[..., 0] - twin[..., 1]).abs().mean()
            if pessimistic:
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
                clip_fraction = (clipped != next_q).float().mean()
            else:
                clipped, clip_fraction = next_q, torch.zeros((), device=next_q.device)
            bounded_base = base.clamp(self.min_target, self.max_target) if args.target_range else base
            discount = args.gamma * (1 - terminations)
            targets = rewards + discount * clipped[:, None]
            stats = (
                clip_fraction, reversal.float().mean(), option.mean(),
                (discount * (clipped - bounded_base)[:, None]).mean(), pess_sigma, twin_gap,
            )
            zs, zsa = self.cached_zs[indices], self.cached_zsa[indices]
        prediction = agent.critic(observations, actions, zsa, zs)
        td = (prediction - targets).abs()
        loss = lap_huber(td, args.min_priority)  # sums heads: each head's gradient is independent of K
        return loss, td.detach(), targets.detach(), prediction.detach(), stats

    def _finish(self, indices, encoder_loss, critic_loss, td, targets, prediction, stats, encoder_norm, critic_norm):
        absolute_td = td[:, :2].max(1).values
        priorities = absolute_td.clamp_min(self.args.min_priority).pow(self.args.lap_alpha)
        self.buffer.update_priorities(indices, priorities)
        torch.minimum(self.running_min, targets.min(), out=self.running_min)
        torch.maximum(self.running_max, targets.max(), out=self.running_max)
        self.agent.critic.td_ms.lerp_(td.square().mean(), 1 - self.args.td_rms_decay)
        self.metrics.copy_(
            torch.stack((
                encoder_loss,
                critic_loss,
                prediction.mean(),
                targets.mean(),
                td.mean(),
                (absolute_td <= self.args.min_priority).float().mean(),
                (td >= self.args.min_priority).float().mean(),
                stats[0],
                encoder_norm,
                critic_norm,
                *stats[1:],
            ))
        )
        self.metrics_accumulator.add_(self.metrics)


# ---------------------------------------------------------------------------
# Pure primitives
# ---------------------------------------------------------------------------
def _solve2(m, v):
    """Closed-form batched 2x2 solve m^-1 v."""
    a, b, c, d = m[..., 0, 0], m[..., 0, 1], m[..., 1, 0], m[..., 1, 1]
    det = a * d - b * c
    return torch.stack((d * v[..., 0] - b * v[..., 1], a * v[..., 1] - c * v[..., 0]), -1) / det.unsqueeze(-1)


def socp_rank1(H, g, v, kappa):
    """argmax_d g.d - d'Hd/2 - kappa |v.d| in closed form."""
    kappa = torch.as_tensor(kappa, device=g.device, dtype=g.dtype)
    hg, hv = _solve2(H, g), _solve2(H, v)
    a, b = (v * hg).sum(-1), (v * hv).sum(-1)
    positive = b > 0
    safe_b = torch.where(positive, b, torch.ones_like(b))
    shift = torch.where(positive, torch.sign(a) * torch.minimum(a.abs(), kappa * safe_b) / safe_b, torch.zeros_like(b))
    return hg - shift.unsqueeze(-1) * hv


def socp_kkt_nu(H, Sigma, gbar, kappa, newton_steps=6):
    """argmax_d g.d - d'Hd/2 - kappa ||d||_Sigma for batched 2x2 blocks.

    Whitening by H = LL' and rotating to Sigma's eigenbasis decouples d(nu); the
    complementarity f(nu) = nu ||d||_Sigma = kappa is solved by safeguarded Newton
    on 1/f in s = 1/nu (exactly linear for rank one), bracketed by the one-term
    lower bound and the sum-of-terms upper bound."""
    kappa = torch.as_tensor(kappa, device=gbar.device, dtype=gbar.dtype).expand(gbar.shape[:-1])
    l11 = H[..., 0, 0].sqrt()
    l21 = H[..., 1, 0] / l11
    l22 = (H[..., 1, 1] - l21 * l21).clamp_min(1e-300).sqrt()
    # Whitened Sigma: S = L^-1 Sigma L^-T, h = L^-1 g
    h0 = gbar[..., 0] / l11
    h1 = (gbar[..., 1] - l21 * h0) / l22
    s00 = Sigma[..., 0, 0] / (l11 * l11)
    s01 = (Sigma[..., 0, 1] - l21 * Sigma[..., 0, 0] / l11) / (l11 * l22)
    s11 = (Sigma[..., 1, 1] - 2 * l21 * Sigma[..., 0, 1] / l11 + l21 * l21 * Sigma[..., 0, 0] / (l11 * l11)) / (l22 * l22)
    theta = 0.5 * torch.atan2(2 * s01, s00 - s11)
    cos, sin = theta.cos(), theta.sin()
    lam = torch.stack((
        s00 * cos * cos + 2 * s01 * sin * cos + s11 * sin * sin,
        s00 * sin * sin - 2 * s01 * sin * cos + s11 * cos * cos,
    ), -1).clamp_min(0)
    ht = torch.stack((cos * h0 + sin * h1, -sin * h0 + cos * h1), -1)
    c = ht.square()
    dual = torch.where(lam > 0, c / lam.clamp_min(1e-300), torch.where(c > 0, torch.inf, 0.0)).sum(-1)
    active = dual > kappa.square()
    safe_kappa = kappa.clamp_min(1e-300)
    root = (lam * c).sqrt()
    low = (root / safe_kappa.unsqueeze(-1) - lam).amax(-1).clamp_min(0)
    high = (root.sum(-1) / safe_kappa - lam.amin(-1)).clamp_min(1e-300)
    high = torch.maximum(high, low)
    s = low
    for _ in range(newton_steps):
        shifted = s.unsqueeze(-1) + lam
        f2 = (lam * c / shifted.square()).sum(-1).clamp_min(1e-300)
        residual = f2.rsqrt() - 1 / safe_kappa
        slope = f2.pow(-1.5) * (lam * c / shifted.pow(3)).sum(-1)
        low = torch.where(residual < 0, s, low)
        high = torch.where(residual < 0, high, s)
        step = s - residual / slope.clamp_min(1e-300)
        inside = (step > low) & (step < high) & torch.isfinite(step)
        s = torch.where(inside, step, 0.5 * (low + high))
    s = torch.where(active, s, torch.ones_like(s))
    w = ht * (s.unsqueeze(-1) / (s.unsqueeze(-1) + lam))
    y0, y1 = cos * w[..., 0] - sin * w[..., 1], sin * w[..., 0] + cos * w[..., 1]
    d1 = y1 / l22
    d0 = (y0 - l21 * d1) / l11
    d = torch.stack((d0, d1), -1)
    nu = torch.where(active, 1 / s, torch.zeros_like(s))
    return nu, torch.where(active.unsqueeze(-1), d, torch.zeros_like(d)), active


def spearman(x, y):
    rx = x.argsort().argsort().double()
    ry = y.argsort().argsort().double()
    rx, ry = rx - rx.mean(), ry - ry.mean()
    return float((rx * ry).sum() / (rx.norm() * ry.norm()).clamp_min(1e-300))



def posterior_metric_blocks(fisher, sigma, gbar, lam_kl, lam_epi, kappa, rank_one=None, newton_steps=6):
    """Per (s, j) 2x2 SOCP blocks as a CG metric and gradient.

    Solves max_d gbar'd - lam_kl/2 d'Id - lam_epi/2 d'Sigma d - kappa ||d||_Sigma and
    returns (M, g_eff, active) with d = (lam_kl M)^-1 g_eff exactly. General Sigma:
    M = I + lam_epi/lam_kl Sigma, g_eff = H d* (= gbar - nu Sigma d*, 0 in the
    deadzone ||gbar||_{Sigma^-1} <= kappa). Rank one (K = 2, Sigma = v v'): the cone
    term shifts the gradient instead, g_eff = gbar - shift v, M = I + lam_epi/lam_kl Sigma.
    kappa = lam_epi = 0 returns (I, gbar) exactly."""
    ratio = lam_epi / lam_kl
    if kappa <= 0 and lam_epi <= 0:
        return fisher, gbar, torch.ones(gbar.shape[:-1], dtype=torch.bool, device=gbar.device)
    H = lam_kl * fisher + lam_epi * sigma
    if rank_one is not None:
        if kappa <= 0:
            return fisher + ratio * sigma, gbar, torch.ones(gbar.shape[:-1], dtype=torch.bool, device=gbar.device)
        hg, hv = _solve2(H, gbar), _solve2(H, rank_one)
        a, b = (rank_one * hg).sum(-1), (rank_one * hv).sum(-1)
        positive = b > 0
        safe_b = torch.where(positive, b, torch.ones_like(b))
        shift = torch.where(positive, torch.sign(a) * torch.minimum(a.abs(), kappa * safe_b) / safe_b, torch.zeros_like(b))
        return fisher + ratio * sigma, gbar - shift.unsqueeze(-1) * rank_one, a.abs() > kappa * b
    if kappa <= 0:
        return fisher + ratio * sigma, gbar, torch.ones(gbar.shape[:-1], dtype=torch.bool, device=gbar.device)
    # The cone multiplier shifts the gradient, never the metric: nu -> inf at the
    # deadzone edge would inject unbounded stiffness into CG. (lam_kl M)^-1 H d* = d*.
    _, d_star, active = socp_kkt_nu(H, sigma, gbar, kappa, newton_steps)
    return fisher + ratio * sigma, torch.einsum("...ij,...j->...i", H, d_star), active


def head_cotangents(alpha, beta, head_values, samples, heads):
    """Per-state, per-head pathwise cotangents of E_{a ~ Beta(alpha, beta)} Q_k(s, a).

    head_values(actions (K, S*N, d)) -> (S*N, K) evaluates head k at actions[k].
    Returns g (N, K, d, 2) = d/d(alpha_j, beta_j) of the S-sample mean, with common
    random numbers across heads, and q (S*N, K). Two backward passes: the Beta
    reparameterization is diagonal, and one per-head action copy gives all K action
    gradients at once."""
    alpha_leaf = alpha.detach().expand(samples, -1, -1).clone().requires_grad_(True)
    beta_leaf = beta.detach().expand(samples, -1, -1).clone().requires_grad_(True)
    native = Beta(alpha_leaf, beta_leaf, validate_args=False).rsample().clamp(1e-6, 1 - 1e-6)
    d_alpha, d_beta = torch.autograd.grad(native.sum(), (alpha_leaf, beta_leaf))
    _, n, d = native.shape
    actions = (2 * native.detach() - 1).reshape(samples * n, d)
    per_head = actions.expand(heads, -1, -1).clone().requires_grad_(True)
    q = head_values(per_head)
    (dq,) = torch.autograd.grad(q.sum(), per_head)
    dq = 2 * dq.view(heads, samples, n, d)
    g = torch.stack((dq * d_alpha, dq * d_beta), -1).mean(1)  # (K, N, d, 2)
    return g.permute(1, 0, 2, 3), q


# ---------------------------------------------------------------------------
# Continuous posterior index
# ---------------------------------------------------------------------------
def sample_centered_gaussian_z(shape_prefix, heads, *, device, dtype=torch.float32, generator=None):
    """z = u - mean(u), u ~ N(0, I_K): Cov z = I_K - 11'/K, the isotropic law on {sum z = 0}."""
    u = torch.randn((*shape_prefix, heads), device=device, dtype=dtype, generator=generator)
    return u - u.mean(-1, keepdim=True)


def continuous_span_weights(z, c_cal):
    """w = 1/K + c_cal / sqrt(K-1) * (z - mean z): sums to 1 for any z, Qbar at z = 0."""
    heads = z.shape[-1]
    return 1.0 / heads + (c_cal / math.sqrt(heads - 1)) * (z - z.mean(-1, keepdim=True))


def continuous_span_q(q, z, c_cal):
    """Q_z = sum_k w_k(z) Q_k. Over z ~ N(0, I - 11'/K), Cov_z Q_z = c_cal^2 x the unbiased
    ensemble covariance, jointly over states and actions, and Q_{+z} + Q_{-z} = 2 Qbar."""
    return (continuous_span_weights(z, c_cal) * q).sum(-1)


def gain_c_cal_update(num_ema, den_ema, delta_g, sigma_delta, a_t, decay=0.9):
    """c_cal = EMA[RMS(G_hat - G_real) / a_t] / EMA[RMS(Std_k G_k) / a_t].

    Normalizing each term by the realized slope a_t cancels Q-scale growth; the ratio of
    EMAs needs no bias correction. Returns (num_ema, den_ema, c_cal) as floats."""
    num = float(delta_g.double().square().mean().sqrt()) / a_t
    den = float(sigma_delta.double().square().mean().sqrt()) / a_t
    num_ema = decay * num_ema + (1 - decay) * num
    den_ema = decay * den_ema + (1 - decay) * den
    return num_ema, den_ema, (num_ema / den_ema if den_ema > 0 else 1.0)


# ---------------------------------------------------------------------------
# Trust divergences: Beta KL or W_mix
# ---------------------------------------------------------------------------
def _wmix_coordinates(alpha, beta):
    """Physical action mean and log std of a Beta on the [-1, 1] box."""
    total = alpha + beta
    mu = 2.0 * alpha / total - 1.0
    log_sigma = math.log(2.0) + 0.5 * (alpha.log() + beta.log() - 2.0 * total.log() - (total + 1.0).log())
    return mu, log_sigma


def _wmix_jacobian(alpha, beta):
    """(dmu/dalpha, dmu/dbeta, dlogsig/dalpha, dlogsig/dbeta)."""
    total = alpha + beta
    common = -2.0 / total - 1.0 / (total + 1.0)
    square = total * total
    return 2.0 * beta / square, -2.0 * alpha / square, 0.5 * (1.0 / alpha + common), 0.5 * (1.0 / beta + common)


def wmix_blocks(alpha, beta):
    """Exact Hessian of wmix_divergence in (alpha, beta): J'diag(1, 2)J with J = d(mu, log sig).

    Same 1:1 convention as KL <-> Beta Fisher: D(phi, phi + d) = 0.5 d'Wd + O(|d|^3)."""
    mu_a, mu_b, ls_a, ls_b = _wmix_jacobian(alpha, beta)
    return mu_a * mu_a + 2.0 * ls_a * ls_a, mu_b * mu_b + 2.0 * ls_b * ls_b, mu_a * mu_b + 2.0 * ls_a * ls_b


def wmix_divergence(a0, b0, a1, b1):
    """Per-(s, j) D_mix = 0.5 (mu1 - mu0)^2 + (log sig1 - log sig0)^2. Symmetric."""
    mu0, ls0 = _wmix_coordinates(a0, b0)
    mu1, ls1 = _wmix_coordinates(a1, b1)
    return 0.5 * (mu1 - mu0).square() + (ls1 - ls0).square()


def wmix_descent(concentrations, weights, alpha, beta, old_alpha, old_beta):
    """-grad_theta mean_s sum_j D_mix(old, pi_theta) at the reference actor (alpha, beta).

    W_mix is this objective's exact Gauss-Newton matrix, as the Fisher is for KL."""
    a, b = old_alpha.double(), old_beta.double()
    mu0, ls0 = _wmix_coordinates(a, b)
    mu, ls = _wmix_coordinates(alpha, beta)
    mu_a, mu_b, ls_a, ls_b = _wmix_jacobian(alpha, beta)
    rows, dtype = alpha.shape[0], weights[0].dtype
    ga = -((mu - mu0) * mu_a + 2.0 * (ls - ls0) * ls_a) / rows
    gb = -((mu - mu0) * mu_b + 2.0 * (ls - ls0) * ls_b) / rows
    return concentration_vjp(concentrations, weights, torch.cat((ga, gb), -1).to(dtype)).double()


def fisher_blocks(alpha, beta):
    common = -torch.polygamma(1, alpha + beta)
    return torch.polygamma(1, alpha) + common, torch.polygamma(1, beta) + common, common


def divergence_dimensions(metric, old_alpha, old_beta, alpha, beta):
    """Per-(s, j) trust divergence in fp64: KL(old || new) or D_mix."""
    a, b, x, y = (value.double() for value in (old_alpha, old_beta, alpha, beta))
    if metric == "wmix":
        return wmix_divergence(a, b, x, y)
    old_total, total = a + b, x + y
    value = (torch.lgamma(x) + torch.lgamma(y) - torch.lgamma(total)
             - torch.lgamma(a) - torch.lgamma(b) + torch.lgamma(old_total)
             + (a - x) * (torch.digamma(a) - torch.digamma(old_total))
             + (b - y) * (torch.digamma(b) - torch.digamma(old_total)))
    return value.clamp_min(0)  # exact_beta_kl's elementwise form, so fisher matches v7


def divergence_states(metric, old, new):
    """Per-state divergence summed over action factors."""
    return divergence_dimensions(metric, *old, *new).sum(-1)


def joint_divergence(metric, old_alpha, old_beta, alpha, beta):
    """State mean of the per-state divergence: the trust region's joint measure."""
    return float(divergence_dimensions(metric, old_alpha, old_beta, alpha, beta).mean(0).sum())


def divergence_line_search(measure, start, limit, quadratic, backtracks, refinements, expansions=4):
    """Largest scale t on theta_start + t d with measure(t) <= limit (v46's search, any divergence).

    Starts from the quadratic model D(t) ~ start + t^2 q / 2, backtracks with the measured
    excess, doubles while feasible, then bisects. Returns (scale or None, attempts)."""
    budget = limit - start
    attempts = []
    if not (budget > 0 and quadratic > 0 and math.isfinite(quadratic)):
        return None, attempts
    proposed = math.sqrt(2 * budget / quadratic)
    feasible, upper = None, None
    for _ in range(backtracks):
        measured = measure(proposed)
        attempts.append({"phase": "backtrack", "scale": proposed, "divergence": measured})
        if math.isfinite(measured) and measured <= limit:
            feasible = proposed
            break
        upper = proposed
        excess = measured - start
        proposed *= min(0.9, math.sqrt(budget / excess)) if math.isfinite(measured) and excess > 0 else 0.5
    if feasible is not None and upper is None:
        for _ in range(expansions):
            proposed = feasible * 2
            measured = measure(proposed)
            attempts.append({"phase": "expand", "scale": proposed, "divergence": measured})
            if not math.isfinite(measured) or measured > limit:
                upper = proposed
                break
            feasible = proposed
    if feasible is not None and upper is not None:
        for _ in range(refinements):
            midpoint = (feasible + upper) / 2
            measured = measure(midpoint)
            attempts.append({"phase": "refine", "scale": midpoint, "divergence": measured})
            if math.isfinite(measured) and measured <= limit:
                feasible = midpoint
            else:
                upper = midpoint
    return feasible, attempts


METRIC_DEFAULTS = {
    # (initial radius, floor, cap) in the base metric's divergence units, CG damping
    "fisher": (0.03, 0.005, 0.5, 1e-3),
    "wmix": (0.015, 1e-5, 0.25, 1e-5),
}
DISTILL_RADIUS_RATIO = 0.008 / 0.03


def resolve_metric_defaults(args):
    """Fill per-base-metric trust defaults before validate_args sees the radius."""
    radius, floor, cap, damping = METRIC_DEFAULTS[args.base_metric]
    if args.actor_fisher_damping is None:
        args.actor_fisher_damping = damping
    if args.actor_kl_target is None:
        args.actor_kl_target = radius
    if args.trust_min_kl is None:
        args.trust_min_kl = floor
    if args.trust_max_kl is None:
        args.trust_max_kl = cap
    if args.zs_distill_budget is None:
        args.zs_distill_budget = DISTILL_RADIUS_RATIO * args.actor_kl_target
    if not (0 < args.trust_min_kl <= args.actor_kl_target <= args.trust_max_kl):
        raise ValueError("need 0 < trust_min_kl <= actor_kl_target <= trust_max_kl")
    if args.actor_kl_margin >= args.trust_min_kl:
        raise ValueError("actor_kl_margin must sit below the radius floor")
    return args


# ---------------------------------------------------------------------------
# Actor
# ---------------------------------------------------------------------------
class RowArgs:
    """The shared Args with the actor's row count (2N) as batch_size. Writes, such as the
    trust radius, go through to the shared Args."""

    def __init__(self, args, batch_size):
        object.__setattr__(self, "_args", args)
        object.__setattr__(self, "batch_size", batch_size)

    def __getattr__(self, name):
        return getattr(self._args, name)

    def __setattr__(self, name, value):
        setattr(self._args, name, value)


class EnsembleActorTrainer(PacedActorTrainer):
    """Natural step over 2N (state, index) rows in the base metric (Fisher or W_mix).

    Rows [0, N) are the mean head (z = 0) on Qbar, with the per-state SOCP metric.
    Rows [N, 2N) are the same states at fresh z ~ N(0, I - 11'/K) on Q_z^cal and the plain
    base metric. The divergence anchors at each row's pre-step policy; the gain check
    scores the mean head only."""

    def __init__(self, agent, args, device):
        self.mean_rows = args.batch_size
        self.metric = args.base_metric
        super().__init__(agent, RowArgs(args, 2 * args.batch_size), device)
        args = self.args
        rows = args.batch_size
        self.heads = agent.critic.heads
        self.socp_source = None
        self.socp_report = {}
        self.cotangents = torch.zeros(rows, self.heads, agent.action_dim, 2, device=device, dtype=torch.float64)
        self.head_values = graph_compile(self._head_values) if args.compile else self._head_values
        self.state_z = torch.zeros(rows, self.heads, device=device)
        self.row_weights = torch.full((rows, self.heads), 1 / self.heads, device=device)
        self.index_generator = torch.Generator(device=device).manual_seed(args.seed + 3)

        def indexed_policy(observations, zs, z):
            return agent.policy(observations, zs, z)

        compiled = graph_compile(indexed_policy) if args.compile else indexed_policy
        self.policy_statistics = lambda observations, zs=None: compiled(
            observations, self.actor_zs if zs is None else zs, self.state_z
        )
        names = tuple(name for name, _ in agent.actor.named_parameters())

        def concentrations(weights):
            logits = torch.func.functional_call(
                agent.actor, dict(zip(names, weights)), (self.observations, self.actor_zs, self.state_z)
            )
            return torch.cat(beta_shapes(logits, agent.actor.beta_head), -1)

        self.concentrations = concentrations

        def product(vector):
            # aa/bb/cross hold the base metric's blocks (Fisher or W_mix), plus SOCP terms in solve.
            return beta_fisher_product(concentrations, self.base_weights, self.aa, self.bb, self.cross, vector)

        descent = wmix_descent if self.metric == "wmix" else beta_kl_descent

        def kl_descent(old_alpha, old_beta):
            return descent(concentrations, self.base_weights, self.basis_alpha, self.basis_beta, old_alpha, old_beta)

        self.fisher_product = graph_compile(product) if args.compile else product
        self.kl_descent = graph_compile(kl_descent) if args.compile else kl_descent

    @torch.no_grad()
    def _load_fisher_basis(self):
        """Re-linearize the base metric at the live actor, keeping the cached zs."""
        for saved, parameter in zip(self.base_weights, self.parameters):
            saved.copy_(parameter)
        alpha, beta = self.concentrations(self.base_weights).double().chunk(2, -1)
        self.basis_alpha.copy_(alpha)
        self.basis_beta.copy_(beta)
        aa, bb, cross = (wmix_blocks if self.metric == "wmix" else fisher_blocks)(alpha, beta)
        self.aa.copy_(aa)
        self.bb.copy_(bb)
        self.cross.copy_(cross)

    def divergence(self, old_alpha, old_beta, alpha, beta):
        return joint_divergence(self.metric, old_alpha, old_beta, alpha, beta)

    @torch.no_grad()
    def _candidate_kl(self, direction, scale, old_alpha, old_beta):
        self._set_candidate(direction, scale)
        return self.divergence(old_alpha, old_beta, *self._policy())

    @torch.no_grad()
    def _distill_switch(self, old_alpha, old_beta, limit):
        """hist_v2's Polyak-tau zs distillation, measured and descended in the base divergence."""
        for saved, parameter in zip(self.rollback_snapshot, self.snapshot_parameters):
            saved.copy_(parameter)
        distill_limit = min(limit, self.args.zs_distill_budget) if self.args.zs_distill_budget > 0.0 else limit
        taus = (1.0, 0.5, 0.25, 0.125, 0.0625) if self.args.zs_polyak_taus else (1.0,)
        first_before = last_after = math.nan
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
            self._load_basis()
            before = current = self.divergence(old_alpha, old_beta, *self._policy())
            if math.isnan(first_before):
                first_before = before
            last_after = before
            if not math.isfinite(before) or before > self.args.zs_distill_max_kl:
                continue
            steps, self.distill_cg_residual = 0, None
            for _ in range(self.args.zs_distill_steps):
                if current <= distill_limit * 0.25:
                    break
                for saved, parameter in zip(self.rollback_weights, self.parameters):
                    saved.copy_(parameter)
                self._load_fisher_basis()
                direction, _, relative = self.solve(self.kl_descent(old_alpha, old_beta), self.args.zs_distill_cg_iterations)
                self.distill_cg_residual = relative
                scale, improved = 1.0, False
                for _ in range(self.args.actor_kl_backtracks):
                    measured = self._candidate_kl(direction, scale, old_alpha, old_beta)
                    if math.isfinite(measured) and measured < current:
                        current, improved = measured, True
                        break
                    scale *= 0.5
                if not improved:
                    self._restore_actor()
                    break
                steps += 1
            last_after = current
            if math.isfinite(current) and current <= distill_limit:
                self._load_fisher_basis()
                self._last_distill_tau = float(tau)
                return first_before, current, steps, True
        self._restore_behavior()
        self._last_distill_tau = 0.0
        return first_before, last_after, 0, False

    @torch.no_grad()
    def _row_motion(self, old_alpha, old_beta):
        """Mean |d mu| of the physical action for mean and indexed rows."""
        alpha, beta = self.policy_statistics(self.observations)
        moved = (_wmix_coordinates(alpha.double(), beta.double())[0]
                 - _wmix_coordinates(old_alpha.double(), old_beta.double())[0]).abs()
        n = self.mean_rows
        return float(moved[:n].mean()), float(moved[n:].mean())

    def _trust_step(self, observations, native_actions, old_logprobs, generator, *, critic_observations=None,
                    old_alpha=None, old_beta=None, encoder_version=None, skip_distill=False):
        """hist_v1's natural trust step with every trust quantity in the base divergence."""
        self.load_rollout(observations, native_actions, old_logprobs, critic_observations)
        with torch.no_grad():
            if old_alpha is None or old_beta is None:
                old_alpha, old_beta = (x.clone() for x in self._policy())
            limit = self.args.actor_kl_target - self.args.actor_kl_margin
            initial = self.divergence(old_alpha, old_beta, *self._policy())
            if not math.isfinite(initial) or initial > limit:
                raise ValueError(f"stored behavior law outside the trust budget at init: {initial:.6g} > {limit:.6g}")
            for saved, parameter in zip(self.behavior_weights, self.parameters):
                saved.copy_(parameter)
        if self.graphs is None:
            self.capture()
        with torch.no_grad():
            mode = "frozen_init" if skip_distill else self.args.zs_snapshot
            distill_before = distill_after = distill_steps = fallback = math.nan
            self.distill_cg_residual = None
            if mode == "distill":
                distill_before, distill_after, distill_steps, switched = self._distill_switch(old_alpha, old_beta, limit)
                switch_kl, fallback = distill_before, float(not switched)
                start = distill_after if switched else 0.0
            else:
                switch_kl, switched, start = math.nan, False, 0.0
            for saved, parameter in zip(self.rollback_weights, self.parameters):
                saved.copy_(parameter)
        for _ in range(self.args.actor_gradient_passes):
            for indices in device_minibatches(self.args.batch_size, self.args.minibatch_size, self.device, generator):
                self.indices.copy_(indices)
                self.graphs[0].replay()
        with torch.no_grad():
            raw_norm = self.gradient_sum.norm()
            self.gradient_norms[0].copy_(raw_norm)
            multiplier = (self.args.max_grad_norm / (raw_norm + 1e-6)).clamp(max=1)
            gradient = self.gradient_sum * multiplier
        direction, metric_direction, residual = self.solve(gradient)
        with torch.no_grad():
            quadratic = float(direction @ metric_direction)
            linear = float(gradient @ direction)
            residual_value = float(residual)
            accepted, scale, gain, sem, attempts = False, 0.0, 0.0, 0.0, []
            seed = self.args.seed + 1700003 + 1009 * self.burst_number
            self.burst_number += 1
            if math.isfinite(linear) and linear > 0:
                feasible, attempts = divergence_line_search(
                    lambda t: self._candidate_kl(direction, t, old_alpha, old_beta), start, limit, quadratic,
                    self.args.actor_kl_backtracks, self.args.actor_kl_refinements,
                )
                scale = 0.0 if feasible is None else feasible
                for _ in range(self.args.actor_gain_trials if feasible is not None else 0):
                    measured = self._candidate_kl(direction, scale, old_alpha, old_beta)
                    if not (math.isfinite(measured) and measured <= limit):
                        scale *= 0.5
                        continue
                    gain_tensor, sem_tensor = self.expected_q_gain(old_alpha, old_beta, *self._policy(), seed)
                    gain, sem = float(gain_tensor), float(sem_tensor)
                    if math.isfinite(gain) and math.isfinite(sem) and gain >= -self.args.actor_gain_se_multiplier * sem:
                        accepted = True
                        break
                    scale *= 0.5
            if not accepted:
                self._restore_actor()
                scale, gain, sem = 0.0, 0.0, 0.0
                if switched:
                    gain_tensor, sem_tensor = self.expected_q_gain(old_alpha, old_beta, *self._policy(), seed)
                    gain, sem = float(gain_tensor), float(sem_tensor)
                    if not (math.isfinite(gain) and math.isfinite(sem) and gain >= -self.args.actor_gain_se_multiplier * sem):
                        self._restore_behavior()
                        switched, gain, sem = False, 0.0, 0.0
            if switched and encoder_version is not None:
                self.snapshot_version = encoder_version
            alpha, beta = self.policy_statistics(self.observations)
            joint = self.divergence(old_alpha, old_beta, alpha, beta)
            da_mean, da_indexed = self._row_motion(old_alpha, old_beta)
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
                "joint_div": joint,
                "joint_kl": joint_divergence("fisher", old_alpha, old_beta, alpha, beta),
                "budget_utilization": joint / self.args.actor_kl_target,
                "accepted_scale": scale,
                "line_search_checks": len(attempts),
                "estimated_q_gain": gain,
                "paired_action_mc_se": sem,
                "cg_iterations": int(self.cg_count),
                "cg_true_relative_residual": residual_value,
                "raw_gradient_norm": float(raw_norm),
                "da_mean": da_mean,
                "da_indexed": da_indexed,
            }
        return int(accepted)

    def _head_values(self, observations, actions):
        """Head k at its own action copy: observations (N, .), actions (K, N, d) -> (N, K)."""
        zs = self.agent.fixed_encoder.zs(observations)
        heads, n, d = actions.shape
        zsa = self.agent.fixed_encoder.zsa(zs.repeat(heads, 1), actions.reshape(heads * n, d)).view(heads, n, -1)
        view = self.critic_view
        return torch.func.functional_call(self.agent.critic, (view.parameters, view.buffers), (observations, actions, zsa, zs))

    def q_twins(self, observations, actions):
        zs = self.agent.fixed_encoder.zs(observations)
        zsa = self.agent.fixed_encoder.zsa(zs, actions)
        view = self.critic_view
        q = torch.func.functional_call(self.agent.critic, (view.parameters, view.buffers), (observations, actions, zsa, zs))
        return q, zsa

    @torch.no_grad()
    def load_rollout(self, *args, **kwargs):
        super().load_rollout(*args, **kwargs)
        self.cotangents.zero_()

    def train_rollout(self, observations, native_actions, old_logprobs, generator, *, critic_observations=None,
                      old_alpha=None, old_beta=None, **kwargs):
        """Duplicate the N states into mean rows (z = 0) and indexed rows with fresh z per row."""
        n, heads, agent = self.mean_rows, self.heads, self.agent
        c_cal = 1.0 if self.socp_source is None else self.socp_source.c_cal
        with torch.no_grad():
            z = sample_centered_gaussian_z((n,), heads, device=self.state_z.device, generator=self.index_generator)
            self.state_z[:n].zero_()
            self.state_z[n:].copy_(z)
            self.row_weights[:n].fill_(1 / heads)
            self.row_weights[n:].copy_(continuous_span_weights(z, c_cal))
            critic_observations = observations if critic_observations is None else critic_observations
            rows_obs, rows_native = observations.repeat(2, 1), native_actions.repeat(2, 1)
            zs = agent.actor_encoder.zs(rows_obs)
            anchor_alpha, anchor_beta = (x.clone() for x in self.policy_statistics(rows_obs, zs))
            logprobs = (
                Beta(anchor_alpha, anchor_beta, validate_args=False).log_prob(rows_native) - agent.log_action_scale
            ).sum(-1)
        return self._trust_step(
            rows_obs, rows_native, logprobs, generator, critic_observations=critic_observations.repeat(2, 1),
            old_alpha=anchor_alpha, old_beta=anchor_beta, **kwargs,
        )

    def _gradient_step(self):
        select = lambda tensor: tensor.index_select(0, self.indices)
        policy_obs, critic_obs = select(self.observations), select(self.critic_observations)
        old_native, old_logprobs, zs = select(self.native_actions), select(self.old_logprobs), select(self.actor_zs)
        weights = select(self.row_weights)
        samples, n = self.args.pathwise_samples, policy_obs.shape[0]
        alpha, beta = self.agent.policy(policy_obs, zs, select(self.state_z))
        repeated = critic_obs.repeat(samples, 1)
        g, q = head_cotangents(alpha, beta, lambda actions: self.head_values(repeated, actions), samples, self.heads)
        g_row = (weights[:, :, None, None] * g).sum(1)  # Qbar cotangent on mean rows, own head's on indexed rows
        cotangent = torch.cat((g_row[..., 0], g_row[..., 1]), -1).detach()
        surrogate = (torch.cat((alpha, beta), -1) * cotangent).sum() / n
        gradient = flat_actor(torch.autograd.grad(surrogate, self.parameters))
        passes = self.args.actor_gradient_passes
        chunks = passes * (self.args.batch_size // self.args.minibatch_size)
        with torch.no_grad():
            self.gradient_sum.add_(gradient.double(), alpha=1 / chunks)
            self.cotangents.index_add_(0, self.indices, g.double(), alpha=1 / passes)
            distribution = Beta(alpha, beta, validate_args=False)
            entropy = (distribution.entropy() + self.agent.log_action_scale).sum(-1).mean()
            logratio = (distribution.log_prob(old_native) - self.agent.log_action_scale).sum(-1) - old_logprobs
            ratio = logratio.exp()
            metrics = torch.stack((
                -(q * weights.repeat(samples, 1)).sum(-1).mean(),
                entropy,
                ((ratio - 1) - logratio).mean(),
                ((ratio - 1).abs() > self.args.clip_coef).float().mean(),
            ))
            self.metrics_history.add_(metrics.double().unsqueeze(0) / chunks)

    @torch.no_grad()
    def solve(self, gradient, iterations=None):
        # Only the policy-improvement solve (iterations=None) is reshaped; zs_distill's
        # divergence descent passes explicit iterations and keeps the pure base metric.
        if iterations is not None or self.args.metric != "socp" or self.socp_source is None:
            return super().solve(gradient, iterations)
        kappa, c_epi = self.socp_source.socp_parameters()
        self.socp_report = {"socp/kappa": kappa, "socp/c_epi": c_epi, "socp/engaged": 0.0}
        if kappa <= 0 and c_epi <= 0:
            return super().solve(gradient)
        # lam_kl = sqrt(g'B^-1 g / 2 eps) for base metric B and radius eps, in unclipped units.
        scale = gradient.norm() / self.gradient_sum.norm().clamp_min(1e-300)
        probe, _, _ = super().solve(gradient, self.args.socp_probe_iterations)
        linear_probe = float(gradient @ probe)
        linear0 = linear_probe / float(scale) ** 2
        limit = self.args.actor_kl_target - self.args.actor_kl_margin
        if not (linear0 > 0 and math.isfinite(linear0)):
            return super().solve(gradient)
        lam_kl = math.sqrt(linear0 / (2 * limit))
        # Natural-step slope a = G / sqrt(KL) = sqrt(2 g'F^-1 g); c_epi is lam_epi * a.
        lam_epi = c_epi / math.sqrt(2 * linear0)
        n = self.mean_rows
        g = self.cotangents
        g_row = (self.row_weights.double()[..., None, None] * g).sum(1)
        mean_g = g[:n]
        gbar = g_row[:n]
        centered = mean_g - gbar[:, None]
        sigma = torch.einsum("nkdi,nkdj->ndij", centered, centered) / (self.heads - 1)
        base = torch.stack((torch.stack((self.aa, self.cross), -1), torch.stack((self.cross, self.bb), -1)), -2)
        rank_one = math.sqrt(2) * centered[:, 0] if self.heads == 2 else None
        M_mean, g_mean, active = posterior_metric_blocks(
            base[:n], sigma, gbar, lam_kl, lam_epi, kappa, rank_one, self.args.socp_newton_steps
        )
        M = base.clone()
        M[:n] = M_mean
        g_eff = g_row.clone()
        g_eff[:n] = g_mean
        pure = (self.aa.clone(), self.bb.clone(), self.cross.clone())
        self.aa.copy_(M[..., 0, 0])
        self.bb.copy_(M[..., 1, 1])
        self.cross.copy_(M[..., 0, 1])
        rows = g_eff.shape[0]
        cotangent = (torch.cat((g_eff[..., 0], g_eff[..., 1]), -1) / rows).to(self.parameters[0].dtype)
        effective = concentration_vjp(self.concentrations, self.base_weights, cotangent).double() * scale
        direction, _, residual = super().solve(effective)
        for buffer, saved in zip((self.aa, self.bb, self.cross), pure):
            buffer.copy_(saved)
        # The line search needs the pure base-metric quadratic of the new direction.
        self.probe_vector.copy_(direction)
        self.graphs[2].replay()
        linear = float(gradient @ direction)
        quadratic = float(direction @ self.probe_result)
        trace_base = pure[0][:n] + pure[1][:n]
        shrink = trace_base / (M_mean[..., 0, 0] + M_mean[..., 1, 1])
        sigma_trace = sigma[..., 0, 0] + sigma[..., 1, 1]
        self.socp_report.update({
            "socp/engaged": 1.0,
            "socp/lam_kl": lam_kl,
            "socp/lam_epi": lam_epi,
            "socp/gamma_mean": float((lam_epi / lam_kl) * (sigma_trace / trace_base).mean()),
            "socp/zeroed_frac": float(1 - active.double().mean()),
            "socp/shrink_mean": float(shrink.mean()),
            "socp/shrink_p10": float(shrink.flatten().quantile(0.1)),
            "socp/sigma_over_gbar": float((sigma_trace / gbar.square().sum(-1).clamp_min(1e-300)).median()),
            "socp/linear_ratio": linear / max(linear_probe, 1e-300),
            "socp/cos_fisher": linear / max(math.sqrt(max(quadratic, 0.0) * linear_probe), 1e-300),
        })
        return direction, self.probe_result, residual

    @torch.no_grad()
    def expected_q_gain(self, reference_alpha, reference_beta, candidate_alpha, candidate_beta, seed):
        """Paired Qbar gain of the mean head (rows [0, N)) with common random numbers."""
        count, n = self.args.actor_validation_samples, self.mean_rows
        states = self.critic_observations[:n][None].expand(count, -1, -1).reshape(count * n, -1)
        values = []
        for alpha, beta in ((reference_alpha[:n], reference_beta[:n]), (candidate_alpha[:n], candidate_beta[:n])):
            self.validation_generator.manual_seed(seed)
            concentration = torch.stack((alpha, beta), -1)[None].expand(count, -1, -1, -1)
            native = torch._sample_dirichlet(concentration, generator=self.validation_generator)[..., 0]
            actions = (2 * native.clamp(1e-6, 1 - 1e-6) - 1).reshape(count * n, self.agent.action_dim)
            rows = []
            for obs, action in zip(
                states.split(self.args.actor_validation_batch_size),
                actions.split(self.args.actor_validation_batch_size),
            ):
                rows.append(self.validation_q(obs, action).mean(-1).double())
            values.append(torch.cat(rows).view(count, n))
        paired = values[1] - values[0]
        return paired.mean(), (paired.var(0, unbiased=True).sum() / count).sqrt() / n

    @torch.no_grad()
    def paired_stats(self, states, reference, candidate, seed):
        """Per-state paired gains under each live head with common random numbers.

        gain = mean over heads (N,); twin = 0.5|dQ0 - dQ1| (N,); ens = std over heads, K-1 (N,)."""
        count, n, chunk = self.args.actor_validation_samples, states.shape[0], self.args.actor_validation_batch_size
        heads = torch.zeros(n, self.heads, device=states.device, dtype=torch.float64)
        for sign, (alpha, beta) in ((-1.0, reference), (1.0, candidate)):
            self.validation_generator.manual_seed(seed)
            concentration = torch.stack((alpha, beta), -1)[None].expand(count, -1, -1, -1)
            native = torch._sample_dirichlet(concentration, generator=self.validation_generator)[..., 0]
            actions = 2 * native.clamp(1e-6, 1 - 1e-6) - 1
            for draw in range(count):
                for start in range(0, n, chunk):
                    rows = slice(start, start + chunk)
                    q, _ = self.validation_twins(states[rows], actions[draw, rows])
                    heads[rows].add_(q.double(), alpha=sign / count)
        return {
            "gain": heads.mean(-1),
            "twin": 0.5 * (heads[:, 0] - heads[:, 1]).abs(),
            "ens": heads.std(-1, unbiased=True),
        }

    def capture(self):
        if not hasattr(self, "validation_twins"):
            self.validation_twins = graph_compile(self.q_twins) if self.args.compile else self.q_twins
        super().capture()


class HindsightTrust:
    """Re-scores the last accepted round after the next refit.

    Measures realized vs predicted mean-head gain, fits G(r) = A r - B r^2 (r = sqrt(D) in
    the base divergence) through the half and full points, and calibrates per-state error
    predictors. Adapts the radius when `adapt`. Calibrated constants are ratios of EMAs
    with a_t = G_hat / r1 the predicted slope, so Q-scale growth cancels:
      kappa  = EMA[max(0, 1 - A/a)] / EMA[sigma_rms / G_hat]
      c_epi  = EMA[max(0, 2 B/a)] / EMA[(sigma_rms / G_hat)^2]        (lam_epi = c_epi / a_now)
      c_cal  = EMA[RMS(G_hat_s - G_real_s) / a] / EMA[RMS(Std_k G_k,s) / a]
      beta   = max(0, EMA[G_hat - G_real]) / EMA[sigma_target]       (ens_pess, Section 9)
    kappa and c_epi are v7's per-sample terms divided by r1 (resp. r1^2 = e_full); the
    per-sample ratio is unchanged, but the EMAs no longer lag when the radius moves 10-100x."""

    def __init__(self, args, adapt):
        self.args, self.adapt, self.epsilon = args, adapt, args.actor_kl_target
        self.base_distill_ratio = args.zs_distill_budget / args.actor_kl_target
        self.slope = self.penalty = 0.0
        self.pending = None
        self.report = {}
        self.updates = 0
        self.ema = dict.fromkeys(("kappa_num", "kappa_den", "c_num", "c_den", "beta_num", "beta_den", "spearman"), 0.0)
        self.ccal_num = self.ccal_den = 0.0
        self.ccal_raw = 1.0

    def _ema(self, name, value):
        decay = self.args.trust_ema
        self.ema[name] = decay * self.ema[name] + (1 - decay) * value

    def record(self, raw_obs, env_ids, old, half, new, e_half, e_full, predicted, seed, joint_div=math.nan):
        if not (e_full > 1.5 * e_half > 0 and math.isfinite(e_full)):
            return
        if not (predicted["gain"].mean() > 0):
            return
        self.pending = (raw_obs, env_ids, old, half, new, e_half, e_full, predicted, seed, joint_div)

    def _ratio(self, num, den):
        return max(0.0, self.ema[num]) / self.ema[den] if self.ema[den] > 0 else 0.0

    def socp_parameters(self):
        """(kappa, c_epi), both zero before warmup or while the ensemble is uncalibrated."""
        if self.updates < self.args.socp_warmup_updates:
            return 0.0, 0.0
        if self.ema["spearman"] / (1 - self.args.trust_ema**self.updates) <= self.args.calibration_gate:
            return 0.0, 0.0
        return self._ratio("kappa_num", "kappa_den"), self._ratio("c_num", "c_den")

    @property
    def c_cal(self):
        """Index span calibration; 1 (the raw ensemble spread) until warmup."""
        if self.updates < self.args.ccal_warmup_updates:
            return 1.0
        return min(max(self.ccal_raw, 0.0), self.args.ccal_max)

    def pessimism(self):
        """(beta, gate) for the ens_pess target; twin_min until two hindsight updates."""
        if self.updates < 2:
            return 0.0, 0.0
        return self._ratio("beta_num", "beta_den"), 1.0

    def calibration(self, delta, predictors, primary):
        report, magnitude = {}, delta.abs()
        rms = delta.square().mean().sqrt()
        for name, prediction in predictors.items():
            order = prediction.argsort()
            fifth = max(1, len(order) // 5)
            top, bottom = delta[order[-fifth:]], delta[order[:fifth]]
            report[f"calib/{name}_spearman"] = spearman(prediction, magnitude)
            report[f"calib/{name}_scale_ratio"] = float(rms / prediction.square().mean().sqrt().clamp_min(1e-300))
            report[f"calib/{name}_bin_ratio"] = float(top.square().mean().sqrt() / bottom.square().mean().sqrt().clamp_min(1e-300))
        sigma = predictors[primary]
        order = sigma.argsort()
        pred, emp = [], []
        for b, rows in enumerate(order.chunk(5), 1):
            pred.append(float(sigma[rows].square().mean().sqrt()))
            emp.append(float(delta[rows].square().mean().sqrt()))
            report[f"calib/bin{b}_pred_std"], report[f"calib/bin{b}_emp_rmse"] = pred[-1], emp[-1]
        p, e = np.asarray(pred), np.asarray(emp)
        report["calib/slope"] = float(np.polyfit(p, e, 1)[0]) if np.ptp(p) > 0 else math.nan
        return report

    def update(self, actor_trainer, critic_trainer, target_sigma=math.nan):
        if self.pending is None:
            return
        raw_obs, env_ids, old, half, new, e_half, e_full, predicted, seed, joint_div = self.pending
        self.pending = None
        states, _ = canonical_observation_pairs(raw_obs, raw_obs, env_ids, critic_trainer.obs_means, critic_trainer.obs_scales)
        realized = actor_trainer.paired_stats(states, old, new, seed)["gain"]
        g_half = float(actor_trainer.paired_stats(states, old, half, seed)["gain"].mean())
        g_hat, g_full = float(predicted["gain"].mean()), float(realized.mean())
        r1, rh = math.sqrt(e_full), math.sqrt(e_half)
        denominator = r1 * rh * (r1 - rh)
        slope = (r1 * r1 * g_half - rh * rh * g_full) / denominator
        penalty = (r1 * g_half - rh * g_full) / denominator
        predicted_slope = g_hat / r1
        slope_ratio, penalty_ratio = slope / predicted_slope, penalty / predicted_slope
        decay = self.args.trust_ema
        self.slope = decay * self.slope + (1 - decay) * slope_ratio
        self.penalty = decay * self.penalty + (1 - decay) * penalty_ratio
        # The mean head's share of the joint (mean + indexed rows) divergence the radius constrains.
        share = e_full / joint_div if joint_div > 0 else 1.0
        if self.adapt:
            growth = self.args.trust_growth
            if self.slope <= 0:
                target = self.epsilon / growth
            elif self.penalty <= 0:
                target = self.epsilon * growth
            else:
                target = min(max((self.slope / (2 * self.penalty)) ** 2, self.epsilon / growth), self.epsilon * growth)
            self.epsilon = min(max(target, self.args.trust_min_kl), self.args.trust_max_kl)
            radius = self.epsilon / share if share < 0.5 else self.epsilon
            radius = min(max(radius, self.args.trust_min_kl), self.args.trust_max_kl)
            self.args.actor_kl_target = radius
            self.args.zs_distill_budget = self.base_distill_ratio * radius
        predictors = {"ens": predicted["ens"], "twin": predicted["twin"], "step": predicted["div"].sqrt()}
        delta = predicted["gain"] - realized
        calibration = self.calibration(delta, predictors, "ens")
        sigma_rms = float(predicted["ens"].square().mean().sqrt())
        a_t = predicted_slope
        relative_sigma = sigma_rms / g_hat
        self._ema("kappa_num", max(0.0, 1 - slope_ratio))
        self._ema("kappa_den", relative_sigma)
        self._ema("c_num", max(0.0, 2 * penalty_ratio))
        self._ema("c_den", relative_sigma**2)
        self.ccal_num, self.ccal_den, self.ccal_raw = gain_c_cal_update(
            self.ccal_num, self.ccal_den, delta, predicted["ens"], a_t, decay
        )
        self._ema("spearman", calibration["calib/ens_spearman"])
        if math.isfinite(target_sigma):
            self._ema("beta_num", g_hat - g_full)
            self._ema("beta_den", target_sigma)
        self.updates += 1
        kappa, c_epi = self.socp_parameters()
        beta, gate = self.pessimism()
        self.report = {
            "trust/g_hat": g_hat,
            "trust/g_real": g_full,
            "trust/g_real_half": g_half,
            "trust/rho": g_full / g_hat,
            "trust/slope_ratio": slope_ratio,
            "trust/penalty_ratio": penalty_ratio,
            "trust/slope_ema": self.slope,
            "trust/penalty_ema": self.penalty,
            "trust/round_div": e_full,
            "trust/half_div": e_half,
            "trust/joint_div": joint_div,
            "trust/mean_div_share": share,
            "trust/epsilon": self.epsilon,
            "trust/zs_distill_budget": self.args.zs_distill_budget,
            "calib/c_cal_raw": self.ccal_raw,
            "calib/ens_sigma_rms": sigma_rms,
            "calib/ens_spearman_ema": self.ema["spearman"] / (1 - decay**self.updates),
            "socp/kappa_star": kappa,
            "socp/c_epi_star": c_epi,
            "socp/gate_open": float(kappa > 0 or c_epi > 0),
            "critic/pess_beta": beta,
            "critic/pess_gate": gate,
            **calibration,
        }
        unit = (predicted["div"] + 1e-12).sqrt()
        magnitude = delta.abs() / unit
        for name in ("ens", "twin"):
            self.report[f"calib/{name}_slope_spearman"] = spearman(predictors[name] / unit, magnitude)


@torch.no_grad()
def index_report(agent, observations, critic_observations, z, samples):
    """Mode spread of indexed rows (z per row) from the mean head, and the Q-cost of dithering."""
    def mode(alpha, beta):
        return 2 * ((alpha - 1) / (alpha + beta - 2).clamp_min(1e-6)).clamp(0, 1) - 1

    zs = agent.actor_encoder.zs(observations)
    base_alpha, base_beta = agent.policy(observations, zs)
    indexed = agent.policy(observations, zs, z)
    spread = (mode(*indexed) - mode(base_alpha, base_beta)).norm(dim=-1)
    report = {"index/head_spread": spread.mean(), "index/head_spread_p90": spread.quantile(0.9)}
    for name, (alpha, beta) in (("mean_head", (base_alpha, base_beta)), ("indexed", indexed)):
        point = agent.q_values(critic_observations, mode(alpha, beta)).mean(-1)
        native = Beta(alpha, beta, validate_args=False).sample((samples,)).clamp(1e-6, 1 - 1e-6)
        repeated = critic_observations.repeat(samples, 1)
        sampled = agent.q_values(repeated, (2 * native - 1).reshape(-1, alpha.shape[-1])).mean(-1).view(samples, -1).mean(0)
        report[f"dither/{name}"] = (point - sampled).mean()
    return report


def main():
    args = validate_args(resolve_metric_defaults(tyro.cli(Args)))
    if args.ensemble_heads < 2:
        raise ValueError("the clipped-double target needs at least two critic heads")
    if not args.critic_feature_cache or args.next_policy_samples != 2:
        raise ValueError("Rank option requires cached features and exactly two next-policy samples")
    configure_runtime(cudnn_deterministic=args.torch_deterministic, matmul_precision="highest", allow_tf32=False)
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
        agent = EnsembleAgent(envs, args).to(device)
        buffer = RecencyLAPBuffer(args.history_span, args.batch_size, args.history_decay, agent.state_dim, agent.action_dim, device)
        trainer = EnsembleCriticTrainer(agent, buffer, args, device)
        pess_sigma_index = trainer.metric_names.index("pess_sigma")
        actor_trainer = EnsembleActorTrainer(agent, args, device)
        # Always calibrates; adapts the KL radius only under trust=hindsight.
        trust = HindsightTrust(args, adapt=args.trust == "hindsight")
        actor_trainer.socp_source = trust
        actor_trainer._last_distill_tau = 0.0
        expected_value = graph_compile(agent.get_value) if args.compile else agent.get_value
        policy_statistics = graph_compile(agent.policy) if args.compile else agent.policy

        gae_fn = make_gae_fn(args)
        obs_shape = envs.single_observation_space.shape
        d = agent.action_dim
        schedule = GaussianIndexSchedule(args.num_envs, args.ensemble_heads, args.seed + 31)
        host_actor = IndexedHostActor(agent, args.num_envs)
        episode_returns = []
        low, high = (value.cpu().numpy() for value in (agent.action_low, agent.action_high))
        sample_actions = make_beta_sampler(args.num_envs, d, low, high, parameterization=args.beta_head)
        sampling_generator = np.random.default_rng(args.seed)

        def act(observations):
            logits = host_actor(observations, schedule.z)
            behavior_alpha, behavior_beta = beta_concentrations_host(logits, args.beta_head)
            native, actions = sample_actions(logits, sampling_generator)
            if not np.isfinite(actions).all():
                raise FloatingPointError("actor produced nonfinite actions")
            return native, actions.reshape((args.num_envs,) + agent.action_shape), behavior_alpha, behavior_beta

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
        shuffle_generator = torch.Generator(device=device).manual_seed(args.seed + 1)
        report_generator = torch.Generator(device=device)
        timer = PhaseTimer()
        start_time = time.perf_counter()
        suppress = np.zeros(args.num_envs, dtype=bool)
        if horizon:
            phases = compute_phase_offsets(args.num_envs, horizon, args.seed)
            writer.add_text("initial_phase_offsets", ",".join(map(str, phases)))

            def single_reset(index):
                schedule.redraw([index])
                return _default_single_reset(envs, index)

            warm = run_phase_warmup(
                envs,
                obs_norm=obs_norm,
                rew_norm=rew_norm,
                act_fn=lambda obs: act(obs)[1],
                horizon=horizon,
                phase_offsets=phases,
                seed=args.seed,
                single_reset=single_reset,
            )
            next_obs_np, global_step, suppress = warm.next_obs, warm.transitions, warm.suppress_mask
        else:
            raw, _ = envs.reset(seed=args.seed)
            next_obs_np, global_step = obs_norm.normalize(raw), 0
        writer.add_scalar("timing/warmup_s", time.perf_counter() - start_time, global_step)
        interval_start, interval_step = time.perf_counter(), global_step
        steps_per_round = args.critic_updates_per_rollout // args.num_rounds

        @torch.no_grad()
        def trust_record(rnd, b_obs, b_critic_obs, batch, iteration):
            """Score the accepted last-round move and its half-scale point under the critic that chose it."""
            policy_obs = b_critic_obs if rnd else b_obs
            current = tuple(p.detach().clone() for p in actor_trainer.parameters)
            points = []
            for weight in (0.0, 0.5, 1.0):
                for parameter, base, moved in zip(actor_trainer.parameters, actor_trainer.rollback_weights, current):
                    parameter.copy_(torch.lerp(base, moved, weight))
                points.append(tuple(x.clone() for x in policy_statistics(policy_obs)))
            for parameter, moved in zip(actor_trainer.parameters, current):
                parameter.copy_(moved)
            old, half, new = points
            seed = args.seed + 7919 * iteration
            raw = batch.fields["raw_observations"].flatten(0, 1).clone()
            predicted = actor_trainer.paired_stats(b_critic_obs, old, new, seed)
            predicted["div"] = divergence_states(args.base_metric, old, new)
            trust.record(
                raw,
                batch.fields["env_ids"].flatten(0, 1).clone(),
                old,
                half,
                new,
                joint_divergence(args.base_metric, *old, *half),
                joint_divergence(args.base_metric, *old, *new),
                predicted,
                seed,
                joint_div=actor_trainer.last_report.get("joint_div", math.nan),
            )

        for iteration in range(1, args.num_iterations + 1):
            if stopping["signal"] is not None:
                break
            host_actor.refresh()
            for step in range(args.num_steps):
                with timer.span("rollout", use_cuda=False):
                    observations = next_obs_np
                    raw_observations = obs_norm.raw.copy()
                    native, actions, behavior_alpha, behavior_beta = act(observations)
                with timer.span("env", use_cuda=False):
                    raw_next, raw_rewards, terminated, truncated, infos = envs.step(actions)
                    schedule.redraw(np.logical_or(terminated, truncated))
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
                        episode_returns.append(value)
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
                b_values = expected_value(b_obs, b_critic_obs).clone()
                next_values = expected_value(batch.transition_observations.flatten(0, 1), b_critic_next_obs).clone()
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

            actor_ready = trainer.updates > 0
            total_actor_updates = 0
            total_round_kl = 0.0
            round_kls = [0.0, 0.0, 0.0]
            round_gains = [0.0, 0.0, 0.0]
            round_trace = {"trust/cg_residual": [], "trust/da_mean": [], "trust/da_indexed": []}
            critic_metrics_acc = torch.zeros(len(trainer.metric_names), device=device)
            for rnd in range(args.num_rounds):
                with timer.span("critic"):
                    seg_metrics = trainer.train_segment(steps_per_round, refresh_policy=True)
                    critic_metrics_acc.add_(seg_metrics / float(args.num_rounds))
                with timer.span("update"):
                    last_round = rnd == args.num_rounds - 1
                    if last_round:
                        target_sigma = float(seg_metrics[pess_sigma_index]) if args.target == "ens_pess" else math.nan
                        trust.update(actor_trainer, trainer, target_sigma)
                        beta, gate = trust.pessimism()
                        trainer.pess_beta.fill_(beta)
                        trainer.pess_gate.fill_(gate)
                    if actor_ready:
                        if rnd == 0:
                            acc = actor_trainer.train_rollout(
                                b_obs,
                                b_native,
                                b_logprobs,
                                shuffle_generator,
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
                                shuffle_generator,
                                critic_observations=b_critic_obs,
                                old_alpha=r_alpha,
                                old_beta=r_beta,
                                encoder_version=trainer.target_version,
                                skip_distill=True,
                            )
                        total_actor_updates += acc
                        if last_round and acc:
                            trust_record(rnd, b_obs, b_critic_obs, batch, iteration)
                        r_kl = actor_trainer.last_report.get("joint_div", 0.0)
                        r_gain = actor_trainer.last_report.get("estimated_q_gain", 0.0)
                        total_round_kl += r_kl
                        report = actor_trainer.last_report
                        round_trace["trust/cg_residual"].append(report["cg_true_relative_residual"])
                        round_trace["trust/da_mean"].append(report["da_mean"])
                        round_trace["trust/da_indexed"].append(report["da_indexed"])
                        if rnd < 3:
                            round_kls[rnd] = r_kl
                            round_gains[rnd] = r_gain

            with timer.span("diagnostics"), torch.no_grad():
                alpha, beta = policy_statistics(b_obs)
                post_kl_dims = exact_beta_kl_dimensions(b_alpha, b_beta, alpha, beta)
                post_kl = post_kl_dims.sum()
                total_conc = alpha + beta
                physical_std = 2 * (alpha * beta / (total_conc.square() * (total_conc + 1))).sqrt()
                selection = b_obs[:: max(1, args.batch_size // 1024)]
                latent = agent.encoder.zs(selection)
                fixed_latent = agent.fixed_encoder.zs(selection)
                actor_latent = agent.actor_encoder.zs(selection)
                centered = latent - latent.mean(0)
                gram = centered.T @ centered / max(1, latent.shape[0] - 1)
                latent_rank = gram.trace().square() / gram.square().sum().clamp_min(1e-12)
                eff_p = buffer.eff_priority[: buffer.size]
                priority_ess = eff_p.sum().square() / eff_p.square().sum().clamp_min(1e-12)
                logged = gather_metrics({
                    **{f"critic/{name}": value for name, value in zip(trainer.metric_names, critic_metrics_acc)},
                    "losses/entropy": (Beta(alpha, beta, validate_args=False).entropy() + agent.log_action_scale).sum(-1).mean(),
                    "losses/post_update_kl": post_kl,
                    "losses/post_update_div": divergence_dimensions(args.base_metric, b_alpha, b_beta, alpha, beta).mean(0).sum(),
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
            with torch.no_grad():
                # Ensemble spread on-policy vs off-policy (uniform actions), K and the twin pair.
                rows = slice(0, args.batch_size, max(1, args.batch_size // args.ensemble_states))
                sub_obs, sub_critic = b_obs[rows], b_critic_obs[rows]
                m_alpha, m_beta = agent.policy(sub_obs)
                on_policy = 2 * Beta(m_alpha, m_beta, validate_args=False).sample().clamp(1e-6, 1 - 1e-6) - 1
                q_on, _ = actor_trainer.q_twins(sub_critic, on_policy)
                q_ood, _ = actor_trainer.q_twins(sub_critic, 2 * torch.rand_like(on_policy) - 1)
                ens_on, ens_ood = q_on.std(-1).mean(), q_ood.std(-1).mean()
                twin_on, twin_ood = (q_on[:, 0] - q_on[:, 1]).abs().mean(), (q_ood[:, 0] - q_ood[:, 1]).abs().mean()
                ens_logs = gather_metrics({
                    "ens/q_std_onpolicy": ens_on,
                    "ens/ood_vs_onpolicy_ratio": ens_ood / ens_on.clamp_min(1e-12),
                    "ens/twin_ood_vs_onpolicy_ratio": twin_ood / twin_on.clamp_min(1e-12),
                    "ens/td_rms": agent.critic.td_ms.sqrt(),
                    "ens/prior_scale": args.prior_coef * agent.critic.td_ms.sqrt(),
                })
                report_z = sample_centered_gaussian_z(
                    (sub_obs.shape[0],), args.ensemble_heads, device=device, generator=report_generator.manual_seed(args.seed + 5)
                )
                ens_logs.update(gather_metrics(index_report(agent, sub_obs, sub_critic, report_z, args.dither_samples)))
            for name, value in ens_logs.items():
                writer.add_scalar(name, value, global_step)
            if len(episode_returns) > 1:
                writer.add_scalar("index/return_std", float(np.std(episode_returns, ddof=1)), global_step)
                writer.add_scalar("index/return_min", min(episode_returns), global_step)
            episode_returns = []
            writer.add_scalar("trust/eps", args.actor_kl_target, global_step)
            writer.add_scalar("calib/c_cal", trust.c_cal, global_step)
            for name, values in round_trace.items():
                if values:
                    writer.add_scalar(name, float(np.mean(values)), global_step)
            for name, value in actor_trainer.socp_report.items():
                if math.isfinite(value):
                    writer.add_scalar(name, value, global_step)
            for name, value in trust.report.items():
                if math.isfinite(value):
                    writer.add_scalar(name, value, global_step)
            writer.add_scalar("training/actor_updates", total_actor_updates, global_step)
            writer.add_scalar("training/total_round_div", total_round_kl, global_step)
            writer.add_scalar("actor_trust/r1_div", round_kls[0], global_step)
            writer.add_scalar("actor_trust/r2_div", round_kls[1], global_step)
            writer.add_scalar("actor_trust/r3_div", round_kls[2], global_step)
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

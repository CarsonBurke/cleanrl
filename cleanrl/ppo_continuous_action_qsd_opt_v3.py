# qsd_opt_v2: qsd_opt_v1's semantics on the Fisher/KL metric with qsd_bayes_trust_v8's speedups.
# - W_mix base metric dropped: for a pathwise location-scale actor the Fisher is the exact
#   Newton metric, so the trust divergence is Beta KL throughout (v7's radius defaults).
# - Kept from opt_v1: continuous zero-sum Gaussian index z in R^K with Q_z^cal =
#   sum_k w_k(z) Q_k, w = 1/K + c_cal z / sqrt(K-1); gain-basis c_cal; e_full-free SOCP
#   calibration EMAs; base-divergence distillation; da/trace logging.
# - Speed (v8): analytic cached-basis Fisher products (dense z through the odd index head),
#   the minibatch passes collapsed into one pass of S draws with a single actor VJP, forward-
#   mode SALE action Jacobian, hoisted state terms, shared-input critic GEMMs. Every row runs
#   all K heads at shared draws and contracts with its per-row weights w(z).
# - --behavior mean executes the indexed Beta mean mu(s, z) after warmup (draws stay in warmup).
# Parity with opt_v1 (Fisher): tests/test_qsd_opt_v2.py.
# v3: hindsight radius from a lag-free probe-space Kalman/EM posterior over (A/a, B/a) with the
#   truncated-Bayes radius instead of the EMA'd (A/2B)^2 (tests/test_qsd_opt_v3_trust.py); the SOCP
#   kappa/c_epi EMAs keep the raw per-rollout ratios (each is a ratio of EMAs paired with a same-rollout
#   denominator, so filtered inputs would double-smooth); c_cal never consumed them. Also: radius =
#   eps / max(share_ema, 0.25) replaces the share < 0.5 cliff; c_cal's error RMS is centered per rollout
#   (common-mode refit drift is not index spread); z is the centered Gaussian sphere-normalized to
#   ||z|| = sqrt(K-1) (Cov z = I - 11'/K exactly, no 2.5 sigma tails) in rollouts and actor rows.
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
from scipy.special import erfcx
from torch.distributions import Beta
from torch.utils.tensorboard import SummaryWriter

from cleanrl.ppo_continuous_action_q_sale_matched_actor_precision_v46 import (
    Agent,
    TrackingObsNorm,
    ZsActor,
    ZsHostActor,
    avg_l1_norm,
    canonical_observation_pairs,
    beta_kl_descent,
    beta_shapes,
    concentration_vjp,
    exact_beta_kl_dimensions,
    flat_actor,
    lap_huber,
    split_actor,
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
from cleanrl.shared.graph_step import capture_steps
from cleanrl.shared.ppo_loop import explained_variance, gather_metrics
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
    trust_min_kl: float = 0.005
    trust_max_kl: float = 0.5
    metric: Literal["fisher", "socp"] = "socp"
    """socp layers the per-state posterior blocks on top of the Beta Fisher"""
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
    actor_cotangent_rows: int = 81920
    """v8 speed knob: (row x draw x head) critic evaluations per hoisted cotangent chunk"""
    ensemble_states: int = 2048
    index_width: int = 64
    ccal_warmup_updates: int = 2
    """c_cal = 1 until this many hindsight updates"""
    ccal_max: float = 4.0
    """cap on the calibrated index span"""
    dither_samples: int = 4
    behavior: Literal["sample", "mean"] = "sample"
    """rollout action: a Beta draw of the indexed policy, or its mean mu(s, z) (draws in warmup and
    until the first actor update, since the zero-init index head makes mu(s, z) z-independent)"""
    span_z_samples: int = 16
    """fresh z per state for the index/action_rank and index/action_var_share diagnostics"""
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
            x = avg_l1_norm(torch.baddbmm(self.b0[:k, None], sa, self.w0[:k].mT))
            x = F.elu(torch.baddbmm(self.b1[:k, None], torch.cat((x, embeddings), -1), self.w1[:k].mT))
        else:
            # v8: inputs shared by every head run as one (rows, K h) GEMM instead of K expanded
            # copies; w1's [zsa | zs] block likewise (reassociation of the same products).
            h = self.w2.shape[-1]
            sa = torch.cat((state, action), -1)
            x = F.linear(sa, self.w0[:k].reshape(k * h, -1), self.b0[:k].reshape(-1)).view(-1, k, h).transpose(0, 1)
            x = avg_l1_norm(x)
            shared = F.linear(torch.cat((zsa, zs), -1), self.w1[:k, :, h:].reshape(k * h, -1), self.b1[:k].reshape(-1))
            x = F.elu(torch.baddbmm(shared.view(-1, k, h).transpose(0, 1), x, self.w1[:k, :, :h].mT))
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
    """Behavior index per env: z uniform on the sqrt(K-1) sphere in {sum z = 0} (Cov I_K - 11'/K),
    host NumPy RNG, redrawn at each reset."""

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
            u -= u.mean(-1, keepdims=True)
            self.z[rows] = u * (math.sqrt(self.z.shape[1] - 1) / np.linalg.norm(u, axis=-1, keepdims=True))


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


def elu_derivative(x):
    return torch.where(x > 0, torch.ones_like(x), torch.exp(x.clamp_max(0)))


class EnsembleEvaluator:
    """Detached live views of the fixed SALE encoder and the K-head critic, evaluated with
    every state-only term hoisted out of the S action draws.

    EnsembleCritic.forward and Encoder.zsa apply each first layer to [state | action] (and
    w1 to [x | zsa | zs]); splitting those GEMMs by input block is a reassociation. Per state,
    zs, the zsa1 zs-block, w0's state block and w1's zs block are computed once instead of
    once per draw (and per head copy). The zsa action Jacobian comes by forward mode: zsa
    depends on the action only through zsa1's last d columns, so one SALE forward plus d
    tangents replace v7's K per-head encoder copies and their backward passes."""

    def __init__(self, agent):
        self.critic = agent.critic
        self.e = {name: value.detach() for name, value in agent.fixed_encoder.named_parameters()}
        self.c = {name: value.detach() for name, value in agent.critic.named_parameters()}

    def zs(self, state):
        e = self.e
        zs = F.elu(F.linear(state, e["zs1.weight"], e["zs1.bias"]))
        zs = F.elu(F.linear(zs, e["zs2.weight"], e["zs2.bias"]))
        return avg_l1_norm(F.linear(zs, e["zs3.weight"], e["zs3.bias"]))

    def state_terms(self, states):
        """states (R, s) shared by all heads, or (K, R, s) one row set per head."""
        c, e, critic = self.c, self.e, self.critic
        s, z, h = states.shape[-1], self.e["zs3.weight"].shape[0], c["w2"].shape[-1]
        zs = self.zs(states)
        return {
            "zs": zs,
            "zsa_pre": F.linear(zs, e["zsa1.weight"][:, :z], e["zsa1.bias"]),
            "t0": torch.matmul(states, c["w0"][..., :s].mT) + c["b0"][:, None],
            "t1": torch.matmul(zs, c["w1"][..., h + z:].mT) + c["b1"][:, None],
            "ps": states @ critic.prior_s.T,
            "pms": states @ critic.prior_ms.T,
        }

    def zsa(self, terms, action, jacobian=False):
        """zsa at actions (..., S, R, d) for the terms' states; with J (..., S, R, d, z) if asked."""
        e, d = self.e, action.shape[-1]
        x1 = terms["zsa_pre"].unsqueeze(-3) + action @ e["zsa1.weight"][:, -d:].T
        x2 = F.linear(F.elu(x1), e["zsa2.weight"], e["zsa2.bias"])
        zsa = F.linear(F.elu(x2), e["zsa3.weight"], e["zsa3.bias"])
        if not jacobian:
            return zsa
        tangent = elu_derivative(x1).unsqueeze(-2) * e["zsa1.weight"][:, -d:].T
        tangent = elu_derivative(x2).unsqueeze(-2) * (tangent @ e["zsa2.weight"].T)
        return zsa, tangent @ e["zsa3.weight"].T

    def heads(self, terms, action, zsa, centered):
        """Q (K, S, R). action/zsa: (K, S, R, .) per-head copies, or shared (S, R, .).

        centered=False is EnsembleCritic's per-head-input prior (the actor gradient path);
        centered=True its shared-input prior, exactly zero-sum over heads (validation path)."""
        c, critic = self.c, self.critic
        k, h = c["w0"].shape[0], c["w2"].shape[-1]
        z, s = zsa.shape[-1], c["w0"].shape[-1] - action.shape[-1]
        shared = action.dim() == 3
        if centered != shared:
            raise ValueError("the centered prior needs shared inputs; per-head inputs give the uncentered prior")
        lead = (k, *action.shape[-3:-1])
        rows = lambda x: x.reshape(k, -1, x.shape[-1])
        inputs = lambda x: rows(x.expand(k, *x.shape) if shared else x)
        x0 = (inputs(action) @ c["w0"][..., s:].mT).view(*lead, h) + terms["t0"].unsqueeze(1)
        x = avg_l1_norm(x0)
        x1 = rows(x) @ c["w1"][..., :h].mT + inputs(zsa) @ c["w1"][..., h:h + z].mT
        x1 = F.elu(x1.view(*lead, h) + terms["t1"].unsqueeze(1))
        x2 = F.elu(torch.baddbmm(c["b2"][:, None], rows(x1), c["w2"].mT))
        q = torch.baddbmm(c["b3"][:, None, None], x2, c["w3"][:, :, None]).squeeze(-1).view(lead)
        if not critic.prior_coef:
            return q
        mixed = (terms["ps"].unsqueeze(-3) + action @ critic.prior_a.T) * 2**-0.5
        mixed = mixed + terms["pms"].unsqueeze(-3) * (action @ critic.prior_ma.T)
        features = torch.tanh(mixed)
        if shared:
            prior = torch.einsum("srw,kw->ksr", features, critic.prior_readout)
            prior = (prior - prior.mean(0))[:k]
        else:
            prior = (features * critic.prior_readout[:k, None, None]).sum(-1)
        return q + (critic.prior_coef * critic.td_ms.sqrt()) * prior


def divisor_at_most(n, target):
    """Largest divisor of n not above target (>= 1): static chunk shapes, no recompiles."""
    for chunk in range(max(1, min(n, target)), 0, -1):
        if n % chunk == 0:
            return chunk
    return 1


def outer_sum(a, b, chunks):
    """a' b over rows as split-K: per-chunk products summed. A skinny GEMM reducing over
    ~32k rows runs at a quarter of the speed of the batched split on ROCm (hipBLASLt)."""
    if chunks <= 1 or a.shape[0] % chunks:
        return a.T @ b
    return torch.bmm(a.view(chunks, -1, a.shape[-1]).transpose(1, 2), b.view(chunks, -1, b.shape[-1])).sum(0)


class IndexedFisherBasis:
    """Cached forward of IndexedZsActor (tanh arch) at the frozen basis weights, for an
    analytic J' F J v: v7 re-runs the actor's forward inside torch.func.jvp and vjp on every
    CG iteration. The cotangent arithmetic follows beta_fisher_product exactly: fp32 tangents,
    fp64 Beta Fisher blocks (read live, so SOCP's temporary metric swap is honored), fp32 pullback.

    Rows [index_start, rows) carry z != 0; the index head is exactly zero, with zero
    derivatives, at z = 0, so the mean rows skip it."""

    def __init__(self, actor, rows, index_start, device, chunks=32):
        if not (isinstance(actor.trunk, nn.Sequential) and len(actor.trunk) == 2 and isinstance(actor.trunk[1], nn.Tanh)):
            raise ValueError("IndexedFisherBasis supports actor_arch='tanh'")
        self.actor, self.rows, self.start, self.chunks = actor, rows, index_start, chunks
        self.names = tuple(name for name, _ in actor.named_parameters())
        expected = ("stem.0.weight", "stem.0.bias", "trunk.0.weight", "trunk.0.bias", "head.weight", "head.bias",
                    "index.x.weight", "index.x.bias", "index.z.weight", "index.out.weight")
        if self.names != expected:
            raise ValueError(f"unexpected actor parameters {self.names}")
        width, d = actor.stem[0].out_features, actor.head.out_features // 2
        joint_dim, n_index = actor.trunk[0].in_features, rows - index_start
        empty = lambda *shape: torch.empty(*shape, device=device)
        self.width = width
        self.hidden, self.stem_slope, self.trunk, self.trunk_slope = empty(rows, width), empty(rows, width), empty(rows, width), empty(rows, width)
        self.joint = empty(rows, joint_dim)
        self.am, self.ap, self.bm, self.bp = (empty(rows, d) for _ in range(4))
        self.even, self.mask_sum, self.mask_diff = empty(n_index, width), empty(n_index, width), empty(n_index, width)

    @torch.no_grad()
    def load(self, weights, observations, zs, z):
        p = dict(zip(self.names, weights))
        self._observations = observations
        hidden = torch.tanh(F.linear(observations, p["stem.0.weight"], p["stem.0.bias"]))
        joint = torch.cat((hidden, zs), -1)
        trunk = torch.tanh(F.linear(joint, p["trunk.0.weight"], p["trunk.0.bias"]))
        self.hidden.copy_(hidden)
        self.stem_slope.copy_(1 - hidden * hidden)
        self.joint.copy_(joint)
        self.trunk.copy_(trunk)
        self.trunk_slope.copy_(1 - trunk * trunk)
        s = self.start
        hx = F.linear(joint[s:], p["index.x.weight"], p["index.x.bias"])
        u = F.linear(z[s:], p["index.z.weight"])
        plus, minus = ((hx + u) > 0).float(), ((hx - u) > 0).float()
        self.even.copy_(0.5 * (F.relu(hx + u) + F.relu(hx - u)))
        self.mask_sum.copy_(0.5 * (plus + minus))
        self.mask_diff.copy_(0.5 * (plus - minus))
        logits = F.linear(trunk, p["head.weight"], p["head.bias"])
        index = (F.linear(self.even, p["index.out.weight"]).view(len(hx), logits.shape[-1], -1) * z[s:].unsqueeze(-2)).sum(-1)
        logits = torch.cat((logits[:s], logits[s:] + index))
        head = self.actor.beta_head
        d = logits.shape[-1] // 2
        basis = torch.zeros_like(logits)
        for half, (alpha_out, beta_out) in ((0, (self.am, self.bm)), (1, (self.ap, self.bp))):
            basis.zero_()
            basis[:, half * d:(half + 1) * d] = 1
            _, (d_alpha, d_beta) = torch.func.jvp(lambda x: beta_shapes(x, head), (logits,), (basis,))
            alpha_out.copy_(d_alpha)
            beta_out.copy_(d_beta)

    def product(self, weights, z, aa, bb, cross, vector):
        """J' F J vector, F the per-action 2x2 blocks (aa, cross; cross, bb) averaged over rows."""
        p = dict(zip(self.names, weights))
        v = dict(zip(self.names, split_actor(vector.to(weights[0].dtype), weights)))
        s, w, chunks = self.start, self.width, self.chunks
        observations_dh = self.stem_slope * F.linear(self._observations, v["stem.0.weight"], v["stem.0.bias"])
        w2h = p["trunk.0.weight"][:, :w]
        dt = self.trunk_slope * (F.linear(self.joint, v["trunk.0.weight"], v["trunk.0.bias"]) + observations_dh @ w2h.T)
        dl = F.linear(self.trunk, v["head.weight"], v["head.bias"]) + dt @ p["head.weight"].T
        joint_i, dh_i, z_i = self.joint[s:], observations_dh[s:], z[s:]
        wx, wout = p["index.x.weight"], p["index.out.weight"]
        dhx = F.linear(joint_i, v["index.x.weight"], v["index.x.bias"]) + dh_i @ wx[:, :w].T
        du = z_i @ v["index.z.weight"].T
        deven = self.mask_sum * dhx + self.mask_diff * du
        rows_out = self.even @ v["index.out.weight"].T + deven @ wout.T
        n_i, d2 = z_i.shape[0], dl.shape[-1]
        dl = torch.cat((dl[:s], dl[s:] + (rows_out.view(n_i, d2, -1) * z_i.unsqueeze(-2)).sum(-1)))
        dm, dp = dl.chunk(2, -1)
        da = (self.am * dm + self.ap * dp).double()
        db = (self.bm * dm + self.bp * dp).double()
        rows = dl.shape[0]
        ga = ((aa * da + cross * db) / rows).to(dl.dtype)
        gb = ((cross * da + bb * db) / rows).to(dl.dtype)
        g = torch.cat((self.am * ga + self.bm * gb, self.ap * ga + self.bp * gb), -1)
        g_head_w, g_head_b = outer_sum(g, self.trunk, chunks), g.sum(0)
        g_pre2 = (g @ p["head.weight"]) * self.trunk_slope
        g_trunk_w, g_trunk_b = outer_sum(g_pre2, self.joint, chunks), g_pre2.sum(0)
        expanded = (g[s:].unsqueeze(-1) * z_i.unsqueeze(-2)).flatten(1)
        g_out_w = outer_sum(expanded, self.even, chunks)
        g_even = expanded @ wout
        g_hx, g_u = self.mask_sum * g_even, self.mask_diff * g_even
        g_z_w = outer_sum(g_u, z_i, chunks)
        g_x_w, g_x_b = outer_sum(g_hx, joint_i, chunks), g_hx.sum(0)
        g_hidden = g_pre2 @ w2h
        g_hidden = torch.cat((g_hidden[:s], g_hidden[s:] + g_hx @ wx[:, :w]))
        g_pre1 = self.stem_slope * g_hidden
        g_stem_w, g_stem_b = outer_sum(g_pre1, self._observations, chunks), g_pre1.sum(0)
        return flat_actor((g_stem_w, g_stem_b, g_trunk_w, g_trunk_b, g_head_w, g_head_b,
                           g_x_w, g_x_b, g_z_w, g_out_w)).to(vector.dtype)


def beta_reparam_draws(alpha, beta, samples):
    """S clamped Beta draws (S, *alpha.shape) and their pathwise derivatives in (alpha, beta),
    exactly as v7's head_cotangents takes them."""
    with torch.enable_grad():
        alpha_leaf = alpha.detach().expand(samples, *alpha.shape).clone().requires_grad_(True)
        beta_leaf = beta.detach().expand(samples, *beta.shape).clone().requires_grad_(True)
        native = Beta(alpha_leaf, beta_leaf, validate_args=False).rsample().clamp(1e-6, 1 - 1e-6)
        d_alpha, d_beta = torch.autograd.grad(native.sum(), (alpha_leaf, beta_leaf))
    return native.detach(), d_alpha, d_beta


# ---------------------------------------------------------------------------
# Continuous posterior index
# ---------------------------------------------------------------------------
def sample_centered_gaussian_z(shape_prefix, heads, *, device, dtype=torch.float32, generator=None):
    """Uniform on the sphere ||z|| = sqrt(K-1) in {sum z = 0}: centered u ~ N(0, I_K) is isotropic in
    that (K-1)-dim subspace, so the rescaled direction keeps Cov z = I_K - 11'/K exactly, tail-free."""
    u = torch.randn((*shape_prefix, heads), device=device, dtype=dtype, generator=generator)
    u = u - u.mean(-1, keepdim=True)
    return u * (math.sqrt(heads - 1) / torch.linalg.vector_norm(u, dim=-1, keepdim=True).clamp_min(1e-30))


def continuous_span_weights(z, c_cal):
    """w = 1/K + c_cal / sqrt(K-1) * (z - mean z): sums to 1 for any z, Qbar at z = 0."""
    heads = z.shape[-1]
    return 1.0 / heads + (c_cal / math.sqrt(heads - 1)) * (z - z.mean(-1, keepdim=True))


def continuous_span_q(q, z, c_cal):
    """Q_z = sum_k w_k(z) Q_k. Over z ~ N(0, I - 11'/K), Cov_z Q_z = c_cal^2 x the unbiased
    ensemble covariance, jointly over states and actions, and Q_{+z} + Q_{-z} = 2 Qbar."""
    return (continuous_span_weights(z, c_cal) * q).sum(-1)


def gain_c_cal_update(num_ema, den_ema, delta_g, sigma_delta, a_t, decay=0.9):
    """c_cal = EMA[RMS(c(G_hat - G_real)) / a_t] / EMA[RMS(Std_k G_k) / a_t], c(x) = x - mean(x).

    Centering per rollout removes common-mode refit drift, which shifts every state alike and
    is not the per-state disagreement the index spread is calibrated to.

    Normalizing each term by the realized slope a_t cancels Q-scale growth; the ratio of
    EMAs needs no bias correction. Returns (num_ema, den_ema, c_cal) as floats."""
    delta_g = delta_g.double()
    num = float((delta_g - delta_g.mean()).square().mean().sqrt()) / a_t
    den = float(sigma_delta.double().square().mean().sqrt()) / a_t
    num_ema = decay * num_ema + (1 - decay) * num
    den_ema = decay * den_ema + (1 - decay) * den
    return num_ema, den_ema, (num_ema / den_ema if den_ema > 0 else 1.0)


# ---------------------------------------------------------------------------
# Trust divergence: Beta KL
# ---------------------------------------------------------------------------
def physical_mean(alpha, beta):
    """Physical action mean of a Beta on the [-1, 1] box."""
    return 2.0 * alpha / (alpha + beta) - 1.0


def fisher_blocks(alpha, beta):
    common = -torch.polygamma(1, alpha + beta)
    return torch.polygamma(1, alpha) + common, torch.polygamma(1, beta) + common, common


def divergence_dimensions(old_alpha, old_beta, alpha, beta):
    """Per-(s, j) trust divergence KL(old || new) in fp64."""
    a, b, x, y = (value.double() for value in (old_alpha, old_beta, alpha, beta))
    old_total, total = a + b, x + y
    value = (torch.lgamma(x) + torch.lgamma(y) - torch.lgamma(total)
             - torch.lgamma(a) - torch.lgamma(b) + torch.lgamma(old_total)
             + (a - x) * (torch.digamma(a) - torch.digamma(old_total))
             + (b - y) * (torch.digamma(b) - torch.digamma(old_total)))
    return value.clamp_min(0)  # exact_beta_kl's elementwise form, so fisher matches v7


def divergence_states(old, new):
    """Per-state divergence summed over action factors."""
    return divergence_dimensions(*old, *new).sum(-1)


def joint_divergence(old_alpha, old_beta, alpha, beta):
    """State mean of the per-state divergence: the trust region's joint measure."""
    return float(divergence_dimensions(old_alpha, old_beta, alpha, beta).mean(0).sum())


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


def check_trust_args(args):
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
    """Natural step over 2N (state, index) rows in the Beta Fisher metric.

    Rows [0, N) are the mean head (z = 0) on Qbar, with the per-state SOCP metric.
    Rows [N, 2N) are the same states at fresh z ~ N(0, I - 11'/K) on Q_z^cal and the plain
    base metric. The divergence anchors at each row's pre-step policy; the gain check
    scores the mean head only."""

    def __init__(self, agent, args, device):
        self.mean_rows = args.batch_size
        super().__init__(agent, RowArgs(args, 2 * args.batch_size), device)
        args = self.args
        rows = args.batch_size
        self.heads = agent.critic.heads
        self.socp_source = None
        self.socp_report = {}
        self.cotangents = torch.zeros(rows, self.heads, agent.action_dim, 2, device=device, dtype=torch.float64)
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

        self.fisher_basis = IndexedFisherBasis(agent.actor, rows, self.mean_rows, device)

        def product(vector):
            return self.fisher_basis.product(self.base_weights, self.state_z, self.aa, self.bb, self.cross, vector)

        def kl_descent(old_alpha, old_beta):
            return beta_kl_descent(concentrations, self.base_weights, self.basis_alpha, self.basis_beta, old_alpha, old_beta)

        self.fisher_product = graph_compile(product) if args.compile else product
        self.kl_descent = graph_compile(kl_descent) if args.compile else kl_descent
        self.evaluator = EnsembleEvaluator(agent)
        self.draw_values = graph_compile(self._draw_values) if args.compile else self._draw_values
        self.mean_gradients = graph_compile(self._mean_gradients) if args.compile else self._mean_gradients

    def _action_gradients(self, terms, actions, zsa, jacobian):
        """dQ_k/da (K, S, R, d) and Q (K, S, R) with per-head action copies, as v7's
        head_values copies give: the critic's pullback plus the zsa chain through J."""
        k = self.heads
        if actions.dim() == 3:  # shared draws: per-head views; J stays shared (no K x J copy)
            actions, zsa = (x.expand(k, *x.shape) for x in (actions, zsa))
            chain = lambda d_zsa: torch.einsum("srdz,ksrz->ksrd", jacobian, d_zsa)
        else:
            chain = lambda d_zsa: (jacobian @ d_zsa.unsqueeze(-1)).squeeze(-1)
        q, pullback = torch.func.vjp(lambda a, e: self.evaluator.heads(terms, a, e, centered=False), actions, zsa)
        d_action, d_zsa = pullback(torch.ones_like(q))
        return d_action + chain(d_zsa), q

    def _mean_gradients(self, observations, actions):
        """Every head at shared draws: observations (R, s), actions (S, R, d)."""
        terms = self.evaluator.state_terms(observations)
        zsa, jacobian = self.evaluator.zsa(terms, actions, jacobian=True)
        return self._action_gradients(terms, actions, zsa, jacobian)

    def _draw_values(self, observations, actions):
        """All heads (centered prior, as q_twins) at shared draws: (R, s), (S, R, d) -> (K, S, R)."""
        terms = self.evaluator.state_terms(observations)
        return self.evaluator.heads(terms, actions, self.evaluator.zsa(terms, actions), centered=True)

    @torch.no_grad()
    def _load_fisher_basis(self):
        """Re-linearize the base metric at the live actor, keeping the cached zs."""
        for saved, parameter in zip(self.base_weights, self.parameters):
            saved.copy_(parameter)
        alpha, beta = self.concentrations(self.base_weights).double().chunk(2, -1)
        self.basis_alpha.copy_(alpha)
        self.basis_beta.copy_(beta)
        aa, bb, cross = fisher_blocks(alpha, beta)
        self.aa.copy_(aa)
        self.bb.copy_(bb)
        self.cross.copy_(cross)
        self.fisher_basis.load(self.base_weights, self.observations, self.actor_zs, self.state_z)

    def divergence(self, old_alpha, old_beta, alpha, beta):
        return joint_divergence(old_alpha, old_beta, alpha, beta)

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
        moved = (physical_mean(alpha.double(), beta.double())
                 - physical_mean(old_alpha.double(), old_beta.double())).abs()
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
        self._accumulate_gradient()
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
                "joint_kl": joint,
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
        """v7's reference: head k at its own action copy, observations (N, .), actions (K, N, d) -> (N, K)."""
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
            rows_critic = critic_observations.repeat(2, 1)
            zs = agent.actor_encoder.zs(rows_obs)
            anchor_alpha, anchor_beta = (x.clone() for x in self.policy_statistics(rows_obs, zs))
            logprobs = (
                Beta(anchor_alpha, anchor_beta, validate_args=False).log_prob(rows_native) - agent.log_action_scale
            ).sum(-1)
        return self._trust_step(
            rows_obs, rows_native, logprobs, generator, critic_observations=rows_critic,
            old_alpha=anchor_alpha, old_beta=anchor_beta, **kwargs,
        )

    def _cotangent_chunk(self, rows):
        """Rows per chunk so that K heads x S draws x rows stays within actor_cotangent_rows."""
        budget = self.args.actor_cotangent_rows // (self.args.actor_gradient_passes * self.args.pathwise_samples * self.heads)
        return divisor_at_most(rows, max(1, budget))

    @torch.no_grad()
    def _accumulate_gradient(self):
        """gradient_sum, cotangents and metrics_history exactly as opt_v1's passes x minibatches
        loop leaves them: J' cbar / 2N with cbar = sum_k w_k(z) dQ_k, the mean draw cotangents
        of every head, and the row-mean metrics. Every row (z = 0 or a dense z) needs all K
        heads, so mean and indexed rows share one path: K heads on shared draws per row."""
        rows = 2 * self.mean_rows
        samples = self.args.actor_gradient_passes * self.args.pathwise_samples
        alpha, beta = self.policy_statistics(self.observations, self.actor_zs)
        weights = self.row_weights
        q_sum = torch.zeros((), device=alpha.device, dtype=torch.float64)
        chunk = self._cotangent_chunk(rows)
        for start in range(0, rows, chunk):
            stop = start + chunk
            native, d_alpha, d_beta = beta_reparam_draws(alpha[start:stop], beta[start:stop], samples)
            dq, q = self.mean_gradients(self.critic_observations[start:stop], 2 * native - 1)
            g = torch.stack((2 * dq * d_alpha, 2 * dq * d_beta), -1).mean(1)  # (K, rows, d, 2)
            self.cotangents[start:stop].copy_(g.permute(1, 0, 2, 3))
            q_sum += (q * weights[start:stop].T[:, None]).double().sum()
        g_row = (weights.double()[..., None, None] * self.cotangents).sum(1)
        cotangent = (torch.cat((g_row[..., 0], g_row[..., 1]), -1) / rows).to(self.parameters[0].dtype)
        parameters = tuple(p.detach() for p in self.parameters)
        self.gradient_sum.copy_(concentration_vjp(self.concentrations, parameters, cotangent).double())
        distribution = Beta(alpha, beta, validate_args=False)
        entropy = (distribution.entropy() + self.agent.log_action_scale).sum(-1).mean()
        logratio = (distribution.log_prob(self.native_actions) - self.agent.log_action_scale).sum(-1) - self.old_logprobs
        ratio = logratio.exp()
        metrics = torch.stack((
            (-q_sum / (rows * samples)).float(),
            entropy,
            ((ratio - 1) - logratio).mean(),
            ((ratio - 1).abs() > self.args.clip_coef).float().mean(),
        ))
        self.metrics_history.copy_(metrics.double().unsqueeze(0))

    def capture(self):
        """The CG and probe graphs; the gradient is one hoisted pass, not a captured minibatch step."""
        graphs = capture_steps(
            [self._cg_step, self._probe_step],
            optimizers=[],
            state_tensors=[
                self.cg_x, self.cg_residual, self.cg_direction, self.cg_squared, self.cg_initial_squared,
                self.cg_active, self.cg_failed, self.cg_count, self.probe_vector, self.probe_result,
            ],
        )
        if torch.version.hip:
            graphs = [PacedGraph(graph) for graph in graphs]
        self.graphs = [None, *graphs]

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
    def head_draws(self, states, alpha, beta, seed):
        """(count, n, K) fp64 head values at v7's validation draws (same generator stream),
        with the state terms hoisted out of the draws, in budget-sized static chunks."""
        count, n = self.args.actor_validation_samples, states.shape[0]
        self.validation_generator.manual_seed(seed)
        concentration = torch.stack((alpha, beta), -1)[None].expand(count, -1, -1, -1)
        native = torch._sample_dirichlet(concentration, generator=self.validation_generator)[..., 0]
        actions = 2 * native.clamp(1e-6, 1 - 1e-6) - 1
        values = torch.empty(count, n, self.heads, device=states.device, dtype=torch.float64)
        chunk = divisor_at_most(n, self.args.actor_cotangent_rows // (count * self.heads))
        for start in range(0, n, chunk):
            rows = slice(start, start + chunk)
            values[:, rows] = self.draw_values(states[rows], actions[:, rows]).permute(1, 2, 0).double()
        return values

    @torch.no_grad()
    def head_means(self, states, alpha, beta, seed):
        return self.head_draws(states, alpha, beta, seed).mean(0)

    @torch.no_grad()
    def expected_q_gain(self, reference_alpha, reference_beta, candidate_alpha, candidate_beta, seed):
        """Paired Qbar gain of the mean head (rows [0, N)) with common random numbers."""
        count, n = self.args.actor_validation_samples, self.mean_rows
        states = self.critic_observations[:n]
        values = [
            self.head_draws(states, alpha[:n], beta[:n], seed).mean(-1)
            for alpha, beta in ((reference_alpha, reference_beta), (candidate_alpha, candidate_beta))
        ]
        paired = values[1] - values[0]
        return paired.mean(), (paired.var(0, unbiased=True).sum() / count).sqrt() / n

    @staticmethod
    def paired_summary(heads):
        """gain = mean over heads (N,); twin = 0.5|dQ0 - dQ1| (N,); ens = std over heads, K-1 (N,)."""
        return {
            "gain": heads.mean(-1),
            "twin": 0.5 * (heads[:, 0] - heads[:, 1]).abs(),
            "ens": heads.std(-1, unbiased=True),
        }

    @torch.no_grad()
    def paired_stats(self, states, reference, candidate, seed):
        """Per-state paired gains under each live head with common random numbers."""
        return self.paired_summary(self.head_means(states, *candidate, seed) - self.head_means(states, *reference, seed))


# ---------------------------------------------------------------------------------------------
# v3 hindsight radius: lag-free probe-space Kalman / Shumway-Stoffer EM (pure NumPy float64).
# State x_t = (A_t/a_t, B_t/a_t) is the realized gain curve G(r) = A r - B r^2 in units of the
# predicted slope a_t = G_hat / r1. Each rollout measures it twice through a full-rank 2x2 map:
#   z1 = G_full / G_hat = x_A - r1 x_B,   z2 = (r1/rh) G_half / G_hat = x_A - rh x_B,
# so the filter weighs the two probes by their joint noise R instead of inverting the
# ill-conditioned two-point fit, and the EM-learned random-walk Q sets the memory (no fixed EMA
# lag). The radius maximizes E[A r - B r^2 | z, B >= 0] (truncated-Gaussian posterior on B).
# ---------------------------------------------------------------------------------------------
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
    """Causal radius update from the full probe history; `state` carries (Q, R) and the last radius.

    A partial `state` (e.g. {"eps": current radius}) is completed with the defaults above."""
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
    """Re-scores the last accepted round after the next refit.

    Measures realized vs predicted mean-head gain, tracks G(r) = A r - B r^2 (r = sqrt(D) in
    the base divergence) with probe_trust_step on the half and full points, and calibrates
    per-state error predictors. Adapts the radius when `adapt`. Calibrated constants are ratios of EMAs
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
        self.probes = ([], [], [], [])  # z1, z2, r1, rh per hindsight update
        self.kf_state = None
        self.share_ema = None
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
        reference = actor_trainer.head_means(states, *old, seed)  # shared by both pairs (same draws)
        realized = (actor_trainer.head_means(states, *new, seed) - reference).mean(-1)
        g_half = float((actor_trainer.head_means(states, *half, seed) - reference).mean(-1).mean())
        g_hat, g_full = float(predicted["gain"].mean()), float(realized.mean())
        r1, rh = math.sqrt(e_full), math.sqrt(e_half)
        denominator = r1 * rh * (r1 - rh)
        slope = (r1 * r1 * g_half - rh * rh * g_full) / denominator
        penalty = (r1 * g_half - rh * g_full) / denominator
        predicted_slope = g_hat / r1
        slope_ratio, penalty_ratio = slope / predicted_slope, penalty / predicted_slope
        decay = self.args.trust_ema
        for history, value in zip(self.probes, (g_full / g_hat, (r1 / rh) * g_half / g_hat, r1, rh)):
            history.append(value)
        state = {} if self.kf_state is None else self.kf_state
        state["eps"] = self.epsilon
        target, self.kf_state = probe_trust_step(
            *map(np.asarray, self.probes), state,
            eps_min=self.args.trust_min_kl, eps_max=self.args.trust_max_kl, growth=self.args.trust_growth,
        )
        # The mean head's share of the joint (mean + indexed rows) divergence the radius constrains.
        share = e_full / joint_div if joint_div > 0 else 1.0
        self.share_ema = share if self.share_ema is None else decay * self.share_ema + (1 - decay) * share
        if self.adapt:
            self.epsilon = target
            radius = self.epsilon / max(self.share_ema, 0.25)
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
        kf = self.kf_state
        self.report = {
            "trust/g_hat": g_hat,
            "trust/g_real": g_full,
            "trust/g_real_half": g_half,
            "trust/rho": g_full / g_hat,
            "trust/slope_ratio": slope_ratio,
            "trust/penalty_ratio": penalty_ratio,
            "trust/kf_A": float(kf["mu"][0]),
            "trust/kf_B": float(kf["mu"][1]),
            "trust/kf_sB": math.sqrt(float(kf["P"][1, 1])),
            "trust/kf_R11": float(kf["R"][0, 0]),
            "trust/kf_R12": float(kf["R"][0, 1]),
            "trust/kf_R22": float(kf["R"][1, 1]),
            "trust/kf_qA": float(kf["Q"][0, 0]),
            "trust/kf_qB": float(kf["Q"][1, 1]),
            "trust/kf_raw_eps": kf["raw_eps"],
            "trust/kf_nis": kf["nis"],
            "trust/round_div": e_full,
            "trust/half_div": e_half,
            "trust/joint_div": joint_div,
            "trust/mean_div_share": share,
            "trust/mean_div_share_ema": self.share_ema,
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
def action_span_report(agent, observations, z):
    """How the index spreads the executed action: Sigma_s = Cov_z mu(s, z) of the physical Beta mean.

    index/action_rank = E_s[(tr Sigma)^2 / tr(Sigma^2)] in [1, d] (participation rank; NaN rows,
    where the index does not move mu at all, are skipped), and index/action_var_share =
    E_s[tr Sigma / (tr Sigma + sum_j E_z sigma_j^2)], the index's share of the total action variance."""
    samples, rows, heads = z.shape
    zs = agent.actor_encoder.zs(observations)
    alpha, beta = agent.policy(observations.repeat(samples, 1), zs.repeat(samples, 1), z.reshape(-1, heads))
    total = alpha + beta
    mu = (2 * alpha / total - 1).view(samples, rows, -1).double()
    variance = (4 * alpha * beta / (total.square() * (total + 1))).view(samples, rows, -1).double()
    centered = mu - mu.mean(0)
    sigma = torch.einsum("srd,sre->rde", centered, centered) / (samples - 1)
    trace = sigma.diagonal(dim1=-2, dim2=-1).sum(-1)
    trace_sq = sigma.square().sum((-2, -1))
    rank = torch.where(trace_sq > 0, trace.square() / trace_sq.clamp_min(1e-300), torch.nan)
    share = trace / (trace + variance.mean(0).sum(-1))
    return {"index/action_rank": rank.nanmean(), "index/action_var_share": share.mean()}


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
    args = validate_args(check_trust_args(tyro.cli(Args)))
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

        mean_native = np.empty((args.num_envs, d), dtype=np.float32)
        mean_actions = np.empty((args.num_envs, d), dtype=np.float32)

        def act(observations, stochastic=False):
            logits = host_actor(observations, schedule.z)
            behavior_alpha, behavior_beta = beta_concentrations_host(logits, args.beta_head)
            if stochastic or args.behavior == "sample" or actor_trainer.burst_number == 0:
                native, actions = sample_actions(logits, sampling_generator)
            else:
                # The Beta mean in native units, clamped like a draw so logged log-probs stay finite.
                np.divide(behavior_alpha, behavior_alpha + behavior_beta, out=mean_native)
                np.clip(mean_native, 1e-6, 1 - 1e-6, out=mean_native)
                np.multiply(mean_native, high - low, out=mean_actions)
                np.add(mean_actions, low, out=mean_actions)
                native, actions = mean_native, mean_actions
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
                act_fn=lambda obs: act(obs, stochastic=True)[1],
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
            predicted["div"] = divergence_states(old, new)
            trust.record(
                raw,
                batch.fields["env_ids"].flatten(0, 1).clone(),
                old,
                half,
                new,
                joint_divergence(*old, *half),
                joint_divergence(*old, *new),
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
                    "losses/post_update_div": divergence_dimensions(b_alpha, b_beta, alpha, beta).mean(0).sum(),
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
                span_z = sample_centered_gaussian_z(
                    (args.span_z_samples, sub_obs.shape[0]), args.ensemble_heads, device=device, generator=report_generator
                )
                ens_logs.update(gather_metrics(action_span_report(agent, sub_obs, span_z)))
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

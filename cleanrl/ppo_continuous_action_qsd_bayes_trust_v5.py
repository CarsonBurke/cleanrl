# Q-SALE Bayes Trust v5: K-head shared-target critic ensemble + per-state SOCP metric
# (base: v4 hindsight trust; the epinet and indexed policy are dropped).
# - Critic: K TD7 heads as stacked weights on the shared SALE encoder (batched bmm).
#   All heads regress one target y, the base's clipped double from heads 0 and 1 of
#   the target critic. Their differences therefore contract fully each step and track
#   real fitting lag; K = 2 is the base twin exactly. A frozen, action-sensitive prior
#   p_k(s, a) with sum_k p_k = 0, scaled to 0.1 * running td_rms, keeps disagreement
#   alive off-policy. It cancels in Qbar, which the actor and the value use.
# - Actor: per (state, action dim) the K heads give Beta-parameter cotangents g_k.
#   gbar and the unbiased covariance Sigma_g define the block problem
#   max gbar'd - lam_kl/2 d'Id - lam_epi/2 d'Sigma d - kappa ||d||_Sigma, solved by
#   socp_kkt_nu. Its solution becomes the CG metric M = I + (lam_epi + nu)/lam_kl Sigma
#   and the gradient g_eff, which is zero in the deadzone. The exact-KL line search
#   still sets the step length.
# - kappa (curse) and lam_epi (curvature) come from the two-point hindsight fit,
#   divided by the ensemble's predicted gain spread sigma_Delta (std over K, K-1 divisor).
#   They are gated on the ensemble's calibration spearman.
# Hypothesis: the ensemble ranks per-state gain error better than the twin (spearman
# > 0.26), and spending the KL budget where heads agree beats the uniform Fisher step.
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
    ZsHostActor,
    avg_l1_norm,
    canonical_observation_pairs,
    concentration_vjp,
    exact_beta_kl,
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
from cleanrl.shared.ppo_loop import explained_variance, gather_metrics
from cleanrl.shared.rollout_graph import graph_compile
from cleanrl.shared.rollout_transfer import RolloutTransfer
from cleanrl.shared.runtime import configure_runtime
from cleanrl.shared.sampling import beta_concentrations_host, make_beta_sampler
from cleanrl.shared.staggered_envs import compute_phase_offsets, episode_horizon, run_phase_warmup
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


class EnsembleAgent(Agent):
    """The base agent with its twin critic widened to K heads. Heads 0 and 1 are the twin
    the base would build; the new heads and the prior come from a separate RNG stream."""

    def __init__(self, envs, args):
        super().__init__(envs, args)
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(args.seed + 100043)
            self.critic = EnsembleCritic(
                self.state_dim, self.action_dim, args.zs_dim, args.hidden_dim,
                args.ensemble_heads, args.prior_coef, args.prior_width, twin=self.critic,
            )
        self.critic_target = copy.deepcopy(self.critic).requires_grad_(False)


class EnsembleCriticTrainer(HistoryCriticTrainer):
    """Rank-option critic trainer whose target and priorities come from heads 0 and 1
    only, so the base's sampling and targets are unchanged at any K."""

    metric_names = HistoryCriticTrainer.metric_names + ("rank_reversal", "rank_option", "rank_option_after_clip")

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
            q = agent.critic_target(repeated, physical, target_zsa, target_zs, heads=2).view(draws, batch, 2)
            option, reversal = rank_option(q)
            base = q.amin(-1).mean(0)
            next_q = base + option if args.rank_credit else base
            if args.target_range:
                clipped = next_q.clamp(self.min_target, self.max_target)
                clip_fraction = (clipped != next_q).float().mean()
            else:
                clipped, clip_fraction = next_q, torch.zeros((), device=next_q.device)
            bounded_base = base.clamp(self.min_target, self.max_target) if args.target_range else base
            discount = args.gamma * (1 - terminations)
            targets = rewards + discount * clipped[:, None]
            stats = (clip_fraction, reversal.float().mean(), option.mean(), (discount * (clipped - bounded_base)[:, None]).mean())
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
    M = I + (lam_epi + nu)/lam_kl Sigma, g_eff = gbar on active blocks, 0 in the
    deadzone ||gbar||_{Sigma^-1} <= kappa. Rank one (K = 2, Sigma = v v'): the cone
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
    nu, _, active = socp_kkt_nu(H, sigma, gbar, kappa, newton_steps)
    M = fisher + ((lam_epi + nu) / lam_kl)[..., None, None] * sigma
    return M, torch.where(active.unsqueeze(-1), gbar, torch.zeros_like(gbar)), active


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


def beta_kl_states(old, new):
    """Per-state KL(old || new) summed over action factors, fp64."""
    a, b, x, y = (value.double() for value in (*old, *new))
    return torch.distributions.kl_divergence(Beta(a, b, validate_args=False), Beta(x, y, validate_args=False)).sum(-1)


# ---------------------------------------------------------------------------
# Actor
# ---------------------------------------------------------------------------
class EnsembleActorTrainer(PacedActorTrainer):
    """Pathwise natural step on Qbar; with metric=socp, per-state ensemble posterior blocks
    replace the Beta Fisher in the direction solve only (the exact-KL search is unchanged)."""

    def __init__(self, agent, args, device):
        super().__init__(agent, args, device)
        self.heads = agent.critic.heads
        self.socp_source = None
        self.socp_report = {}
        self.cotangents = torch.zeros(args.batch_size, self.heads, agent.action_dim, 2, device=device, dtype=torch.float64)
        self.head_values = graph_compile(self._head_values) if args.compile else self._head_values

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

    def _gradient_step(self):
        if self.args.metric != "socp":
            return super()._gradient_step()
        select = lambda tensor: tensor.index_select(0, self.indices)
        policy_obs, critic_obs = select(self.observations), select(self.critic_observations)
        old_native, old_logprobs, zs = select(self.native_actions), select(self.old_logprobs), select(self.actor_zs)
        samples, n = self.args.pathwise_samples, policy_obs.shape[0]
        alpha, beta = self.agent.policy(policy_obs, zs)
        repeated = critic_obs.repeat(samples, 1)
        g, q = head_cotangents(alpha, beta, lambda actions: self.head_values(repeated, actions), samples, self.heads)
        gbar = g.mean(1)
        cotangent = torch.cat((gbar[..., 0], gbar[..., 1]), -1).detach()
        surrogate = (torch.cat((alpha, beta), -1) * cotangent).sum() / n
        gradient = flat_actor(torch.autograd.grad(surrogate, self.parameters))  # J' gbar / n = grad mean Qbar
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
                -q.mean(),
                entropy,
                ((ratio - 1) - logratio).mean(),
                ((ratio - 1).abs() > self.args.clip_coef).float().mean(),
            ))
            self.metrics_history.add_(metrics.double().unsqueeze(0) / chunks)

    @torch.no_grad()
    def solve(self, gradient, iterations=None):
        # Only the policy-improvement solve (iterations=None) is reshaped; zs_distill's
        # KL descent passes explicit iterations and keeps the pure Beta Fisher.
        if iterations is not None or self.args.metric != "socp" or self.socp_source is None:
            return super().solve(gradient, iterations)
        kappa, lam_q = self.socp_source.socp_parameters()
        q_scale = float(self.agent.critic.td_ms.sqrt())
        lam_epi = lam_q / q_scale if q_scale > 0 else 0.0
        self.socp_report = {"socp/kappa": kappa, "socp/lam_epi": lam_epi, "socp/engaged": 0.0}
        if kappa <= 0 and lam_epi <= 0:
            return super().solve(gradient)
        # lam_kl is the multiplier of the parameter-space problem at the KL limit:
        # sqrt(g'F^-1 g / 2 eps), in units of the unclipped cotangents.
        scale = gradient.norm() / self.gradient_sum.norm().clamp_min(1e-300)
        probe, _, _ = super().solve(gradient, self.args.socp_probe_iterations)
        linear_probe = float(gradient @ probe)
        linear0 = linear_probe / float(scale) ** 2
        limit = self.args.actor_kl_target - self.args.actor_kl_margin
        if not (linear0 > 0 and math.isfinite(linear0)):
            return super().solve(gradient)
        lam_kl = math.sqrt(linear0 / (2 * limit))
        g = self.cotangents
        gbar = g.mean(1)
        centered = g - gbar[:, None]
        sigma = torch.einsum("nkdi,nkdj->ndij", centered, centered) / (self.heads - 1)
        fisher = torch.stack((torch.stack((self.aa, self.cross), -1), torch.stack((self.cross, self.bb), -1)), -2)
        rank_one = math.sqrt(2) * centered[:, 0] if self.heads == 2 else None
        M, g_eff, active = posterior_metric_blocks(
            fisher, sigma, gbar, lam_kl, lam_epi, kappa, rank_one, self.args.socp_newton_steps
        )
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
        # The line search needs the true Fisher quadratic of the new direction.
        self.probe_vector.copy_(direction)
        self.graphs[2].replay()
        trace_fisher = pure[0] + pure[1]
        shrink = trace_fisher / (M[..., 0, 0] + M[..., 1, 1])
        sigma_trace = sigma[..., 0, 0] + sigma[..., 1, 1]
        self.socp_report.update({
            "socp/engaged": 1.0,
            "socp/lam_kl": lam_kl,
            "socp/gamma_mean": float((lam_epi / lam_kl) * (sigma_trace / trace_fisher).mean()),
            "socp/zeroed_frac": float(1 - active.double().mean()),
            "socp/shrink_mean": float(shrink.mean()),
            "socp/shrink_p10": float(shrink.flatten().quantile(0.1)),
            "socp/sigma_over_gbar": float((sigma_trace / gbar.square().sum(-1).clamp_min(1e-300)).median()),
            "socp/linear_ratio": float(gradient @ direction) / max(linear_probe, 1e-300),
        })
        return direction, self.probe_result, residual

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

    Measures realized vs predicted gain, fits G(r) = A r - B r^2 through the half and
    full points, and calibrates per-state error predictors. Adapts the KL radius when
    `adapt`. Calibrates the SOCP multipliers against the ensemble's gain spread
    sigma_rms: kappa = (1 - A/a) G_hat / sigma_rms (first-order curse) and
    lam_epi = 2 B e / sigma_rms^2 (curvature), the latter stored times the critic's
    TD rms so the EMA is invariant to Q-scale growth."""

    def __init__(self, args, adapt):
        self.args, self.adapt, self.epsilon = args, adapt, args.actor_kl_target
        self.base_distill_ratio = args.zs_distill_budget / args.actor_kl_target
        self.slope = self.penalty = 0.0
        self.pending = None
        self.report = {}
        self.updates = 0
        self.kappa_ema = self.lam_ema = self.spearman_ema = 0.0

    def record(self, raw_obs, env_ids, old, half, new, e_half, e_full, predicted, seed):
        if not (e_full > 1.5 * e_half > 0 and math.isfinite(e_full)):
            return
        if not (predicted["gain"].mean() > 0):
            return
        self.pending = (raw_obs, env_ids, old, half, new, e_half, e_full, predicted, seed)

    def socp_parameters(self):
        decay = self.args.trust_ema
        if self.updates < self.args.socp_warmup_updates:
            return 0.0, 0.0
        correction = 1 - decay**self.updates
        if self.spearman_ema / correction <= self.args.calibration_gate:
            return 0.0, 0.0
        return max(0.0, self.kappa_ema / correction), max(0.0, self.lam_ema / correction)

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

    def update(self, actor_trainer, critic_trainer):
        if self.pending is None:
            return
        raw_obs, env_ids, old, half, new, e_half, e_full, predicted, seed = self.pending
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
        decay = self.args.trust_ema
        self.slope = decay * self.slope + (1 - decay) * slope / predicted_slope
        self.penalty = decay * self.penalty + (1 - decay) * penalty / predicted_slope
        if self.adapt:
            growth = self.args.trust_growth
            if self.slope <= 0:
                target = self.epsilon / growth
            elif self.penalty <= 0:
                target = self.epsilon * growth
            else:
                target = min(max((self.slope / (2 * self.penalty)) ** 2, self.epsilon / growth), self.epsilon * growth)
            self.epsilon = min(max(target, self.args.trust_min_kl), self.args.trust_max_kl)
            self.args.actor_kl_target = self.epsilon
            self.args.zs_distill_budget = self.base_distill_ratio * self.epsilon
        predictors = {"ens": predicted["ens"], "twin": predicted["twin"], "step": predicted["kl"].sqrt()}
        delta = predicted["gain"] - realized
        calibration = self.calibration(delta, predictors, "ens")
        sigma_rms = float(predicted["ens"].square().mean().sqrt())
        q_scale = float(critic_trainer.agent.critic.td_ms.sqrt())
        kappa_sample = (1 - slope / predicted_slope) * g_hat / max(sigma_rms, 1e-300)
        lam_sample = 2 * penalty * e_full / max(sigma_rms, 1e-300) ** 2
        self.kappa_ema = decay * self.kappa_ema + (1 - decay) * kappa_sample
        self.lam_ema = decay * self.lam_ema + (1 - decay) * lam_sample * q_scale
        self.spearman_ema = decay * self.spearman_ema + (1 - decay) * calibration["calib/ens_spearman"]
        self.updates += 1
        kappa, lam_q = self.socp_parameters()
        self.report = {
            "trust/g_hat": g_hat,
            "trust/g_real": g_full,
            "trust/g_real_half": g_half,
            "trust/rho": g_full / g_hat,
            "trust/slope_ratio": slope / predicted_slope,
            "trust/penalty_ratio": penalty / predicted_slope,
            "trust/slope_ema": self.slope,
            "trust/penalty_ema": self.penalty,
            "trust/round_kl": e_full,
            "trust/half_kl": e_half,
            "trust/epsilon": self.epsilon,
            "calib/ens_sigma_rms": sigma_rms,
            "calib/ens_spearman_ema": self.spearman_ema / (1 - decay**self.updates),
            "socp/kappa_sample": kappa_sample,
            "socp/lam_epi_sample": lam_sample,
            "socp/kappa_star": kappa,
            "socp/lam_epi_star": lam_q / q_scale if q_scale > 0 else 0.0,
            "socp/gate_open": float(kappa > 0 or lam_q > 0),
            **calibration,
        }
        unit = (predicted["kl"] + 1e-12).sqrt()
        magnitude = delta.abs() / unit
        for name in ("ens", "twin"):
            self.report[f"calib/{name}_slope_spearman"] = spearman(predictors[name] / unit, magnitude)


def main():
    args = validate_args(tyro.cli(Args))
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
        host_actor = ZsHostActor(agent.actor, agent.actor_encoder, args.num_envs)
        low, high = (value.cpu().numpy() for value in (agent.action_low, agent.action_high))
        sample_actions = make_beta_sampler(args.num_envs, d, low, high, parameterization=args.beta_head)
        sampling_generator = np.random.default_rng(args.seed)

        def act(observations):
            logits = host_actor(observations)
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
        timer = PhaseTimer()
        start_time = time.perf_counter()
        suppress = np.zeros(args.num_envs, dtype=bool)
        if horizon:
            phases = compute_phase_offsets(args.num_envs, horizon, args.seed)
            writer.add_text("initial_phase_offsets", ",".join(map(str, phases)))
            warm = run_phase_warmup(
                envs,
                obs_norm=obs_norm,
                rew_norm=rew_norm,
                act_fn=lambda obs: act(obs)[1],
                horizon=horizon,
                phase_offsets=phases,
                seed=args.seed,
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
            predicted["kl"] = beta_kl_states(old, new)
            trust.record(
                raw,
                batch.fields["env_ids"].flatten(0, 1).clone(),
                old,
                half,
                new,
                float(exact_beta_kl(*old, *half)),
                float(exact_beta_kl(*old, *new)),
                predicted,
                seed,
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
            critic_metrics_acc = torch.zeros(len(trainer.metric_names), device=device)
            for rnd in range(args.num_rounds):
                with timer.span("critic"):
                    seg_metrics = trainer.train_segment(steps_per_round, refresh_policy=True)
                    critic_metrics_acc.add_(seg_metrics / float(args.num_rounds))
                with timer.span("update"):
                    last_round = rnd == args.num_rounds - 1
                    if last_round:
                        trust.update(actor_trainer, trainer)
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
            for name, value in ens_logs.items():
                writer.add_scalar(name, value, global_step)
            for name, value in actor_trainer.socp_report.items():
                if math.isfinite(value):
                    writer.add_scalar(name, value, global_step)
            for name, value in trust.report.items():
                if math.isfinite(value):
                    writer.add_scalar(name, value, global_step)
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

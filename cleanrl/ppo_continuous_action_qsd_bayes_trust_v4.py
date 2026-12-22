# Q-SALE Bayes Trust v4: posterior-indexed policy (base: v3 epinet + v2 hindsight trust).
# Per-step Beta noise explores by random walk and is paid for in the score, which is
# the behavior's own return. v4 explores by commitment instead: each env draws one
# posterior index z ~ N(0, I) per episode and acts with pi(a | s, z), greedy for its
# hypothesis Q_z = Qbar + c E(s, a, z). The 16 envs act as concurrent Thompson samples.
# - Actor: base logits + an odd index head on the trunk input [stem(s), zs]. The head
#   is exactly zero at z = 0 (the mean policy) and antisymmetric in z, with zero-init
#   output. The host computes the head in NumPy beside the fused mirror.
# - Each state trains under the z it was collected with, so the old law equals
#   behavior exactly; Fisher, KL and trust act on (s, z_s) pairs.
# - The epinet bootstraps with the hypothesis' own next action pi(. | s', z) and the
#   Qbar change it causes, so Q_z values that hypothesis' policy (odd part).
# - c is an EMA of the hindsight calibration ratio RMS(gain error) / RMS(sigma_Delta),
#   so the hypotheses' spread follows measured critic error, not a picked constant.
# - The mixture over z is probability matching; no tilt temperature is needed. Each
#   hypothesis' Beta may sharpen freely, because exploration lives in z.
# Hypothesis: temporally coherent, uncertainty-scaled exploration beats dithering
# (pathwise) and per-step matching (pm_ce) from 2M on, at a small early cost.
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
    canonical_observation_pairs,
    ZsActor,
    beta_fisher_product,
    beta_kl_descent,
    beta_shapes,
    exact_beta_kl,
    exact_beta_kl_dimensions,
    flat_actor,
    lap_huber,
    make_gae_fn,
    make_training_env,
    normalize_rows,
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
    critic_posterior: Literal["none", "epinet"] = "none"
    direction: Literal["pathwise", "pm_ce", "policy_ids", "indexed"] = "pathwise"
    trust: Literal["fixed", "hindsight", "lcb"] = "fixed"
    trust_ema: float = 0.9
    trust_growth: float = 2.0
    trust_min_kl: float = 0.005
    trust_max_kl: float = 0.5
    metric: Literal["fisher", "socp"] = "fisher"
    zeta_dim: int = 16
    prior_scale: float = 1.0
    epinet_width: int = 64
    epinet_lr: float = 1e-3
    epinet_updates: int = 128
    epinet_batch_size: int = 512
    td_rms_decay: float = 0.99
    posterior_indices: int = 16
    pm_samples: int = 16
    pm_gradient_passes: int = 1
    index_width: int = 64
    dither_states: int = 2048
    dither_samples: int = 4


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


class RankOptionTrainer(HistoryCriticTrainer):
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
            q = agent.critic_target(repeated, physical, target_zsa, target_zs).view(draws, batch, 2)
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
        loss = lap_huber(td, args.min_priority)
        return loss, td.detach(), targets.detach(), prediction.detach(), stats

    def _finish(self, indices, encoder_loss, critic_loss, td, targets, prediction, stats, encoder_norm, critic_norm):
        absolute_td = td.max(1).values
        priorities = absolute_td.clamp_min(self.args.min_priority).pow(self.args.lap_alpha)
        self.buffer.update_priorities(indices, priorities)
        torch.minimum(self.running_min, targets.min(), out=self.running_min)
        torch.maximum(self.running_max, targets.max(), out=self.running_max)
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
# Pure primitives (contract pinned by tests/test_qsd_bayes_trust_v1.py)
# ---------------------------------------------------------------------------
class OddHead(nn.Module):
    """<W_out * even(x, z), z>: exactly odd in z, so antithetic pairs cancel."""

    def __init__(self, in_dim, d_z, width):
        super().__init__()
        self.x = nn.Linear(in_dim, width)
        self.z = nn.Linear(d_z, width, bias=False)
        self.out = nn.Linear(width, d_z, bias=False)

    def forward(self, x, z):
        h, u = self.x(x), self.z(z)
        even = 0.5 * (F.relu(h + u) + F.relu(h - u))
        return (self.out(even) * z).sum(-1)


class SplitOddHead(nn.Module):
    """Odd head whose hidden layer separates state and action paths.

    h = (W_s LN(s) + W_a a) / sqrt(2) + (W_ms LN(s)) * (W_ma a) at equal-variance init, so
    action contrasts carry comparable variance to state offsets (a single Linear over
    cat(s, a) put ~99% of the prior into a state-only offset that cancels in every
    contrast). The z construction is unchanged, so E(s, a, -z) = -E(s, a, z) exactly."""

    def __init__(self, state_dim, action_dim, d_z, width):
        super().__init__()
        self.s = nn.Linear(state_dim, width)
        self.a = nn.Linear(action_dim, width, bias=False)
        self.ms = nn.Linear(state_dim, width, bias=False)
        self.ma = nn.Linear(action_dim, width, bias=False)
        for layer, fan in ((self.s, state_dim), (self.a, action_dim), (self.ms, state_dim), (self.ma, action_dim)):
            nn.init.normal_(layer.weight, std=fan**-0.5)
        nn.init.zeros_(self.s.bias)
        self.z = nn.Linear(d_z, width, bias=False)
        self.out = nn.Linear(width, d_z, bias=False)
        self.state_dim = state_dim

    def forward(self, state, action, z):
        s = F.layer_norm(state, (self.state_dim,))
        h = (self.s(s) + self.a(action)) * 2**-0.5 + self.ms(s) * self.ma(action)
        u = self.z(z)
        even = 0.5 * (F.relu(h + u) + F.relu(h - u))
        return (self.out(even) * z).sum(-1)


class OddEpinet(nn.Module):
    """Learned split head on [state, extra] x action plus a frozen split prior on state x action.

    x = cat(state (state_dim), action (action_dim), extra); extra (e.g. sg zsa) joins the
    learned state path. x and z broadcast, so (1, N, in) x (M, 1, d_z) evaluates M indices.
    `scale` is a buffer so the trainer can track Q's scale."""

    def __init__(self, state_dim, action_dim, extra_dim=0, d_z=16, width=64, prior_scale=1.0):
        super().__init__()
        self.state_dim, self.action_dim = state_dim, action_dim
        self.learned = SplitOddHead(state_dim + extra_dim, action_dim, d_z, width)
        nn.init.zeros_(self.learned.out.weight)
        self.prior = SplitOddHead(state_dim, action_dim, d_z, width).requires_grad_(False)
        self.register_buffer("scale", torch.tensor(float(prior_scale)))

    def forward(self, x, z):
        cut = self.state_dim + self.action_dim
        state, action, extra = x[..., : self.state_dim], x[..., self.state_dim : cut], x[..., cut:]
        return self.learned(torch.cat((state, extra), -1), action, z) + self.scale * self.prior(state, action, z)


def solve_pm_ce_eta(q, eps, iters=40):
    """eta with KL(softmax(q/eta) || uniform) = eps per row, by bisection on log(range/eta)."""
    k = q.shape[-1]
    spread = q.amax(-1) - q.amin(-1)
    flat = spread <= 0
    unit = (q - q.amax(-1, keepdim=True)) / torch.where(flat, torch.ones_like(spread), spread).unsqueeze(-1)
    eps = torch.as_tensor(eps, device=q.device, dtype=q.dtype)
    low = torch.full_like(spread, math.log(1e-6))
    high = torch.full_like(spread, math.log(1e6))
    for _ in range(iters):
        middle = 0.5 * (low + high)
        log_p = torch.log_softmax(middle.exp().unsqueeze(-1) * unit, -1)
        kl = (log_p.exp() * log_p).sum(-1) + math.log(k)
        above = kl > eps
        high = torch.where(above, middle, high)
        low = torch.where(above, low, middle)
    u = (0.5 * (low + high)).exp()
    return torch.where(flat, torch.ones_like(spread), spread / u)


def pm_ce_weights(q, eta):
    return torch.softmax(q / eta.unsqueeze(-1), -1)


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


def gain_lcb_objective(g_hat, sigma_delta, kappa, c_cal2):
    return g_hat - kappa * sigma_delta - 0.5 * c_cal2 * sigma_delta * sigma_delta


def hindsight_update(kappa, c_cal2, g_hat, g_real, sigma_delta):
    error = (g_hat - g_real) / max(sigma_delta, 1e-6)
    kappa = max(0.0, 0.9 * kappa + 0.1 * error)
    return kappa, 0.9 * c_cal2 + 0.1 * (error - kappa) ** 2


def spearman(x, y):
    rx = x.argsort().argsort().double()
    ry = y.argsort().argsort().double()
    rx, ry = rx - rx.mean(), ry - ry.mean()
    return float((rx * ry).sum() / (rx.norm() * ry.norm()).clamp_min(1e-300))


# ---------------------------------------------------------------------------
# Epinet critic posterior
# ---------------------------------------------------------------------------
class ContextBuffer(RecencyLAPBuffer):
    """Adds a persistent N(0, I) context per row: fixed wild-bootstrap signs sign(c_i . z)."""

    def __init__(self, *args, zeta_dim, **kwargs):
        super().__init__(*args, **kwargs)
        self.context = torch.randn(self.capacity, zeta_dim, device=self.data.device)

    @torch.no_grad()
    def add(self, fields, terminations, truncations):
        super().add(fields, terminations, truncations)
        self.context[self.last_slot_start : self.last_slot_start + self.batch_size].normal_()


class EpinetTrainer:
    """Wild-bootstrap Bellman epinet over the twin critic, in its own captured step."""

    def __init__(self, agent, critic_trainer, buffer, args, device):
        self.agent, self.critic, self.buffer, self.args = agent, critic_trainer, buffer, args
        self.epinet = OddEpinet(agent.state_dim, agent.action_dim, args.zs_dim, args.zeta_dim, args.epinet_width, args.prior_scale).to(device)
        self.target = copy.deepcopy(self.epinet).requires_grad_(False)
        self.optimizer = torch.optim.Adam(self.epinet.learned.parameters(), lr=args.epinet_lr, fused=True)
        self.td_square = torch.ones((), device=device)
        self.loss_sum = torch.zeros((), device=device)
        self.graph = None

    def features(self, raw, actions, zsa):
        return torch.cat((raw.asinh(), actions, zsa), -1)

    def _step(self):
        agent, args, buffer, critic = self.agent, self.args, self.buffer, self.critic
        uniforms = torch.rand(args.epinet_batch_size, device=self.td_square.device)
        indices = torch.minimum((uniforms * (buffer.last + 1)).long(), buffer.last)
        rows = buffer.data[indices]
        obs, actions, next_obs, rewards, terminations = normalize_rows(
            rows, buffer.fields, critic.obs_means, critic.obs_scales, critic.reward_scales
        )
        raw, raw_next = rows[:, buffer.fields["raw_observations"]], rows[:, buffer.fields["raw_next"]]
        with torch.no_grad():
            native = Beta(critic.cached_alpha[indices], critic.cached_beta[indices], validate_args=False).sample()
            next_actions = 2 * native.clamp(1e-6, 1 - 1e-6) - 1
            next_zs = critic.cached_target_zs[indices]
            next_zsa = agent.fixed_encoder_target.zsa(next_zs, next_actions)
            successor = agent.critic_target(next_obs, next_actions, next_zsa, next_zs).amin(-1)
            if args.target_range:
                successor = successor.clamp(critic.min_target, critic.max_target)
            target_zs = agent.fixed_encoder_target.zs(obs)
            current = agent.critic_target(obs, actions, agent.fixed_encoder_target.zsa(target_zs, actions), target_zs).mean(-1)
            discount = args.gamma * (1 - terminations.squeeze(-1))
            td = rewards.squeeze(-1) + discount * successor - current
            self.td_square.lerp_(td.square().mean(), 1 - args.td_rms_decay)
            self.epinet.scale.copy_(args.prior_scale * self.td_square.sqrt())
            z = torch.randn(args.epinet_batch_size, args.zeta_dim, device=td.device)
            signs = torch.sign((buffer.context[indices] * z).sum(-1))
            label = discount * self.target(self.features(raw_next, next_actions, next_zsa), z) + signs * td
        prediction = self.epinet(self.features(raw, actions, critic.cached_zsa[indices]), z)
        loss = F.mse_loss(prediction, label)
        self.optimizer.zero_grad(set_to_none=False)
        loss.backward()
        self.optimizer.step()
        self.loss_sum.add_(loss.detach())

    def train(self, steps):
        if self.graph is None:
            (graph,) = capture_steps(
                [self._step], optimizers=[self.optimizer], state_tensors=[self.td_square, self.loss_sum, self.epinet.scale]
            )
            self.graph = PacedGraph(graph) if torch.version.hip else graph
        self.loss_sum.zero_()
        for _ in range(steps):
            self.graph.replay()
        return self.loss_sum / steps

    @torch.no_grad()
    def sync(self):
        torch._foreach_copy_(list(self.target.parameters()) + [self.target.scale], list(self.epinet.parameters()) + [self.epinet.scale])


class BayesCriticTrainer(RankOptionTrainer):
    epinet_sync = None

    def hard_update(self, *, refresh_policy: bool = False):
        super().hard_update(refresh_policy=refresh_policy)
        if self.epinet_sync is not None:
            self.epinet_sync()


# ---------------------------------------------------------------------------
# Actor
# ---------------------------------------------------------------------------
PM_METRICS = ("pm/eta_over_range", "pm/p_max", "pm/epistemic_std", "pm/q_range")


class BayesTrustActorTrainer(PacedActorTrainer):
    def __init__(self, agent, args, device, epinet=None):
        super().__init__(agent, args, device)
        self.epinet = epinet
        self.raw_observations = torch.empty_like(self.observations)
        if epinet is None:
            return
        self.epi_parameters = {name: value.detach() for name, value in epinet.named_parameters()}
        self.epi_buffers = {name: value.detach() for name, value in epinet.named_buffers()}
        self.z_anti = torch.zeros(args.posterior_indices, args.zeta_dim, device=device)
        self.pm_eps = torch.full((), args.actor_kl_target, device=device, dtype=torch.float64)
        self.refresh_indices()
        if args.direction == "pm_ce":
            self.metrics_history = torch.zeros(1, 4 + len(PM_METRICS), device=device, dtype=torch.float64)
            self.pm_objective = graph_compile(self.pm_ce_loss) if args.compile else self.pm_ce_loss

    @torch.no_grad()
    def refresh_indices(self):
        half = torch.randn(self.args.posterior_indices // 2, self.args.zeta_dim, device=self.z_anti.device)
        self.z_anti.copy_(torch.cat((half, -half)))

    def set_rollout_context(self, raw_observations, kl_target, refresh):
        with torch.no_grad():
            self.raw_observations.copy_(raw_observations)
            if self.epinet is not None:
                self.pm_eps.fill_(kl_target)
                if refresh:
                    self.refresh_indices()

    def epistemic(self, raw, actions, zsa):
        """E(s, a, z_m) for all M antithetic indices: (M, N). Online epinet, detached weights."""
        x = torch.cat((raw.asinh(), actions, zsa.detach()), -1)
        return torch.func.functional_call(self.epinet, (self.epi_parameters, self.epi_buffers), (x[None], self.z_anti[:, None]))

    def q_twins(self, observations, actions):
        zs = self.agent.fixed_encoder.zs(observations)
        zsa = self.agent.fixed_encoder.zsa(zs, actions)
        view = self.critic_view
        q = torch.func.functional_call(self.agent.critic, (view.parameters, view.buffers), (observations, actions, zsa, zs))
        return q, zsa

    def pm_ce_loss(self, policy_obs, critic_obs, raw_obs, old_native, old_logprobs, zs):
        agent, k = self.agent, self.args.pm_samples
        alpha, beta = agent.policy(policy_obs, zs)
        distribution = Beta(alpha, beta, validate_args=False)
        native = distribution.rsample((k,)).clamp(1e-6, 1 - 1e-6)
        _, batch, dim = native.shape
        actions = (2 * native - 1).reshape(k * batch, dim)
        q, zsa = self.q_twins(critic_obs.repeat(k, 1), actions)
        epistemic = self.epistemic(raw_obs.repeat(k, 1), actions, zsa)
        q_z = (q.mean(-1)[None] + epistemic).view(-1, k, batch).transpose(1, 2)  # (M, B, K)
        with torch.no_grad():
            frozen = q_z.detach().double()
            eta = solve_pm_ce_eta(frozen, self.pm_eps)
            weights = pm_ce_weights(frozen, eta)
            spread = frozen.amax(-1) - frozen.amin(-1)
        loss = -(weights.to(q_z.dtype) * q_z).sum(-1).mean()
        with torch.no_grad():
            entropy = (distribution.entropy() + agent.log_action_scale).sum(-1).mean()
            logratio = (distribution.log_prob(old_native) - agent.log_action_scale).sum(-1) - old_logprobs
            ratio = logratio.exp()
            metrics = torch.stack((
                loss.detach().double(),
                entropy.double(),
                ((ratio - 1) - logratio).mean().double(),
                ((ratio - 1).abs() > self.args.clip_coef).double().mean(),
                (eta / spread.clamp_min(1e-12)).mean(),
                weights.amax(-1).mean(),
                epistemic.detach().double().std(0).mean(),
                spread.mean(),
            ))
        return loss, metrics

    def _gradient_step(self):
        if self.args.direction != "pm_ce":
            return super()._gradient_step()
        select = lambda tensor: tensor.index_select(0, self.indices)
        loss, metrics = self.pm_objective(
            select(self.observations), select(self.critic_observations), select(self.raw_observations),
            select(self.native_actions), select(self.old_logprobs), select(self.actor_zs),
        )
        gradient = flat_actor(torch.autograd.grad(loss, self.parameters))
        chunks = self.args.actor_gradient_passes * (self.args.batch_size // self.args.minibatch_size)
        with torch.no_grad():
            self.gradient_sum.add_(gradient.double(), alpha=-1 / chunks)
            self.metrics_history.add_(metrics.unsqueeze(0) / chunks)

    @torch.no_grad()
    def paired_stats(self, states, raw_states, reference, candidate, seed, *, with_epinet=False):
        """Per-state paired gains under the live critic with common random numbers.

        Returns gain (N,), twin disagreement 0.5|dQ1 - dQ2| (N,), and, if asked,
        the epinet gain std sqrt(mean_m (mean_draws dE_m)^2) (N,)."""
        count, n, chunk = self.args.actor_validation_samples, states.shape[0], self.args.actor_validation_batch_size
        twins = torch.zeros(n, 2, device=states.device, dtype=torch.float64)
        epistemic = torch.zeros(self.args.posterior_indices, n, device=states.device, dtype=torch.float64) if with_epinet else None
        for sign, (alpha, beta) in ((-1.0, reference), (1.0, candidate)):
            self.validation_generator.manual_seed(seed)
            concentration = torch.stack((alpha, beta), -1)[None].expand(count, -1, -1, -1)
            native = torch._sample_dirichlet(concentration, generator=self.validation_generator)[..., 0]
            actions = 2 * native.clamp(1e-6, 1 - 1e-6) - 1
            for draw in range(count):
                for start in range(0, n, chunk):
                    rows = slice(start, start + chunk)
                    q, zsa = self.validation_twins(states[rows], actions[draw, rows])
                    twins[rows].add_(q.double(), alpha=sign / count)
                    if with_epinet:
                        e = self.validation_epistemic(raw_states[rows], actions[draw, rows], zsa)
                        epistemic[:, rows].add_(e.double(), alpha=sign / count)
        result = {"gain": twins.mean(-1), "twin": 0.5 * (twins[:, 0] - twins[:, 1]).abs()}
        if with_epinet:
            result["sigma"] = epistemic.square().mean(0).sqrt()
        return result

    def paired_gain(self, states, reference, candidate, seed):
        return float(self.paired_stats(states, None, reference, candidate, seed)["gain"].mean())

    def capture(self):
        if not hasattr(self, "validation_twins"):
            self.validation_twins = graph_compile(self.q_twins) if self.args.compile else self.q_twins
            if self.epinet is not None:
                self.validation_epistemic = graph_compile(self.epistemic) if self.args.compile else self.epistemic
        super().capture()


def beta_kl_states(old, new):
    """Per-state KL(old || new) summed over action factors, fp64."""
    a, b, x, y = (value.double() for value in (*old, *new))
    return torch.distributions.kl_divergence(Beta(a, b, validate_args=False), Beta(x, y, validate_args=False)).sum(-1)


class HindsightTrust:
    """Re-scores the last accepted round after the next refit.

    Always measures realized vs predicted gain and per-state calibration of three
    error predictors; adapts the per-round KL radius only when `adapt`."""

    def __init__(self, args, adapt):
        self.args, self.adapt, self.epsilon = args, adapt, args.actor_kl_target
        self.base_distill_ratio = args.zs_distill_budget / args.actor_kl_target
        self.slope = self.penalty = 0.0
        self.pending = None
        self.report = {}
        self.version = 0

    def record(self, raw_obs, env_ids, old, half, new, e_half, e_full, predicted, seed):
        if not (e_full > 1.5 * e_half > 0 and math.isfinite(e_full)):
            return
        if not (predicted["gain"].mean() > 0):
            return
        self.pending = (raw_obs, env_ids, old, half, new, e_half, e_full, predicted, seed)

    def calibration(self, delta, predictors):
        report, magnitude = {}, delta.abs()
        rms = delta.square().mean().sqrt()
        for name, prediction in predictors.items():
            order = prediction.argsort()
            fifth = max(1, len(order) // 5)
            top, bottom = delta[order[-fifth:]], delta[order[:fifth]]
            report[f"calib/{name}_spearman"] = spearman(prediction, magnitude)
            report[f"calib/{name}_scale_ratio"] = float(rms / prediction.square().mean().sqrt().clamp_min(1e-300))
            report[f"calib/{name}_bin_ratio"] = float(top.square().mean().sqrt() / bottom.square().mean().sqrt().clamp_min(1e-300))
        if "epinet" in predictors:
            sigma = predictors["epinet"]
            order = sigma.argsort()
            pred, emp = [], []
            for b, rows in enumerate(order.chunk(5), 1):
                pred.append(float(sigma[rows].square().mean().sqrt()))
                emp.append(float(delta[rows].square().mean().sqrt()))
                report[f"calib/bin{b}_pred_std"], report[f"calib/bin{b}_emp_rmse"] = pred[-1], emp[-1]
            p, e = np.asarray(pred), np.asarray(emp)
            report["calib/slope"] = float(np.polyfit(p, e, 1)[0]) if np.ptp(p) > 0 else math.nan
            s, m = sigma - sigma.mean(), magnitude - magnitude.mean()
            report["calib/corr"] = float((s * m).sum() / (s.norm() * m.norm()).clamp_min(1e-300))
        return report

    def update(self, actor_trainer, critic_trainer):
        if self.pending is None:
            return
        raw_obs, env_ids, old, half, new, e_half, e_full, predicted, seed = self.pending
        self.pending = None
        states, _ = canonical_observation_pairs(raw_obs, raw_obs, env_ids, critic_trainer.obs_means, critic_trainer.obs_scales)
        realized = actor_trainer.paired_stats(states, raw_obs, old, new, seed)["gain"]
        g_half = float(actor_trainer.paired_stats(states, raw_obs, old, half, seed)["gain"].mean())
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
        predictors = {"twin": predicted["twin"], "step": predicted["kl"].sqrt()}
        if "sigma" in predicted:
            predictors["epinet"] = predicted["sigma"]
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
            **self.calibration(predicted["gain"] - realized, predictors),
        }
        unit = (predicted["kl"] + 1e-12).sqrt()
        magnitude = (predicted["gain"] - realized).abs() / unit
        for name in ("epinet", "twin"):
            if name in predictors:
                self.report[f"calib/{name}_slope_spearman"] = spearman(predictors[name] / unit, magnitude)
        self.version += 1


# ---------------------------------------------------------------------------
# Posterior-indexed policy
# ---------------------------------------------------------------------------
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
    """ZsActor plus an odd posterior-index head on the trunk input [stem(s), zs]."""

    def __init__(self, state_dim, action_dim, args):
        super().__init__(state_dim, action_dim, args)
        self.index = IndexHead(args.actor_width + args.zs_dim, args.zeta_dim, args.index_width, 2 * action_dim)

    def forward(self, observations, zs, z=None):
        joint = torch.cat((self.stem(observations), zs), -1)
        logits = self.head(self.trunk(joint))
        return logits if z is None else logits + self.index(joint, z)


class IndexedAgent(Agent):
    def __init__(self, envs, args):
        super().__init__(envs, args)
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


class IndexSchedule:
    """One posterior index per env, redrawn exactly when that env's episode ends."""

    def __init__(self, num_envs, d_z, seed):
        self.rng = np.random.default_rng(seed)
        self.current = self.rng.standard_normal((num_envs, d_z)).astype(np.float32)

    def redraw(self, rows):
        rows = np.asarray(rows)
        if rows.dtype == bool:
            rows = np.flatnonzero(rows)
        if len(rows):
            self.current[rows] = self.rng.standard_normal((len(rows), self.current.shape[1])).astype(np.float32)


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


INDEX_METRICS = ("index/epistemic_abs", "index/q_bar")


class IndexedActorTrainer(BayesTrustActorTrainer):
    """Pathwise natural step on E_{a ~ pi(.|s, z_s)} [Qbar + c E(s, a, z_s)] over (s, z_s) pairs."""

    def __init__(self, agent, args, device, epinet):
        super().__init__(agent, args, device, epinet)
        self.state_z = torch.zeros(args.batch_size, args.zeta_dim, device=device)
        self.epi_scale = torch.ones((), device=device)
        self.metrics_history = torch.zeros(1, 4 + len(INDEX_METRICS), device=device, dtype=torch.float64)

        def indexed_policy(observations, zs, z):
            return agent.policy(observations, zs, z)

        compiled = graph_compile(indexed_policy) if args.compile else indexed_policy
        self.policy_statistics = lambda observations, zs=None: compiled(
            observations, self.actor_zs if zs is None else zs, self.state_z
        )
        names = tuple(name for name, _ in agent.actor.named_parameters())

        def concentrations(weights):
            logits = torch.func.functional_call(agent.actor, dict(zip(names, weights)), (self.observations, self.actor_zs, self.state_z))
            return torch.cat(beta_shapes(logits, agent.actor.beta_head), -1)

        self.concentrations = concentrations

        def product(vector):
            return beta_fisher_product(concentrations, self.base_weights, self.aa, self.bb, self.cross, vector)

        def kl_descent(old_alpha, old_beta):
            return beta_kl_descent(concentrations, self.base_weights, self.basis_alpha, self.basis_beta, old_alpha, old_beta)

        self.fisher_product = graph_compile(product) if args.compile else product
        self.kl_descent = graph_compile(kl_descent) if args.compile else kl_descent
        self.indexed_objective = graph_compile(self.indexed_loss) if args.compile else self.indexed_loss

        def mean_policy(observations, zs):
            return agent.policy(observations, zs, None)

        self.mean_policy = graph_compile(mean_policy) if args.compile else mean_policy
        self.mean_reference = None

    def load_z(self, z):
        with torch.no_grad():
            self.state_z.copy_(z)

    def train_rollout(self, observations, native_actions, old_logprobs, generator, *, old_alpha=None, old_beta=None, **kwargs):
        """Anchor KL/Fisher at the pre-step policy at (s, z_s); score gains at z = 0."""
        with torch.no_grad():
            zs = self.agent.actor_encoder.zs(observations)
            self.mean_reference = tuple(x.clone() for x in self.mean_policy(observations, zs))
            anchor_alpha, anchor_beta = (x.clone() for x in self.policy_statistics(observations, zs))
        return super().train_rollout(
            observations, native_actions, old_logprobs, generator, old_alpha=anchor_alpha, old_beta=anchor_beta, **kwargs
        )

    @torch.no_grad()
    def expected_q_gain(self, reference_alpha, reference_beta, candidate_alpha, candidate_beta, seed):
        alpha, beta = self.mean_policy(self.observations, self.actor_zs)
        return super().expected_q_gain(*self.mean_reference, alpha, beta, seed)

    def epistemic_rows(self, raw, actions, zsa, z):
        x = torch.cat((raw.asinh(), actions, zsa.detach()), -1)
        return torch.func.functional_call(self.epinet, (self.epi_parameters, self.epi_buffers), (x, z))

    def indexed_loss(self, policy_obs, critic_obs, raw_obs, old_native, old_logprobs, zs, z):
        agent, count = self.agent, self.args.pathwise_samples
        alpha, beta = agent.policy(policy_obs, zs, z)
        distribution = Beta(alpha, beta, validate_args=False)
        native = distribution.rsample((count,)).clamp(1e-6, 1 - 1e-6)
        _, batch, dim = native.shape
        actions = (2 * native - 1).reshape(count * batch, dim)
        q, zsa = self.q_twins(critic_obs.repeat(count, 1), actions)
        epistemic = self.epistemic_rows(raw_obs.repeat(count, 1), actions, zsa, z.repeat(count, 1))
        q_bar = q.mean(-1)
        loss = -(q_bar + self.epi_scale * epistemic).mean()
        with torch.no_grad():
            entropy = (distribution.entropy() + agent.log_action_scale).sum(-1).mean()
            logratio = (distribution.log_prob(old_native) - agent.log_action_scale).sum(-1) - old_logprobs
            ratio = logratio.exp()
            metrics = torch.stack((
                loss.detach().double(),
                entropy.double(),
                ((ratio - 1) - logratio).mean().double(),
                ((ratio - 1).abs() > self.args.clip_coef).double().mean(),
                (self.epi_scale * epistemic).detach().abs().mean().double(),
                q_bar.detach().mean().double(),
            ))
        return loss, metrics

    def _gradient_step(self):
        select = lambda tensor: tensor.index_select(0, self.indices)
        loss, metrics = self.indexed_objective(
            select(self.observations), select(self.critic_observations), select(self.raw_observations),
            select(self.native_actions), select(self.old_logprobs), select(self.actor_zs), select(self.state_z),
        )
        gradient = flat_actor(torch.autograd.grad(loss, self.parameters))
        chunks = self.args.actor_gradient_passes * (self.args.batch_size // self.args.minibatch_size)
        with torch.no_grad():
            self.gradient_sum.add_(gradient.double(), alpha=-1 / chunks)
            self.metrics_history.add_(metrics.unsqueeze(0) / chunks)


@torch.no_grad()
def dither_report(agent, observations, critic_observations, z, samples):
    """Q-cost of acting stochastically, for the mean head and the indexed heads, and the z spread."""
    report, modes = {}, {}
    for name, index in (("mean_head", None), ("indexed", z)):
        alpha, beta = agent.policy(observations, None, index)
        mode = 2 * ((alpha - 1) / (alpha + beta - 2).clamp_min(1e-6)).clamp(0, 1) - 1
        modes[name] = mode
        point = agent.q_values(critic_observations, mode).mean(-1)
        native = Beta(alpha, beta, validate_args=False).sample((samples,)).clamp(1e-6, 1 - 1e-6)
        repeated = critic_observations.repeat(samples, 1)
        sampled = agent.q_values(repeated, (2 * native - 1).reshape(-1, mode.shape[-1])).mean(-1).view(samples, -1).mean(0)
        report[f"dither/{name}"] = (point - sampled).mean()
    report["dither/z_mode_spread"] = (modes["indexed"] - modes["mean_head"]).norm(dim=-1).mean()
    return report


def main():
    args = validate_args(tyro.cli(Args))
    if args.metric != "fisher" or args.trust == "lcb" or args.direction == "policy_ids":
        raise ValueError("v4 implements pathwise/pm_ce/indexed directions with fixed/hindsight trust and the Fisher metric")
    indexed = args.direction == "indexed"
    if indexed and args.critic_posterior != "epinet":
        raise ValueError("the indexed policy needs the epinet posterior")
    if indexed and args.num_steps % 2:
        raise ValueError("antithetic actor indices pair consecutive steps; num_steps must be even")
    if args.direction == "pm_ce":
        if args.critic_posterior != "epinet":
            raise ValueError("pm_ce needs the epinet posterior")
        args.actor_gradient_passes = args.pm_gradient_passes
    if args.posterior_indices % 2:
        raise ValueError("posterior_indices must be even (antithetic pairs)")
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
        agent = (IndexedAgent if indexed else Agent)(envs, args).to(device)
        posterior = args.critic_posterior == "epinet"
        buffer_args = (args.history_span, args.batch_size, args.history_decay, agent.state_dim, agent.action_dim, device)
        buffer = ContextBuffer(*buffer_args, zeta_dim=args.zeta_dim) if posterior else RecencyLAPBuffer(*buffer_args)
        trainer = BayesCriticTrainer(agent, buffer, args, device)
        epinet = EpinetTrainer(agent, trainer, buffer, args, device) if posterior else None
        if posterior:
            trainer.epinet_sync = epinet.sync
        actor_trainer = (
            IndexedActorTrainer(agent, args, device, epinet.epinet)
            if indexed
            else BayesTrustActorTrainer(agent, args, device, epinet.epinet if posterior else None)
        )
        index_generator = torch.Generator(device=device).manual_seed(args.seed + 3)
        calibration_version = 0
        trust = HindsightTrust(args, adapt=args.trust == "hindsight") if args.trust == "hindsight" or posterior else None
        actor_trainer._last_distill_tau = 0.0
        expected_value = graph_compile(agent.get_value) if args.compile else agent.get_value
        policy_statistics = graph_compile(agent.policy) if args.compile else agent.policy

        gae_fn = make_gae_fn(args)
        obs_shape = envs.single_observation_space.shape
        d = agent.action_dim
        schedule = IndexSchedule(args.num_envs, args.zeta_dim, args.seed + 31) if indexed else None
        host_actor = IndexedHostActor(agent, args.num_envs) if indexed else ZsHostActor(agent.actor, agent.actor_encoder, args.num_envs)
        low, high = (value.cpu().numpy() for value in (agent.action_low, agent.action_high))
        sample_actions = make_beta_sampler(args.num_envs, d, low, high, parameterization=args.beta_head)
        sampling_generator = np.random.default_rng(args.seed)

        def act(observations):
            logits = host_actor(observations, schedule.current) if indexed else host_actor(observations)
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
            def single_reset(index):
                if indexed:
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
            predicted = actor_trainer.paired_stats(b_critic_obs, raw, old, new, seed, with_epinet=epinet is not None)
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
                    if indexed:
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
                        writer.add_scalar("charts/episodic_length", float(info["episode"]["l"]), global_step)
                        print(f"global_step={global_step}, episodic_return={value}")

            with timer.span("targets"), torch.no_grad():
                batch = transfer.upload()
                b_obs = batch.fields["observations"].flatten(0, 1).clone()
                b_native = batch.fields["native_actions"].flatten(0, 1).clone()
                b_alpha = batch.fields["behavior_alpha"].flatten(0, 1).clone()
                b_beta = batch.fields["behavior_beta"].flatten(0, 1).clone()
                b_logprobs = (Beta(b_alpha, b_beta, validate_args=False).log_prob(b_native) - agent.log_action_scale).sum(-1)
                raw_batch = batch.fields["raw_observations"].flatten(0, 1).clone()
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
            if indexed:
                # Fresh antithetic indices: consecutive steps of one env carry +z and -z.
                half = torch.randn(args.num_steps // 2, 1, args.num_envs, args.zeta_dim, device=device, generator=index_generator)
                actor_trainer.load_z(torch.cat((half, -half), 1).reshape(args.batch_size, args.zeta_dim))
            total_actor_updates = 0
            total_round_kl = 0.0
            round_kls = [0.0, 0.0, 0.0]
            round_gains = [0.0, 0.0, 0.0]
            critic_metrics_acc = torch.zeros(len(trainer.metric_names), device=device)
            for rnd in range(args.num_rounds):
                with timer.span("critic"):
                    seg_metrics = trainer.train_segment(steps_per_round, refresh_policy=True)
                    critic_metrics_acc.add_(seg_metrics / float(args.num_rounds))
                    if epinet is not None:
                        epinet_loss = epinet.train(args.epinet_updates)
                with timer.span("update"):
                    last_round = rnd == args.num_rounds - 1
                    if trust is not None and last_round:
                        trust.update(actor_trainer, trainer)
                        ratio = trust.report.get("calib/epinet_scale_ratio", math.nan)
                        if indexed and trust.version != calibration_version and math.isfinite(ratio):
                            calibration_version = trust.version
                            actor_trainer.epi_scale.lerp_(torch.tensor(ratio, device=device), 1 - args.trust_ema)
                    actor_trainer.set_rollout_context(raw_batch, args.actor_kl_target, refresh=rnd == 0)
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
                        if trust is not None and last_round and acc:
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
            if epinet is not None:
                with torch.no_grad():
                    rows = slice(0, args.batch_size, max(1, args.batch_size // args.dither_states))
                    sub_obs, sub_critic, sub_raw = b_obs[rows], b_critic_obs[rows], raw_batch[rows]
                    m_alpha, m_beta = agent.policy(sub_obs) if not indexed else agent.policy(sub_obs, None, None)
                    draws = 2 * Beta(m_alpha, m_beta, validate_args=False).sample((2,)).clamp(1e-6, 1 - 1e-6) - 1
                    uniform = 2 * torch.rand_like(draws[0]) - 1
                    sigma = []
                    for actions in (draws[0], draws[1], uniform):
                        _, zsa = actor_trainer.q_twins(sub_critic, actions)
                        sigma.append(actor_trainer.epistemic(sub_raw, actions, zsa))
                    contrast = (sigma[0] - sigma[1]).square().mean(0).sqrt().mean()
                    level = sigma[0].square().mean(0).sqrt().mean()
                    policy_sigma = 0.5 * (sigma[0].square().mean(0).sqrt() + sigma[1].square().mean(0).sqrt()).mean()
                    epi_logs = gather_metrics({
                        "pm/action_contrast_std": contrast,
                        "epinet/level_std": level,
                        "epinet/contrast_over_level": contrast / level.clamp_min(1e-12),
                        "epinet/ood_vs_onpolicy_ratio": sigma[2].square().mean(0).sqrt().mean() / policy_sigma.clamp_min(1e-12),
                        **(
                            {
                                **dither_report(agent, sub_obs, sub_critic, actor_trainer.state_z[rows], args.dither_samples),
                                "index/epi_scale": actor_trainer.epi_scale,
                            }
                            if indexed
                            else {}
                        ),
                    })
                for name, value in epi_logs.items():
                    writer.add_scalar(name, value, global_step)
                if indexed and actor_ready:
                    for name, value in zip(INDEX_METRICS, actor_trainer.metrics_history[0, 4:].tolist()):
                        writer.add_scalar(name, value, global_step)
                writer.add_scalar("epinet/loss", float(epinet_loss), global_step)
                writer.add_scalar("epinet/td_rms", float(epinet.td_square.sqrt()), global_step)
            if args.direction == "pm_ce" and actor_ready:
                for name, value in zip(PM_METRICS, actor_trainer.metrics_history[0, 4:].tolist()):
                    writer.add_scalar(name, value, global_step)
            if trust is not None:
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

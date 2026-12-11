# GPTD-TS fast v1. Reuse the state-only SALE embedding across paired actor rows.
# Capture eager updates to prune unused critic weight gradients in actor backward.
# Reuse the unchanged posterior covariance after critic fitting. Optional target
# blocks batch fixed network forwards without changing the sequence of Adam steps.
# Optional BF16 applies only to encoder and critic trunks during graph capture.
# SBOPO-GPTD-TS v4 — streaming Bayes-optimal policy optimization by exact posterior sampling.
#
# Belief. The on-policy critic Q_theta (TD(0) twin Q over SALE features, refit on each fresh rollout,
# target policy zeta = 0) is a point estimate; its error delta = Q^pi0 - Q_theta gets an exact
# linear-Gaussian (GPTD) posterior on a fixed random-Fourier kernel. A transition observes its Bellman
# residual y = r + g Q(s', pi0(s')) - Q(s, a) = delta(x) - g delta(x') + eps, so uncertainty about
# unvisited successors propagates backward and TD noise never enters the covariance.
#
# v4 vs v3: the critic (posterior mean) and the actor's states use the same K-rollout window the belief
# conditions on, every transition re-expressed under today's pi0 (deterministic pi0: Q(s, a) conditions
# on a, so this is exact policy evaluation, no importance weights). v3 trained the critic on the newest
# rollout only; once the policy ran straight to the chain's goal, every other action was pure Q_theta
# extrapolation, the zeta = 0 actor climbed it off the goal (return 41 -> -4) and Q then decayed.
#
# v3 vs v2 (whose chain run never exploited the goal it found): mu, Sigma are refit after the critic
# update, so the actor no longer adds a stale mu on top of a critic that already absorbed it; and
# the residual is the critic's own TD target (target-twin min) minus Q_theta, zero at its fixed point.
#
# v2 vs v1. (1) No forgetting. v1's evidence always chose the most forgetting on offer: every critic
# refit moves delta by -dQ_theta, so old constraints go stale. v2 keeps a window of the last K
# rollouts' transitions (valid Bellman constraints for any behavior) and re-expresses all of them
# under the current pi0 and Q_theta each rollout, so the posterior is exact for today's delta,
# including its nonzero mean mu (the critic's remaining fitted error). (2) The evidence is the exact
# prequential score of the newest rollout given the rest of the window, log p(y_window) - log p(y_old),
# over a lengthscale x prior x noise grid. (3) The prior scale is capped by the value range seen so
# far, ((r_max - r_min) / (1 - g))^2. In v1 the prior was free and swung from 0.1 to the grid edge
# 1e4 once the goal was found, which put Thompson samples far outside any feasible return.
#
# Decision. Thompson sampling, held for a whole episode: env e draws zeta_e ~ N(0, I_m) at reset and
# acts with a(s, zeta_e) ~ argmax_a Q_theta + mu^T phi + zeta^T P^T Sigma^1/2 phi (fixed sketch P). The
# actor amortizes the argmax over the posterior. zeta = 0 is the posterior-mean (Bayes) policy and
# the critic's target policy; env 0 always runs it (charts/exploit_return). Exploration is purely a
# function of belief: no action noise, entropy, schedule, trust region, LAP or target clamp.
import math
import os
import random
import time
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import tyro
from torch.utils.tensorboard import SummaryWriter

from cleanrl.shared.graph_step import ReplayWindow, capture_steps
from cleanrl.shared.host_graph import make_host_mirror
from cleanrl.shared.mujoco_env import make_mujoco_vector_env
from cleanrl.shared.rollout_transfer import RolloutTransfer
from cleanrl.shared.runtime import configure_runtime
from cleanrl.shared.staggered_envs import compute_phase_offsets, episode_horizon, run_phase_warmup
from cleanrl.shared.timing import PhaseTimer
from cleanrl.shared.vector_norm import PooledObsNorm

NATIVE_TASKS = frozenset(("HalfCheetah-v4", "Hopper-v4", "Walker2d-v4"))


@dataclass
class Args:
    exp_name: str = os.path.basename(__file__)[: -len(".py")]
    seed: int = 1
    env_id: str = "HalfCheetah-v4"
    total_timesteps: int = 8_000_000
    num_envs: int = 16
    num_steps: int = 1024
    gamma: float = 0.99
    env_backend: str = "auto"
    env_threads: int = 2
    staggered_starts: bool = True
    compile: bool = False
    """compile the losses before capturing the train-step CUDA graphs"""

    actor_mean: bool = True
    """v4 includes the posterior mean. Use --no-actor-mean for the v5 objective."""
    action_grad_only: bool = False
    """prune state columns from the actor-side FP32 critic backward"""
    actor_bf16: bool = False
    """use BF16 SALE and critic trunks while differentiating the actor only"""

    critic_bf16: bool = False
    """benchmark ablation only. Slower for the 256-row critic updates."""

    # critic (posterior mean): on-policy TD(0) twin Q over SALE features
    zs_dim: int = 256
    hidden_dim: int = 256
    critic_lr: float = 3e-4
    encoder_lr: float = 3e-4
    critic_batch_size: int = 256
    target_block: int = 1
    """batch frozen network forwards across this many successive critic steps"""
    critic_updates: int = 1024
    """critic/encoder steps per rollout (batch 256: two passes over a full 8-rollout window)"""
    target_refresh: int = 256
    """hard-refresh target critic and SALE encoder stages every N critic steps"""

    # actor: amortized Thompson argmax a(s, zeta)
    actor_hidden: int = 256
    actor_lr: float = 3e-4
    actor_batch_size: int = 1024
    actor_updates: int = 256

    # belief: exact streaming GPTD posterior on a fixed random-Fourier kernel
    belief: bool = True
    """False: no belief, behavior acts at zeta = 0 (pair with --action-noise for a dithering control)"""
    zeta_dim: int = 16
    belief_features: int = 1024
    belief_lengthscales: tuple[float, ...] = (0.5, 1.0, 2.0)
    """kernel lengthscales relative to sqrt(input dim) of standardized (s, a); chosen by evidence"""
    belief_window: int = 8
    """rollouts of transitions whose Bellman constraints are re-expressed under the current pi0, Q_theta"""
    evidence_decay: float = 0.9
    """per-rollout decay of the accumulated prequential log evidence"""
    prior_var_grid: tuple[float, float, int] = (-4.0, 8.0, 49)
    """log10 range and count of the delta prior variance grid (raw return units squared); values above
    the running value-range cap are excluded from the selection"""
    noise_var_grid: tuple[float, float, int] = (-4.0, 4.0, 33)
    """log10 range and count of the residual noise variance grid"""
    belief_chunk: int = 2048
    belief_rank_floor: float = 1e-5
    """eigenvalues of S below this fraction of the largest are numerically null (FP32 eigh resolution)"""
    thompson_behavior: bool = True
    """ablation: False makes every env act at zeta = 0 (the belief still shapes the actor objective)"""
    action_noise: float = 0.0
    """additive Gaussian behavior noise; 0 for the pure belief agent, >0 only for dithering controls"""


class ContinuousChain(gym.Env):
    """Deep-exploration probe with a known answer.

    x in [0, 10] starts at 0 and moves by 0.2 a. Every step costs 0.05 a^2 and pays +1 while x >= 9.5.
    Driving right at full speed returns ~50.6; standing still returns 0. Uniform or Gaussian dithering
    random-walks with std ~1 per episode and never reaches the goal, so only directed exploration can.
    """

    metadata = {"render_modes": []}

    def __init__(self):
        self.observation_space = gym.spaces.Box(0.0, 1.0, (2,), dtype=np.float32)
        self.action_space = gym.spaces.Box(-1.0, 1.0, (1,), dtype=np.float32)
        self.x, self.t = 0.0, 0

    def _obs(self):
        return np.array([self.x / 10.0, self.t / 100.0], dtype=np.float32)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.x, self.t = 0.0, 0
        return self._obs(), {}

    def step(self, action):
        a = float(np.clip(action[0], -1.0, 1.0))
        self.x = min(max(self.x + 0.2 * a, 0.0), 10.0)
        self.t += 1
        reward = -0.05 * a * a + (1.0 if self.x >= 9.5 else 0.0)
        return self._obs(), reward, False, False, {}


gym.register("ContinuousChain-v0", entry_point=ContinuousChain, max_episode_steps=100)


def avg_l1_norm(x, eps=1e-8):
    x = x.float()
    return x / x.abs().mean(-1, keepdim=True).clamp(min=eps)


class Encoder(nn.Module):
    """SALE state and state-action encoders (TD7)."""

    def __init__(self, state_dim, action_dim, zs_dim, hdim):
        super().__init__()
        self.zs1, self.zs2, self.zs3 = nn.Linear(state_dim, hdim), nn.Linear(hdim, hdim), nn.Linear(hdim, zs_dim)
        self.zsa1 = nn.Linear(zs_dim + action_dim, hdim)
        self.zsa2, self.zsa3 = nn.Linear(hdim, hdim), nn.Linear(hdim, zs_dim)

    def zs(self, state):
        return avg_l1_norm(self.zs3(F.elu(self.zs2(F.elu(self.zs1(state))))))

    def zsa(self, zs, action):
        return self.zsa3(F.elu(self.zsa2(F.elu(self.zsa1(torch.cat([zs, action], 1))))))


class Critic(nn.Module):
    """TD7 twin critic; forward returns (B, 2)."""

    def __init__(self, state_dim, action_dim, zs_dim, hdim):
        super().__init__()
        self.q01, self.q02 = nn.Linear(state_dim + action_dim, hdim), nn.Linear(state_dim + action_dim, hdim)
        self.q1, self.q4 = nn.Linear(2 * zs_dim + hdim, hdim), nn.Linear(2 * zs_dim + hdim, hdim)
        self.q2, self.q5 = nn.Linear(hdim, hdim), nn.Linear(hdim, hdim)
        self.q3, self.q6 = nn.Linear(hdim, 1), nn.Linear(hdim, 1)

    def forward(self, state, action, zsa, zs):
        return self.from_embedding(state, action, torch.cat((zsa, zs), 1))

    def from_embedding(self, state, action, emb):
        sa = torch.cat((state, action), 1)
        h1 = F.elu(self.q2(F.elu(self.q1(torch.cat((avg_l1_norm(self.q01(sa)), emb), 1)))))
        h2 = F.elu(self.q5(F.elu(self.q4(torch.cat((avg_l1_norm(self.q02(sa)), emb), 1)))))
        with torch.autocast("cuda", enabled=False):
            return torch.cat((self.q3(h1.float()), self.q6(h2.float())), 1)


class Actor(nn.Module):
    """a(s, zeta) = tanh(net([s, zeta])). The zeta columns start at zero: no belief, no zeta dependence."""

    def __init__(self, obs_dim, zeta_dim, action_dim, hidden):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(obs_dim + zeta_dim, hidden), nn.SiLU(),
                                 nn.Linear(hidden, hidden), nn.SiLU(), nn.Linear(hidden, action_dim))
        with torch.no_grad():
            self.net[0].weight[:, obs_dim:].zero_()

    def forward(self, obs, zeta):
        return torch.tanh(self.net(torch.cat([obs, zeta], -1)))


class Agent(nn.Module):
    def __init__(self, obs_dim, action_dim, args):
        super().__init__()
        self.actor = Actor(obs_dim, args.zeta_dim, action_dim, args.actor_hidden)
        self.critic = Critic(obs_dim, action_dim, args.zs_dim, args.hidden_dim)
        self.encoder = Encoder(obs_dim, action_dim, args.zs_dim, args.hidden_dim)
        # TD7 staging: critic inputs come from fixed_encoder, targets from the *_target copies.
        self.critic_target = Critic(obs_dim, action_dim, args.zs_dim, args.hidden_dim)
        self.fixed_encoder = Encoder(obs_dim, action_dim, args.zs_dim, args.hidden_dim)
        self.fixed_encoder_target = Encoder(obs_dim, action_dim, args.zs_dim, args.hidden_dim)
        for module in (self.critic_target, self.fixed_encoder, self.fixed_encoder_target):
            module.requires_grad_(False)
        self.refresh_targets()

    def q_values(self, obs, action, target=False):
        encoder = self.fixed_encoder_target if target else self.fixed_encoder
        critic = self.critic_target if target else self.critic
        zs = encoder.zs(obs)
        return critic(obs, action, encoder.zsa(zs, action), zs)

    @torch.no_grad()
    def refresh_targets(self):
        for destination, source in ((self.critic_target, self.critic),
                                    (self.fixed_encoder_target, self.fixed_encoder),
                                    (self.fixed_encoder, self.encoder)):
            torch._foreach_copy_(list(destination.parameters()), list(source.parameters()))


@contextmanager
def exact_fp32():
    """Belief algebra needs full FP32 GEMMs (small eigenvalues matter); restore the trainer's setting."""
    previous = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        yield
    finally:
        torch.backends.cuda.matmul.allow_tf32 = previous


class Belief:
    """Exact GPTD posterior over the critic error delta(x) = w^T phi(x), x = [raw s, a], on a window.

    phi is a fixed random-Fourier map of x standardized by the first rollout's moments. With rows
    d = phi(x) - discount phi(x'), S = D^T D and b = D^T y over the window, prior w ~ N(0, p I) and noise
    n: Sigma = (I/p + S/n)^-1 = U diag(1/(1/p + e/n)) U^T and mu = Sigma b / n. The log marginal
        log p(y) = -1/2 [y^T y/n - b^T A^-1 b/n^2 + T log(2 pi n) + sum_i log(1 + p e_i/n)],  A = I/p + S/n,
    is O(F) per (p, n) grid point once S is diagonalized.
    """

    def __init__(self, input_dim, args, device):
        self.args, self.device = args, device
        features, zeta_dim = args.belief_features, args.zeta_dim
        generator = torch.Generator(device=device)
        generator.manual_seed(args.seed + 9001)
        self.omega = torch.randn(input_dim, features, device=device, generator=generator)
        self.phase = 2 * math.pi * torch.rand(features, device=device, generator=generator)
        self.sketch = torch.randn(features, zeta_dim, device=device, generator=generator) / math.sqrt(zeta_dim)
        self.config_ell = torch.tensor(args.belief_lengthscales, device=device) * math.sqrt(input_dim)
        configs = self.config_ell.numel()
        self.prior_var = torch.logspace(*args.prior_var_grid[:2], int(args.prior_var_grid[2]), device=device)
        self.noise_var = torch.logspace(*args.noise_var_grid[:2], int(args.noise_var_grid[2]), device=device)
        self.evidence = torch.zeros(configs, self.prior_var.numel(), self.noise_var.numel(), device=device)
        self.evals = torch.zeros(configs, features, device=device)
        self.evecs = torch.eye(features, device=device).expand(configs, -1, -1).clone()
        self.proj_all = torch.zeros(configs, input_dim, features, device=device)
        self.offset_all = torch.zeros(configs, features, device=device)
        self.amplitude = math.sqrt(2.0 / features)
        # Selected configuration, read in place by the captured actor step.
        self.proj = torch.zeros(input_dim, features, device=device)
        self.offset = torch.zeros(features, device=device)
        self.G = torch.zeros(zeta_dim, features, device=device)
        self.mu = torch.zeros(features, device=device)
        self.started = False
        self.choice = (0, 0, 0)

    def start(self, x):
        mean, scale = x.mean(0), x.std(0) + 1e-6
        omega = self.omega / scale[:, None]
        shift = self.phase - (mean / scale) @ self.omega
        ell = self.config_ell[:, None]
        self.proj_all.copy_(omega[None] / ell[:, :, None])
        self.offset_all.copy_(self.phase[None] + (shift - self.phase)[None] / ell)
        self.started = True

    def features(self, x):
        """(T, D) -> (C, T, F) for every configuration's lengthscale."""
        return self.amplitude * torch.cos(torch.einsum("td,cdf->ctf", x, self.proj_all) + self.offset_all[:, None])

    def _statistics(self, x, x_next, discount, residual, *, compute_gram=True):
        """Gram D^T D and D^T y for every configuration, streamed in row chunks."""
        configs, features = self.proj_all.shape[0], self.proj_all.shape[2]
        gram = torch.zeros(configs, features, features, device=self.device) if compute_gram else None
        b = torch.zeros(configs, features, device=self.device)
        for start in range(0, x.shape[0], self.args.belief_chunk):
            stop = min(start + self.args.belief_chunk, x.shape[0])
            d = self.features(x[start:stop]) - discount[None, start:stop, None] * self.features(x_next[start:stop])
            if compute_gram:
                gram.baddbmm_(d.transpose(1, 2), d)
            b += torch.einsum("ctf,t->cf", d, residual[start:stop])
        return gram, b

    @torch.no_grad()
    def refit_mean(self, x, x_next, discount, residual, fresh):
        """Only y changed since update(): keep the same D, evidence, eigensystem and sketch.

        Preserve the old/new reduction boundary and feature GEMM shapes. A different
        accumulation order can matter for poorly constrained eigenvectors.
        """
        with exact_fp32():
            c, pi, ni = self.choice
            split = x.shape[0] - fresh
            _, old = self._statistics(x[:split], x_next[:split], discount[:split], residual[:split],
                                      compute_gram=False)
            _, new = self._statistics(x[split:], x_next[split:], discount[split:], residual[split:],
                                      compute_gram=False)
            noise = self.noise_var[ni]
            precision = 1.0 / self.prior_var[pi] + self.evals[c] / noise
            self.mu.copy_(self.evecs[c] @ ((self.evecs[c].T @ (old[c] + new[c])) / precision) / noise)
            return self.mu.norm() * self.amplitude

    def _log_marginal(self, gram, b, yy, rows):
        """log p(y) on the (C, P, N) grid, plus the eigenpairs and the resolved mask of S."""
        p = self.prior_var[None, None, :, None]
        n = self.noise_var[None, None, None, :]
        evals, evecs = torch.linalg.eigh(gram)
        # FP32 eigh resolves eigenvalues only to ~1e-6 |S|; below that floor a direction is numerically
        # null, and b's component along it (b lies in range(S)) is rounding noise.
        resolved = evals > self.args.belief_rank_floor * evals[:, -1:].clamp(min=1e-30)
        evals = torch.where(resolved, evals, 0.0)
        projected = (torch.einsum("cfg,cf->cg", evecs, b).square() * resolved)[:, :, None, None]
        e = evals[:, :, None, None]
        explained = (projected / (1.0 / p + e / n)).sum(1)  # b^T A^-1 b
        log_det = torch.log1p(p * e / n).sum(1)
        n2 = n[:, 0]
        quadratic = yy / n2 - explained / n2.square()
        log_marginal = -0.5 * (quadratic + rows * torch.log(2 * math.pi * n2) + log_det)
        return log_marginal, quadratic, evals, evecs

    @torch.no_grad()
    def update(self, x, x_next, discount, residual, fresh, prior_cap, score=True):
        """Re-fit the window posterior; the last ``fresh`` rows are the newest rollout.

        Its prequential score log p(y_new | y_old) = log p(y_window) - log p(y_old) accumulates (decayed)
        into the evidence, and the selection is the argmax over prior variances <= ``prior_cap``. Called with
        ``score=False`` after the critic has trained on the rollout, it only refits Sigma and mu of the
        current selection to the residuals of the updated critic (scoring then would be in-sample).
        """
        with exact_fp32():
            rows = x.shape[0]
            old_rows = rows - fresh
            gram_old, b_old = self._statistics(x[:old_rows], x_next[:old_rows], discount[:old_rows],
                                               residual[:old_rows])
            gram_new, b_new = self._statistics(x[old_rows:], x_next[old_rows:], discount[old_rows:],
                                               residual[old_rows:])
            yy_old, yy_new = residual[:old_rows].square().sum(), residual[old_rows:].square().sum()
            log_all, quad_all, evals, evecs = self._log_marginal(gram_old + gram_new, b_old + b_new,
                                                                 yy_old + yy_new, rows)
            if old_rows and score:
                log_old, quad_old, evals_old, evecs_old = self._log_marginal(gram_old, b_old, yy_old, old_rows)
                log_new = log_all - log_old
            else:
                log_new, quad_old = log_all, torch.zeros_like(quad_all)
            self.evals.copy_(evals)
            self.evecs.copy_(evecs)
            if score:
                self.evidence.mul_(self.args.evidence_decay).add_(log_new)
                allowed = (self.prior_var <= max(prior_cap, float(self.prior_var[0])))[None, :, None]
                flat = int(torch.argmax(torch.where(allowed, self.evidence, -torch.inf)).item())
                c, rest = divmod(flat, self.prior_var.numel() * self.noise_var.numel())
                pi, ni = divmod(rest, self.noise_var.numel())
                self.choice = (c, pi, ni)
            c, pi, ni = self.choice
            prior, noise = self.prior_var[pi], self.noise_var[ni]
            precision = 1.0 / prior + self.evals[c] / noise
            b = b_old[c] + b_new[c]
            self.mu.copy_(self.evecs[c] @ ((self.evecs[c].T @ b) / precision) / noise)
            root = (self.evecs[c] * precision.rsqrt()[None]) @ self.evecs[c].T
            self.G.copy_(self.sketch.T @ root)
            self.proj.copy_(self.proj_all[c])
            self.offset.copy_(self.offset_all[c])
            top = self.prior_var.numel() - 1
            return {
                "belief/lengthscale": float(self.config_ell[c]),
                "belief/prior_std": float(prior.sqrt()),
                "belief/prior_cap_std": math.sqrt(prior_cap),
                "belief/noise_std": float(noise.sqrt()),
                # Prequential calibration of the fresh rollout: Mahalanobis^2 per row, ~1 when calibrated.
                "belief/z2": float((quad_all[c, pi, ni] - quad_old[c, pi, ni]) / fresh),
                "belief/evidence_per_row": float(log_new[c, pi, ni] / fresh),
                "belief/constrained_dims": float((self.evals[c] / noise / precision).sum()),
                "belief/mean_norm": float(self.mu.norm() * self.amplitude),
                "belief/prior_at_edge": float(pi in (0, top) or ni in (0, self.noise_var.numel() - 1)),
                "belief/prior_at_cap": float(pi < top and bool(self.prior_var[pi + 1] > prior_cap)),
            }


class ActionLinear(torch.autograd.Function):
    """Full frozen linear forward, backward only through action-dependent columns.

    The varying block is contiguous and either precedes or follows the fixed
    state. Slicing the weight in backward avoids forming a full state gradient.
    """

    @staticmethod
    def forward(ctx, varying, fixed, layer, fixed_first):
        parts = (fixed, varying) if fixed_first else (varying, fixed)
        start = fixed.shape[1] if fixed_first else 0
        ctx.save_for_backward(layer.weight.detach().narrow(1, start, varying.shape[1]))
        return layer(torch.cat(parts, 1))

    @staticmethod
    def backward(ctx, grad):
        (weight,) = ctx.saved_tensors
        return grad @ weight, None, None, None


def action_values(agent, obs, action, zs):
    """Evaluate Q during actor optimization. Only action needs a derivative."""
    encoder, critic = agent.fixed_encoder, agent.critic
    zsa = F.elu(ActionLinear.apply(action, zs, encoder.zsa1, True))
    zsa = encoder.zsa3(F.elu(encoder.zsa2(zsa)))

    def branch(first, hidden, second, head):
        sa = avg_l1_norm(ActionLinear.apply(action, obs, first, True))
        h = ActionLinear.apply(torch.cat((sa, zsa), 1), zs, hidden, False)
        return head(F.elu(second(F.elu(h))))

    return torch.cat([branch(critic.q01, critic.q1, critic.q2, critic.q3),
                      branch(critic.q02, critic.q4, critic.q5, critic.q6)], 1)


def actor_loss(agent, obs, raw_obs, zeta, proj, offset, G, mu, amplitude, *, bf16=False, action_grad_only=False):
    """Exploit rows ascend Q plus the optional mean correction. Thompson rows add a posterior sample."""
    rows = obs.shape[0]
    zeta = torch.cat([torch.zeros_like(zeta), zeta])
    obs = torch.cat([obs, obs])
    action = agent.actor(obs, zeta)
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=bf16, cache_enabled=False):
        encoder = agent.fixed_encoder
        zs = encoder.zs(obs[:rows])
        zs = torch.cat([zs, zs])
        if action_grad_only:
            if bf16:
                raise ValueError("action_grad_only expects FP32")
            q = action_values(agent, obs, action, zs).mean(1)
        else:
            q = agent.critic(obs, action, encoder.zsa(zs, action), zs).mean(1)
    # v5 has no mean correction. Its zero-zeta rows have identically zero
    # bonus and action derivative, so only Thompson rows need Fourier features.
    if mu is None:
        phi = amplitude * torch.cos(torch.cat([raw_obs, action[rows:]], 1) @ proj + offset)
        spread = ((phi @ G.T) * zeta[rows:]).sum(1)
        loss = -torch.cat([q[:rows], q[rows:] + spread]).mean()
    else:
        raw_obs = torch.cat([raw_obs, raw_obs])
        phi = amplitude * torch.cos(torch.cat([raw_obs, action], 1) @ proj + offset)
        mean = phi @ mu
        bonus = ((phi @ G.T) * zeta).sum(1)
        spread = bonus[rows:]
        loss = -(q + mean + bonus).mean()
    explore = (action[rows:] - action[:rows]).abs().mean()
    return loss, q[:rows].mean(), spread.std(), explore


def critic_loss(agent, obs, action, next_obs, next_action, reward, discount, *, bf16=False):
    # The same encoder runs first under no_grad and then with gradients.
    # Never reuse detached autocast weights across those calls.
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=bf16, cache_enabled=False):
        return _critic_loss(agent, obs, action, next_obs, next_action, reward, discount)


def _critic_loss(agent, obs, action, next_obs, next_action, reward, discount):
    with torch.no_grad():
        next_zs = agent.encoder.zs(next_obs)
        target = reward + discount * agent.q_values(next_obs, next_action, target=True).min(1).values
    encoder_loss = F.mse_loss(agent.encoder.zsa(agent.encoder.zs(obs), action), next_zs)
    q = agent.q_values(obs, action)
    return encoder_loss, (q - target[:, None]).square().mean(), q.detach().mean()


class TrackingObsNorm(PooledObsNorm):
    """Pooled normalization that also keeps the raw current observations."""

    def __init__(self, num_envs, obs_shape):
        super().__init__(num_envs, obs_shape)
        self.raw = np.empty((num_envs,) + tuple(obs_shape), dtype=np.float32)

    def normalize(self, observations, rows=None, out_dtype=np.float32):
        self.raw[slice(None) if rows is None else rows] = observations
        return super().normalize(observations, rows=rows, out_dtype=out_dtype)


def raw_transition_observations(raw_next, terminations, truncations, infos):
    """Replace autoreset states with the final states that generated each reward."""
    done = np.logical_or(terminations, truncations)
    if not done.any():
        return raw_next
    transition = np.array(raw_next, copy=True)
    finals = infos["final_observation"]
    for index in np.flatnonzero(done):
        transition[index] = finals[index]
    return transition


class FrozenTargets:
    """Stage only quantities invariant until the next hard refresh, in sampled order."""

    def __init__(self, args, data):
        self.steps = args.target_block
        self.batch = args.critic_batch_size
        device = data["obs"].device
        shape = (self.steps, self.batch)
        self.cursor = torch.zeros(1, device=device, dtype=torch.long)
        self.index = torch.zeros(shape, device=device, dtype=torch.long)
        self.target = torch.zeros(shape, device=device)
        self.embedding = torch.zeros(*shape, 2 * args.zs_dim, device=device)

    @torch.no_grad()
    def prepare(self, agent, data, filled_rows):
        # Keep the original generator offsets: a single rand(K * B) consumes
        # a different Philox subsequence from K separate rand(B) calls.
        draws = torch.stack([torch.rand(self.batch, device=self.cursor.device) for _ in range(self.steps)])
        self.index.copy_((draws * filled_rows).long())
        index = self.index.flatten()
        next_q = agent.q_values(data["next_obs"][index], data["next_action"][index], target=True)
        target = data["reward"][index] + data["discount"][index] * next_q.min(1).values
        self.target.copy_(target.view_as(self.target))
        zs = agent.fixed_encoder.zs(data["obs"][index])
        zsa = agent.fixed_encoder.zsa(zs, data["action"][index])
        self.embedding.copy_(torch.cat((zsa, zs), 1).view_as(self.embedding))
        self.cursor.zero_()

    def loss(self, agent, data):
        index = self.index.index_select(0, self.cursor).squeeze(0)
        target = self.target.index_select(0, self.cursor).squeeze(0)
        emb = self.embedding.index_select(0, self.cursor).squeeze(0)
        self.cursor.add_(1)
        obs, action = data["obs"][index], data["action"][index]
        # This target uses the live encoder, which changes on every Adam step.
        with torch.no_grad():
            next_zs = agent.encoder.zs(data["next_obs"][index])
        encoder_loss = F.mse_loss(agent.encoder.zsa(agent.encoder.zs(obs), action), next_zs)
        q = agent.critic.from_embedding(obs, action, emb)
        return encoder_loss, (q - target[:, None]).square().mean(), q.detach().mean()


@dataclass
class UpdateGraphs:
    critic: torch.cuda.CUDAGraph
    actor: torch.cuda.CUDAGraph
    optimizers: list
    block: FrozenTargets | None = None
    prepare: torch.cuda.CUDAGraph | None = None

    def replay_critic(self, window, step):
        if self.block is not None and step % self.block.steps == 0:
            window.replay(self.prepare)
        window.replay(self.critic)


def capture_updates(args, agent, belief, data, filled_rows, metrics, compiled_critic_loss, compiled_actor_loss):
    device = metrics.device
    adam = dict(fused=True)
    encoder_optimizer = torch.optim.Adam(agent.encoder.parameters(), lr=args.encoder_lr, **adam)
    critic_optimizer = torch.optim.Adam(agent.critic.parameters(), lr=args.critic_lr, **adam)
    actor_optimizer = torch.optim.Adam(agent.actor.parameters(), lr=args.actor_lr, **adam)

    if args.target_block < 1 or args.target_refresh % args.target_block or args.critic_updates % args.target_block:
        raise ValueError("target_block must be positive and divide both target_refresh and critic_updates")
    if args.target_block > 1 and (args.critic_bf16 or args.compile):
        raise ValueError("blocked targets require the eager FP32 critic")
    block = FrozenTargets(args, data) if args.target_block > 1 else None

    def critic_step():
        encoder_optimizer.zero_grad(set_to_none=False)
        critic_optimizer.zero_grad(set_to_none=False)
        if block is not None:
            encoder_loss, loss, q = block.loss(agent, data)
        else:
            index = (torch.rand(args.critic_batch_size, device=device) * filled_rows).long()
            encoder_loss, loss, q = compiled_critic_loss(
                agent, data["obs"][index], data["action"][index], data["next_obs"][index],
                data["next_action"][index], data["reward"][index], data["discount"][index], bf16=args.critic_bf16)
        (encoder_loss + loss).backward()
        encoder_optimizer.step()
        critic_optimizer.step()
        with torch.no_grad():
            metrics[:3].add_(torch.stack([encoder_loss.detach(), loss.detach(), q]))

    def actor_step():
        index = (torch.rand(args.actor_batch_size, device=device) * filled_rows).long()
        zeta = torch.randn(args.actor_batch_size, args.zeta_dim, device=device)
        actor_optimizer.zero_grad(set_to_none=False)
        loss, q, bonus_std, explore = compiled_actor_loss(
            agent, data["obs"][index], data["raw_obs"][index], zeta, belief.proj, belief.offset, belief.G,
            belief.mu if args.actor_mean else None, belief.amplitude, bf16=args.actor_bf16,
            action_grad_only=args.action_grad_only)
        loss.backward(inputs=list(agent.actor.parameters()))
        actor_optimizer.step()
        with torch.no_grad():
            metrics[3:].add_(torch.stack([q.detach(), bonus_std.detach(), explore.detach(), loss.detach()]))

    # Graphs hold raw pointers into Adam state. Keep the optimizers alive through the last replay.
    optimizers = [encoder_optimizer, critic_optimizer, actor_optimizer]
    steps = [critic_step, actor_step]
    state = [metrics]
    if block is not None:
        steps.insert(0, lambda: block.prepare(agent, data, filled_rows))
        state.extend([block.cursor, block.index, block.target, block.embedding])
    graphs = capture_steps(steps, optimizers=optimizers, state_tensors=state)
    return UpdateGraphs(graphs[-2], graphs[-1], optimizers, block, graphs[0] if block is not None else None)


def main():
    args = tyro.cli(Args)
    assert torch.cuda.is_available(), "CUDA is required"
    configure_runtime()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda")
    run_name = f"{args.env_id}__{args.exp_name}__{args.seed}__{int(time.time())}"
    writer = SummaryWriter(f"runs/{run_name}")
    resources = ExitStack()
    resources.callback(writer.close)
    writer.add_text("hyperparameters", "|param|value|\n|-|-|\n" +
                    "\n".join(f"|{key}|{value}|" for key, value in vars(args).items()))

    backend = args.env_backend
    if backend == "auto":
        backend = "native" if args.env_id in NATIVE_TASKS and gym.__version__ == "0.29.1" else "sync"
    envs = make_mujoco_vector_env(args.env_id, args.num_envs, backend=backend,
                                  num_threads=min(args.env_threads, args.num_envs))
    resources.callback(envs.close)
    obs_shape = envs.single_observation_space.shape
    obs_dim, action_dim = int(np.prod(obs_shape)), int(np.prod(envs.single_action_space.shape))
    action_high = float(envs.single_action_space.high[0])
    horizon = episode_horizon(args.env_id) if args.staggered_starts and args.num_envs > 1 else 0
    batch = args.num_envs * args.num_steps
    num_iterations = (args.total_timesteps - horizon * args.num_envs) // batch

    agent = Agent(obs_dim, action_dim, args).to(device)
    belief = Belief(obs_dim + action_dim, args, device)
    # Static rollout tensors: overwritten in place each rollout, read by the captured steps.
    f32 = dict(device=device, dtype=torch.float32)
    # Rows are K window slots of one rollout each; slot k holds rows [k * batch, (k + 1) * batch).
    rows = args.belief_window * batch
    data = {name: torch.zeros(rows, width, **f32) for name, width in (
        ("obs", obs_dim), ("next_obs", obs_dim), ("raw_obs", obs_dim), ("raw_next", obs_dim),
        ("action", action_dim), ("next_action", action_dim))}
    data.update(reward=torch.zeros(rows, **f32), discount=torch.zeros(rows, **f32))
    slots = {name: tensor.view(args.belief_window, batch, *tensor.shape[1:]) for name, tensor in data.items()}
    filled_rows = torch.zeros((), **f32)  # slots fill 0, 1, ... so the filled rows are a prefix
    metrics = torch.zeros(7, **f32)  # encoder, critic, q | actor q, bonus std, explore, actor loss

    maybe_compile = ((lambda fn: torch.compile(fn, fullgraph=True, dynamic=False, options={"triton.cudagraphs": False}))
                     if args.compile else (lambda fn: fn))
    updates = capture_updates(
        args, agent, belief, data, filled_rows, metrics, maybe_compile(critic_loss), maybe_compile(actor_loss))

    replay_window = ReplayWindow()
    zero_zeta = torch.zeros(batch, args.zeta_dim, **f32)

    @torch.no_grad()
    def bellman_residual(obs, action, next_obs, next_action, reward, discount):
        """y = (the critic's own TD target) - Q_theta: zero exactly at the critic's fixed point."""
        target = reward + discount * agent.q_values(next_obs, next_action, target=True).min(1).values
        return target - agent.q_values(obs, action).mean(1)

    residual_fn = maybe_compile(bellman_residual)
    host_actor = make_host_mirror(agent.actor.net, args.num_envs)
    joint = np.zeros((args.num_envs, obs_dim + args.zeta_dim), dtype=np.float32)
    zeta_rng = np.random.default_rng(args.seed + 17)
    noise_rng = np.random.default_rng(args.seed + 29)
    zeta = zeta_rng.standard_normal((args.num_envs, args.zeta_dim)).astype(np.float32) \
        if args.belief and args.thompson_behavior else \
        np.zeros((args.num_envs, args.zeta_dim), dtype=np.float32)
    zeta[0] = 0.0  # env 0 always runs the posterior-mean (Bayes) policy
    reward_low, reward_high = math.inf, -math.inf

    @torch.no_grad()
    def reexpress(order, mean, scale):
        """Normalize every window slot with today's statistics and give it today's pi0 next action."""
        for k in order:
            slots["obs"][k].copy_(((slots["raw_obs"][k] - mean) / scale).clamp(-10.0, 10.0))
            slots["next_obs"][k].copy_(((slots["raw_next"][k] - mean) / scale).clamp(-10.0, 10.0))
            slots["next_action"][k].copy_(agent.actor(slots["next_obs"][k], zero_zeta))

    @torch.no_grad()
    def window_residual(order):
        return torch.cat([residual_fn(slots["obs"][k], slots["action"][k], slots["next_obs"][k],
                                      slots["next_action"][k], slots["reward"][k], slots["discount"][k])
                          for k in order])

    @torch.no_grad()
    def window_constraints(order):
        """The critic update changes neither the window nor its next actions."""
        x = torch.cat([torch.cat([slots["raw_obs"][k], slots["action"][k]], 1) for k in order])
        x_next = torch.cat([torch.cat([slots["raw_next"][k], slots["next_action"][k]], 1) for k in order])
        return x, x_next, slots["discount"][order].flatten()

    def act(observations):
        joint[:, :obs_dim] = observations
        joint[:, obs_dim:] = zeta
        action = exploit = np.tanh(host_actor(joint))
        if args.action_noise > 0:
            action = np.clip(action + args.action_noise * noise_rng.standard_normal(action.shape), -1.0, 1.0)
            action[0] = exploit[0]  # env 0 stays the exploit policy under dithering controls too
        if not np.isfinite(action).all():
            raise FloatingPointError("actor produced nonfinite actions")
        return action.astype(np.float32)

    transfer = RolloutTransfer(args.num_steps, args.num_envs, obs_shape, device,
                               fields={"raw_obs": obs_shape, "raw_next": obs_shape, "action": (action_dim,)})
    resources.callback(transfer.close)
    obs_norm = TrackingObsNorm(args.num_envs, obs_shape)
    timer = PhaseTimer()
    start_time = time.perf_counter()
    suppress = np.zeros(args.num_envs, dtype=bool)
    try:
        host_actor.refresh()
        if horizon:
            warm = run_phase_warmup(envs, obs_norm=obs_norm, act_fn=lambda obs: act(obs) * action_high,
                                    horizon=horizon, phase_offsets=compute_phase_offsets(args.num_envs, horizon, args.seed),
                                    seed=args.seed)
            next_obs_np, global_step, suppress = warm.next_obs, warm.transitions, warm.suppress_mask
        else:
            next_obs_np, global_step = obs_norm.normalize(envs.reset(seed=args.seed)[0]), 0
        interval_start, interval_step = time.perf_counter(), global_step

        for iteration in range(1, num_iterations + 1):
            host_actor.refresh()
            for step in range(args.num_steps):
                with timer.span("rollout", use_cuda=False):
                    raw_obs = obs_norm.raw.copy()
                    action = act(next_obs_np)
                with timer.span("env", use_cuda=False):
                    raw_next, raw_reward, terminated, truncated, infos = envs.step(action * action_high)
                with timer.span("rollout", use_cuda=False):
                    raw_transition = raw_transition_observations(raw_next, terminated, truncated, infos)
                    next_obs_np, _ = obs_norm.normalize_step(raw_next, terminated, truncated, infos)
                    transfer.push(step, raw_reward, terminated, truncated,
                                  raw_obs=raw_obs, raw_next=raw_transition, action=action)
                    done = np.logical_or(terminated, truncated)
                    if args.belief and args.thompson_behavior and done.any():  # Thompson: a fresh posterior sample per episode
                        zeta[done] = zeta_rng.standard_normal((int(done.sum()), args.zeta_dim))
                        zeta[0] = 0.0
                global_step += args.num_envs
                for index, info in enumerate(infos.get("final_info", ())):
                    if info and "episode" in info:
                        if suppress[index]:
                            suppress[index] = False
                            continue
                        writer.add_scalar("charts/episodic_return", float(info["episode"]["r"]), global_step)
                        writer.add_scalar("charts/episodic_length", float(info["episode"]["l"]), global_step)
                        if index == 0:
                            writer.add_scalar("charts/exploit_return", float(info["episode"]["r"]), global_step)

            with timer.span("belief"), torch.no_grad():
                rollout = transfer.upload()
                mean = torch.as_tensor(obs_norm.means[0], **f32)
                scale = torch.as_tensor(np.sqrt(obs_norm.variances[0] + 1e-8), **f32)
                raw_o, raw_n = rollout.fields["raw_obs"].flatten(0, 1), rollout.fields["raw_next"].flatten(0, 1)
                slot = (iteration - 1) % args.belief_window
                slots["raw_obs"][slot].copy_(raw_o)
                slots["raw_next"][slot].copy_(raw_n)
                slots["action"][slot].copy_(rollout.fields["action"].flatten(0, 1))
                slots["reward"][slot].copy_(rollout.rewards.flatten())
                slots["discount"][slot].copy_(args.gamma * (1.0 - rollout.terminations.flatten()))
                filled = min(iteration, args.belief_window)
                filled_rows.fill_(filled * batch)
                order = [(slot - filled + 1 + k) % args.belief_window for k in range(filled)]  # newest last
                reexpress(order, mean, scale)
                belief_stats = {}
                if args.belief:
                    low, high = torch.aminmax(slots["reward"][slot])
                    reward_low, reward_high = min(reward_low, float(low)), max(reward_high, float(high))
                    if not belief.started:
                        belief.start(torch.cat([raw_o, slots["action"][slot]], 1))
                    prior_cap = ((reward_high - reward_low) / (1.0 - args.gamma)) ** 2
                    belief_inputs = window_constraints(order)
                    residual = window_residual(order)
                    belief_stats = belief.update(*belief_inputs, residual, batch, prior_cap)
                    belief_stats["belief/residual_rms"] = float(residual[-batch:].square().mean().sqrt())
                    belief_stats["belief/window_residual_rms"] = float(residual.square().mean().sqrt())

            with timer.span("critic"):
                metrics.zero_()
                for update in range(1, args.critic_updates + 1):
                    updates.replay_critic(replay_window, update - 1)
                    if update % args.target_refresh == 0:
                        agent.refresh_targets()
            if args.belief:
                with timer.span("refit"):
                    mean_norm = belief.refit_mean(*belief_inputs, window_residual(order), batch)
            with timer.span("actor"):
                for _ in range(args.actor_updates):
                    replay_window.replay(updates.actor)
                values = metrics.tolist()
                if args.belief:
                    belief_stats["belief/mean_norm"] = float(mean_norm)

            critic_n, actor_n = args.critic_updates, args.actor_updates
            scalars = {
                "losses/encoder_loss": values[0] / critic_n, "losses/critic_loss": values[1] / critic_n,
                "losses/q_values": values[2] / critic_n, "losses/actor_q": values[3] / actor_n,
                "belief/bonus_std": values[4] / actor_n, "belief/explore_dist": values[5] / actor_n,
                "losses/actor_loss": values[6] / actor_n, **belief_stats,
            }
            for name, value in scalars.items():
                writer.add_scalar(name, value, global_step)
            elapsed = time.perf_counter() - interval_start
            writer.add_scalar("charts/SPS", int((global_step - interval_step) / elapsed), global_step)
            totals = {name: stats["total_s"] for name, stats in timer.summary().items()}
            # Preserve v4's aggregate for matched comparisons and expose its constituents.
            totals["update"] = totals["critic"] + totals.get("refit", 0.0) + totals["actor"]
            for name, seconds in totals.items():
                writer.add_scalar(f"time/{name}_s", seconds, global_step)
            timer.reset()
            interval_start, interval_step = time.perf_counter(), global_step
            if iteration % 10 == 0 or iteration == 1:
                print(f"iter={iteration} step={global_step} sps={int((global_step) / (time.perf_counter() - start_time))} "
                      + " ".join(f"{k.split('/')[-1]}={v:.4g}" for k, v in scalars.items()), flush=True)
    finally:
        resources.close()


if __name__ == "__main__":
    main()

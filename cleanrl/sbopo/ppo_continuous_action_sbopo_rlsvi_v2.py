# SBOPO-RLSVI v2 — exact linear-Gaussian RLSVI samples, one per Thompson env.
#
# Why. GPTD-TS (v4/v5) samples moved actions by ~0.005-0.03 and Thompson envs scored like the exploit
# env: the belief was too small to change behavior, myopic (it bootstrapped through pi0) and fit its own
# prior to self-collected data. RLSVI v1 fixed the myopia with a neural randomized-prior head, but the
# head learned to cancel the prior off-data as well (off-data spread 0.3 beta vs on-data 0.15 beta):
# its uncertainty rested on network generalization. v2 makes off-data uncertainty a theorem.
#
# Belief. K = num_envs - 1 samples Q_k(s, a) = Q_theta(s, a) + psi(s, a)^T w_k. Q_theta is the TD7 twin
# critic (the exploit estimate, target policy code 0). psi = [sqrt(a) h/|h| ; sqrt(1-a) phi]: h the mean
# critic's penultimate features (a fixed basis per refit), phi FIXED random products of a state half-space and an action
# half-space (frozen-standardized raw s; ~4.5% of a reference of first-rollout states x uniform actions).
# A feature the window never fires ("at states like these, actions like those were never taken") is an
# exact null direction of the data, so its weight stays at the prior N(0, beta^2) whatever any network
# does: that part of the off-data variance, beta^2 |P_null psi|^2, holds by algebra. Elsewhere the
# variance is the exact count-like s^2 psi^T (D^T D)^-1 psi.
# Caveat: the h block generalizes like the critic (it can be data-constrained off-data); only the phi
# block carries the guarantee.
#
# Each sample is an exact posterior draw of the GPTD model r_i = Q_k(s_i, a_i) - g Q_k(s'_i, a_k(s'_i)) + e,
# e ~ N(0, s^2), w ~ N(0, beta^2 I), bootstrapped through ITS OWN action a_k(s') (RLSVI: an optimistic
# value anywhere along the sample's own greedy path propagates back over the horizon, not one step):
#     D_k = psi(s, a) - g psi(s', a_k(s')),  y_k = r + g min Q(s', a_k(s')) - mean Q(s, a) + s c_k,
#     w_k = (D_k^T D_k + l I)^-1 (D_k^T y_k + l w0_k),  l = s^2 / beta^2,
# with c_{i,k} ~ N(0, 1) fixed per transition and w0_k ~ N(0, beta^2 I); Cov(w_k) is then exactly the
# posterior s^2 (D^T D + l I)^-1. Design change vs the LSTD form A = sum psi (psi - g psi')^T: that A is
# nonsymmetric and indefinite off-policy (divergent solves); the GPTD normal equations are SPD and are the
# Bayesian model proper (unbiased here: MuJoCo transitions are deterministic). Solved over the whole
# re-expressed window every rollout by batched eigh; eigenvalues below rank_floor * max are FP32-null and
# get the prior exactly (a Cholesky jitter would instead grant them pseudo-data and erase the guarantee).
# beta = prior_scale (r_max - r_min) / (1 - g) (value range, only widens); s = mean critic TD RMS.
#
# Decision. Env e >= 1 follows sample k = e - 1 via a(s, z_k), z_k = R w_k / beta (fixed random R): the
# actor amortizes argmax_a Q_k and a projection of w (not an index) lets it generalize across redraws.
# A sample's perturbation (c_k, w0_k) is held for its env's episode and redrawn when it ends (effective
# at the next refit); its posterior still updates every rollout. Exploit rows ascend Q_theta only (no
# posterior-mean term: v5); env 0 runs code 0 (charts/exploit_return). No action noise, entropy,
# schedule, trust region, LAP or target clamp.
import math
import os
import random
import time
from contextlib import ExitStack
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
    compile: bool = True
    """compile the losses and the posterior accumulation; train steps are CUDA-graph captured"""

    # mean critic: twin Q over SALE features, trained on the re-expressed window
    zs_dim: int = 256
    hidden_dim: int = 256
    critic_lr: float = 3e-4
    encoder_lr: float = 3e-4
    critic_batch_size: int = 256
    critic_updates: int = 1024
    target_refresh: int = 256
    """hard-refresh target critic and SALE encoder stages every N critic steps (divides critic_updates)"""
    window: int = 8
    """rollouts of transitions the critic and the posterior use, re-expressed under the current policy"""

    # exact posterior over w_k
    halfspace_features: int = 256
    halfspace_state_frac: float = 0.3
    halfspace_action_frac: float = 0.15
    """fractions of reference states / uniform actions each feature's two half-spaces cover (joint ~4.5%)"""
    halfspace_softness: float = 0.25
    """sigmoid width of an indicator, in reference stds of its projection"""
    critic_feature_weight: float = 0.5
    """share of psi's squared norm carried by the mean critic's features (the rest: half-spaces)"""
    prior_scale: float = 0.5
    """beta = prior_scale * (r_max - r_min) / (1 - gamma)"""
    rank_floor: float = 1e-6
    """eigenvalues of D^T D below this fraction of the largest are FP32-null and keep the prior"""
    posterior_chunk: int = 4096
    code_dim: int = 16
    sample_belief: bool = True
    """False: every env acts at code 0 and no posterior is fit (a greedy control with the same critic)"""

    # actor: amortized argmax a(s, z)
    actor_hidden: int = 256
    actor_lr: float = 3e-4
    actor_batch_size: int = 1024
    actor_updates: int = 256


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


if "ContinuousChain-v0" not in gym.registry:
    gym.register("ContinuousChain-v0", entry_point=ContinuousChain, max_episode_steps=100)


def avg_l1_norm(x, eps=1e-8):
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
    """TD7 twin critic; forward returns ((B, 2) values, (B, hdim) first-twin penultimate features)."""

    def __init__(self, state_dim, action_dim, zs_dim, hdim):
        super().__init__()
        self.q01, self.q02 = nn.Linear(state_dim + action_dim, hdim), nn.Linear(state_dim + action_dim, hdim)
        self.q1, self.q4 = nn.Linear(2 * zs_dim + hdim, hdim), nn.Linear(2 * zs_dim + hdim, hdim)
        self.q2, self.q5 = nn.Linear(hdim, hdim), nn.Linear(hdim, hdim)
        self.q3, self.q6 = nn.Linear(hdim, 1), nn.Linear(hdim, 1)

    def forward(self, state, action, zsa, zs):
        sa, emb = torch.cat((state, action), 1), torch.cat((zsa, zs), 1)
        h1 = F.elu(self.q2(F.elu(self.q1(torch.cat((avg_l1_norm(self.q01(sa)), emb), 1)))))
        h2 = F.elu(self.q5(F.elu(self.q4(torch.cat((avg_l1_norm(self.q02(sa)), emb), 1)))))
        return torch.cat((self.q3(h1), self.q6(h2)), 1), h1


class Actor(nn.Module):
    """a(s, z) = tanh(net([s, z])). The code columns start at zero: the actor starts code-blind."""

    def __init__(self, obs_dim, code_dim, action_dim, hidden):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(obs_dim + code_dim, hidden), nn.SiLU(),
                                 nn.Linear(hidden, hidden), nn.SiLU(), nn.Linear(hidden, action_dim))
        with torch.no_grad():
            self.net[0].weight[:, obs_dim:].zero_()

    def forward(self, obs, code):
        return torch.tanh(self.net(torch.cat([obs, code], -1)))


class HalfSpaces(nn.Module):
    """Fixed random features phi_j = [s in state half-space j] x [a in action half-space j] (soft), on
    frozen-standardized raw s; E_ref |phi|^2 = 1. A joint (s, a) half-space alone would not do: with
    diverse states the data enters every one of them through s, so nothing is null. The intersection is
    null exactly when, at states like these, actions like those were never taken."""

    def __init__(self, obs_dim, action_dim, count, state_frac, action_frac, softness):
        super().__init__()
        self.register_buffer("state_direction", torch.randn(obs_dim, count) / math.sqrt(obs_dim))
        self.register_buffer("action_direction", torch.randn(action_dim, count) / math.sqrt(action_dim))
        self.register_buffer("obs_mean", torch.zeros(obs_dim))
        self.register_buffer("obs_scale", torch.ones(obs_dim))
        self.register_buffer("threshold", torch.zeros(2, count))
        self.register_buffer("width", torch.ones(2, count))
        self.register_buffer("scale", torch.full((count,), 1.0 / math.sqrt(count)))
        self.state_frac, self.action_frac, self.softness = state_frac, action_frac, softness

    def indicators(self, raw_obs, action):
        u_s = ((raw_obs - self.obs_mean) / self.obs_scale) @ self.state_direction
        u_a = action @ self.action_direction
        return (torch.sigmoid((u_s - self.threshold[0]) / self.width[0])
                * torch.sigmoid((u_a - self.threshold[1]) / self.width[1]))

    def forward(self, raw_obs, action):
        return self.indicators(raw_obs, action) * self.scale

    @torch.no_grad()
    def start(self, raw_obs, action):
        """Reference: the first rollout's states x UNIFORM actions, so the policy's actions never set the
        support (indicators must be able to fire where the policy has not acted)."""
        self.obs_mean.copy_(raw_obs.mean(0))
        self.obs_scale.copy_(raw_obs.std(0) + 1e-6)
        u_s = ((raw_obs - self.obs_mean) / self.obs_scale) @ self.state_direction
        u_a = (torch.rand_like(action) * 2 - 1) @ self.action_direction
        for row, (u, frac) in enumerate(((u_s, self.state_frac), (u_a, self.action_frac))):
            self.threshold[row].copy_(torch.quantile(u, 1.0 - frac, dim=0))
            self.width[row].copy_(self.softness * u.std(0) + 1e-6)
        self.scale.fill_(1.0)
        phi = self.indicators(raw_obs, torch.rand_like(action) * 2 - 1)
        self.scale.copy_((phi.square().mean(0) * phi.shape[1]).rsqrt())


class Agent(nn.Module):
    def __init__(self, obs_dim, action_dim, args):
        super().__init__()
        self.actor = Actor(obs_dim, args.code_dim, action_dim, args.actor_hidden)
        self.critic = Critic(obs_dim, action_dim, args.zs_dim, args.hidden_dim)
        self.encoder = Encoder(obs_dim, action_dim, args.zs_dim, args.hidden_dim)
        self.halfspaces = HalfSpaces(obs_dim, action_dim, args.halfspace_features, args.halfspace_state_frac,
                                     args.halfspace_action_frac, args.halfspace_softness)
        self.critic_weight = math.sqrt(args.critic_feature_weight)
        self.halfspace_weight = math.sqrt(1.0 - args.critic_feature_weight)
        # TD7 staging: critic inputs come from fixed_encoder, targets from the *_target copies.
        self.critic_target = Critic(obs_dim, action_dim, args.zs_dim, args.hidden_dim)
        self.fixed_encoder = Encoder(obs_dim, action_dim, args.zs_dim, args.hidden_dim)
        self.fixed_encoder_target = Encoder(obs_dim, action_dim, args.zs_dim, args.hidden_dim)
        for module in (self.critic_target, self.fixed_encoder, self.fixed_encoder_target):
            module.requires_grad_(False)
        self.refresh_targets()

    def evaluate(self, obs, raw_obs, action, target=False):
        """(twin Q (B, 2), psi (B, d)). psi is a function of the action (the actor climbs it); the critic
        parameters it reads only ever get gradients from the critic loss, so per refit it is a fixed basis."""
        encoder = self.fixed_encoder_target if target else self.fixed_encoder
        zs = encoder.zs(obs)
        twin, h = (self.critic_target if target else self.critic)(obs, action, encoder.zsa(zs, action), zs)
        psi = torch.cat([self.critic_weight * F.normalize(h, dim=1), self.halfspace_weight * self.halfspaces(raw_obs, action)], 1)
        return twin, psi

    def q_values(self, obs, action, target=False):
        encoder = self.fixed_encoder_target if target else self.fixed_encoder
        zs = encoder.zs(obs)
        return (self.critic_target if target else self.critic)(obs, action, encoder.zsa(zs, action), zs)[0]

    @torch.no_grad()
    def refresh_targets(self):
        for destination, source in ((self.critic_target, self.critic),
                                    (self.fixed_encoder_target, self.fixed_encoder),
                                    (self.fixed_encoder, self.encoder)):
            torch._foreach_copy_(list(destination.parameters()), list(source.parameters()))


def critic_loss(agent, obs, action, next_obs, reward, discount):
    """The mean critic: TD7 twin on its own code-0 (exploit) targets."""
    with torch.no_grad():
        next_zs = agent.encoder.zs(next_obs)
        code = torch.zeros(obs.shape[0], agent.actor.net[0].in_features - obs.shape[1], device=obs.device)
        target = reward + discount * agent.q_values(next_obs, agent.actor(next_obs, code), target=True).min(1).values
    encoder_loss = F.mse_loss(agent.encoder.zsa(agent.encoder.zs(obs), action), next_zs)
    q = agent.q_values(obs, action)
    return encoder_loss, (q - target[:, None]).square().mean(), q.detach().mean(), \
        (target - q.detach().mean(1)).square().mean()


def actor_loss(agent, obs, raw_obs, sample, codes, weights):
    """First half of the rows (code 0) ascend Q_theta; second half ascend Q_k for their sample k."""
    rows = obs.shape[0]
    code = torch.cat([torch.zeros_like(codes[sample]), codes[sample]])
    both, both_raw = torch.cat([obs, obs]), torch.cat([raw_obs, raw_obs])
    action = agent.actor(both, code)
    twin, psi = agent.evaluate(both, both_raw, action)
    epi = (psi[rows:] * weights[sample]).sum(1)
    q = twin.mean(1) + torch.cat([torch.zeros_like(epi), epi])
    explore = (action[rows:] - action[:rows]).abs().mean()
    return -q.mean(), q[:rows].mean(), explore


def posterior_chunk(agent, obs, raw_obs, action, next_obs, raw_next, reward, discount, noise, codes, sigma):
    """A window chunk's contribution to every sample's Gram D_k^T D_k (K, d, d) and moment D_k^T y_k (K, d).

    Each sample bootstraps through its own action a_k(s'). Called right after the critic update, when the
    targets were just refreshed (online == target), so one forward serves psi and the bootstrap value."""
    samples, rows = codes.shape[0], obs.shape[0]
    twin, psi = agent.evaluate(obs, raw_obs, action)
    next_all = next_obs.repeat(samples, 1)
    next_action = agent.actor(next_all, codes.repeat_interleave(rows, 0))
    twin_next, psi_next = agent.evaluate(next_all, raw_next.repeat(samples, 1), next_action)
    d = psi.shape[1]
    design = psi[None] - discount[None, :, None] * psi_next.view(samples, rows, d)
    residual = reward[None] + discount[None] * twin_next.min(1).values.view(samples, rows) - twin.mean(1)[None]
    y = residual + sigma * noise.T
    gram = design.transpose(1, 2) @ design
    moment = (design.transpose(1, 2) @ y[..., None]).squeeze(-1)
    return gram, moment, residual.square().sum(1)


def solve_samples(gram, moment, prior_draw, lam, rank_floor):
    """w_k = (G + l I)^-1 (m + l w0) in G's eigenbasis; FP32-null directions keep the prior draw exactly."""
    evals, evecs = torch.linalg.eigh(gram)
    keep = evals > rank_floor * evals[..., -1:].clamp(min=0)
    proj = (evecs.transpose(-1, -2) @ moment[..., None]).squeeze(-1)
    proj = torch.where(keep, proj, 0.0)  # moment lies in range(G); its null component is rounding noise
    prior = (evecs.transpose(-1, -2) @ prior_draw[..., None]).squeeze(-1)
    coeff = (proj + lam * prior) / (torch.where(keep, evals, 0.0) + lam)
    return (evecs @ coeff[..., None]).squeeze(-1), keep.float().sum(-1)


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


def main():
    args = tyro.cli(Args)
    assert torch.cuda.is_available(), "CUDA is required"
    assert args.critic_updates % args.target_refresh == 0, "the refit assumes targets were just refreshed"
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
    assert batch % args.posterior_chunk == 0
    samples = args.num_envs - 1

    agent = Agent(obs_dim, action_dim, args).to(device)
    feature_dim = args.hidden_dim + args.halfspace_features
    adam = dict(fused=True)
    encoder_optimizer = torch.optim.Adam(agent.encoder.parameters(), lr=args.encoder_lr, **adam)
    critic_optimizer = torch.optim.Adam(agent.critic.parameters(), lr=args.critic_lr, **adam)
    actor_optimizer = torch.optim.Adam(agent.actor.parameters(), lr=args.actor_lr, **adam)

    f32 = dict(device=device, dtype=torch.float32)
    rows = args.window * batch  # K window slots of one rollout each; slot j holds rows [j * batch, (j + 1) * batch)
    data = {name: torch.zeros(rows, width, **f32) for name, width in (
        ("obs", obs_dim), ("next_obs", obs_dim), ("raw_obs", obs_dim), ("raw_next", obs_dim),
        ("action", action_dim), ("noise", samples))}
    data.update(reward=torch.zeros(rows, **f32), discount=torch.zeros(rows, **f32))
    slots = {name: tensor.view(args.window, batch, *tensor.shape[1:]) for name, tensor in data.items()}
    data["noise"].normal_()  # c_{i,k}
    filled_rows = torch.zeros((), **f32)
    # posterior state read by the captured actor step
    weights = torch.zeros(samples, feature_dim, **f32)
    codes = torch.zeros(samples, args.code_dim, **f32)
    prior_unit = torch.randn(samples, feature_dim, **f32)  # w0_k / beta
    projection = torch.randn(args.code_dim, feature_dim, **f32) / math.sqrt(feature_dim)
    pending = np.zeros(samples, dtype=bool)  # samples whose episode ended: redraw (c_k, w0_k) at the next refit
    # encoder, critic loss, q, td mse | actor q, explore, actor loss
    metrics = torch.zeros(7, **f32)

    maybe_compile = ((lambda fn: torch.compile(fn, fullgraph=True, dynamic=False, options={"triton.cudagraphs": False}))
                     if args.compile else (lambda fn: fn))
    compiled_critic_loss, compiled_actor_loss = maybe_compile(critic_loss), maybe_compile(actor_loss)
    compiled_chunk = maybe_compile(posterior_chunk)

    def critic_step():
        index = (torch.rand(args.critic_batch_size, device=device) * filled_rows).long()
        encoder_optimizer.zero_grad(set_to_none=False)
        critic_optimizer.zero_grad(set_to_none=False)
        encoder_loss, loss, q, td = compiled_critic_loss(
            agent, data["obs"][index], data["action"][index], data["next_obs"][index], data["reward"][index],
            data["discount"][index])
        (encoder_loss + loss).backward()
        encoder_optimizer.step()
        critic_optimizer.step()
        with torch.no_grad():
            metrics[:4].add_(torch.stack([encoder_loss.detach(), loss.detach(), q, td]))

    def actor_step():
        index = (torch.rand(args.actor_batch_size, device=device) * filled_rows).long()
        sample = torch.randint(0, samples, (args.actor_batch_size,), device=device)
        actor_optimizer.zero_grad(set_to_none=False)
        loss, q, explore = compiled_actor_loss(agent, data["obs"][index], data["raw_obs"][index], sample, codes,
                                               weights)
        loss.backward(inputs=list(agent.actor.parameters()))
        actor_optimizer.step()
        with torch.no_grad():
            metrics[4:].add_(torch.stack([q.detach(), explore.detach(), loss.detach()]))

    replay_window = ReplayWindow()
    critic_graph, actor_graph = capture_steps(
        [critic_step, actor_step], optimizers=[encoder_optimizer, critic_optimizer, actor_optimizer],
        state_tensors=[metrics])

    @torch.no_grad()
    def refit(filled, slot, beta, sigma):
        """Exact posterior samples over the whole re-expressed window (see header)."""
        for k in np.flatnonzero(pending):
            data["noise"][:, k].normal_()
            prior_unit[k].normal_()
        pending[:] = False
        gram = torch.zeros(samples, feature_dim, feature_dim, **f32)
        moment = torch.zeros(samples, feature_dim, **f32)
        residual_sq = torch.zeros(samples, **f32)
        sigma_t = torch.tensor(sigma, **f32)
        for start in range(0, filled * batch, args.posterior_chunk):
            part = slice(start, start + args.posterior_chunk)
            g, m, r = compiled_chunk(agent, data["obs"][part], data["raw_obs"][part], data["action"][part],
                                     data["next_obs"][part], data["raw_next"][part], data["reward"][part],
                                     data["discount"][part], data["noise"][part], codes, sigma_t)
            gram += g
            moment += m
            residual_sq += r
        lam = torch.tensor(sigma * sigma / (beta * beta), **f32)
        w, kept = solve_samples(gram, moment, beta * prior_unit, lam, args.rank_floor)
        weights.copy_(w)
        codes.copy_(w @ projection.T / beta)
        # spread across samples of Q_k - Q_theta: on-policy (exploit action) vs uniformly random actions
        part = slice(slot * batch, slot * batch + args.posterior_chunk)  # newest rollout
        obs, raw = data["obs"][part], data["raw_obs"][part]
        exploit = agent.actor(obs, torch.zeros(obs.shape[0], args.code_dim, **f32))
        on = (agent.evaluate(obs, raw, exploit)[1] @ weights.T).std(1).mean()
        off = (agent.evaluate(obs, raw, torch.rand_like(exploit) * 2 - 1)[1] @ weights.T).std(1).mean()
        return {"belief/spread_on_policy": float(on), "belief/spread_random_action": float(off),
                "belief/spread_on_over_beta": float(on) / beta, "belief/spread_random_over_beta": float(off) / beta,
                "belief/constrained_dims": float(kept.mean()), "belief/weight_norm": float(w.norm(dim=1).mean()),
                "belief/sample_residual_rms": math.sqrt(float(residual_sq.mean()) / (filled * batch))}

    host_actor = make_host_mirror(agent.actor.net, args.num_envs)
    joint = np.zeros((args.num_envs, obs_dim + args.code_dim), dtype=np.float32)
    env_codes = np.zeros((args.num_envs, args.code_dim), dtype=np.float32)  # env 0: code 0 (exploit)
    reward_low, reward_high = math.inf, -math.inf
    sigma = 0.0

    @torch.no_grad()
    def reexpress(order, mean, scale):
        for k in order:
            slots["obs"][k].copy_(((slots["raw_obs"][k] - mean) / scale).clamp(-10.0, 10.0))
            slots["next_obs"][k].copy_(((slots["raw_next"][k] - mean) / scale).clamp(-10.0, 10.0))

    def act(observations):
        joint[:, :obs_dim] = observations
        joint[:, obs_dim:] = env_codes
        action = np.tanh(host_actor(joint))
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
                    pending |= np.logical_or(terminated, truncated)[1:]
                global_step += args.num_envs
                for index, info in enumerate(infos.get("final_info", ())):
                    if info and "episode" in info:
                        if suppress[index]:
                            suppress[index] = False
                            continue
                        writer.add_scalar("charts/episodic_return", float(info["episode"]["r"]), global_step)
                        writer.add_scalar("charts/episodic_length", float(info["episode"]["l"]), global_step)
                        writer.add_scalar("charts/exploit_return" if index == 0 else "charts/thompson_return",
                                          float(info["episode"]["r"]), global_step)

            with timer.span("data"), torch.no_grad():
                rollout = transfer.upload()
                mean = torch.as_tensor(obs_norm.means[0], **f32)
                scale = torch.as_tensor(np.sqrt(obs_norm.variances[0] + 1e-8), **f32)
                raw_o = rollout.fields["raw_obs"].flatten(0, 1)
                slot = (iteration - 1) % args.window
                slots["raw_obs"][slot].copy_(raw_o)
                slots["raw_next"][slot].copy_(rollout.fields["raw_next"].flatten(0, 1))
                slots["action"][slot].copy_(rollout.fields["action"].flatten(0, 1))
                slots["reward"][slot].copy_(rollout.rewards.flatten())
                slots["discount"][slot].copy_(args.gamma * (1.0 - rollout.terminations.flatten()))
                slots["noise"][slot].normal_()
                filled = min(iteration, args.window)
                filled_rows.fill_(filled * batch)
                order = [(slot - filled + 1 + k) % args.window for k in range(filled)]  # newest last
                reexpress(order, mean, scale)
                low, high = torch.aminmax(slots["reward"][slot])
                reward_low, reward_high = min(reward_low, float(low)), max(reward_high, float(high))
                if iteration == 1:
                    agent.halfspaces.start(raw_o, slots["action"][slot])
                beta = args.prior_scale * (reward_high - reward_low) / (1.0 - args.gamma)
                # behavior divergence: the actions each env took vs today's exploit action at the same states
                exploit = agent.actor(slots["obs"][slot], torch.zeros(batch, args.code_dim, **f32))
                divergence = (slots["action"][slot] - exploit).abs().mean(1).view(args.num_steps, args.num_envs).mean(0)
                divergence = divergence.tolist()

            with timer.span("update"):
                metrics.zero_()
                for update in range(1, args.critic_updates + 1):
                    replay_window.replay(critic_graph)
                    if update % args.target_refresh == 0:
                        agent.refresh_targets()
                values = metrics[:4].tolist()
                sigma = math.sqrt(values[3] / args.critic_updates)  # the mean critic's TD residual scale

            belief = {}
            if args.sample_belief:
                with timer.span("posterior"):
                    belief = refit(filled, slot, beta, sigma)
                    env_codes[1:] = codes.cpu().numpy()

            with timer.span("update"):
                for _ in range(args.actor_updates):
                    replay_window.replay(actor_graph)
                values += metrics[4:].tolist()

            critic_n, actor_n = args.critic_updates, args.actor_updates
            scalars = {
                "losses/encoder_loss": values[0] / critic_n, "losses/critic_loss": values[1] / critic_n,
                "losses/q_values": values[2] / critic_n, "belief/td_rms": sigma,
                "losses/actor_q": values[4] / actor_n, "belief/explore_dist": values[5] / actor_n,
                "losses/actor_loss": values[6] / actor_n, "belief/beta": beta,
                "belief/behavior_divergence": float(np.mean(divergence[1:])),
                "belief/behavior_divergence_max": float(np.max(divergence[1:])),
                "belief/exploit_divergence": divergence[0], **belief,
            }
            for name, value in scalars.items():
                writer.add_scalar(name, value, global_step)
            elapsed = time.perf_counter() - interval_start
            writer.add_scalar("charts/SPS", int((global_step - interval_step) / elapsed), global_step)
            for name, stats in timer.summary().items():
                writer.add_scalar(f"time/{name}_s", stats["total_s"], global_step)
            timer.reset()
            interval_start, interval_step = time.perf_counter(), global_step
            if iteration % 10 == 0 or iteration == 1:
                print(f"iter={iteration} step={global_step} sps={int((global_step) / (time.perf_counter() - start_time))} "
                      + " ".join(f"{k.split('/')[-1]}={v:.4g}" for k, v in scalars.items()), flush=True)
    finally:
        resources.close()


if __name__ == "__main__":
    main()

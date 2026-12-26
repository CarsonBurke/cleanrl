# TD7 ONE RULE v1: one rule decides what the learner lives for, episode by episode, over its whole life. Networks: td7_practice_control_v2.
#
# A goal is a direction in (pay, change of every sensor); pay is one goal among a continuum. One linear memory, a row per episode, never reset, foretells
# what an episode pays once the learner has put sqrt(n) of practice into a goal, and how sure that is. Each episode goes to the goal of largest index:
# the largest sure pay per episode that practising it for b more episodes, and then living the better of the two, is worth giving up for the rest of
# the life. The best self so far, frozen, is a goal with b = 0. Exploring, staying and stopping are to come out of that; none is set by hand.
#   By hand: sqrt(n) as the course of practice; half of the batches on the goal lived now, half on goals lived before (the rule prices episodes, and
#   updates cost none); the grids of the memory's prior and drift, whose values its own forecasts choose.
#   What would refute it is fixed in benchmarks/one_rule/DESIGN.md. Decisions with their forecasts: decisions.jsonl.
# life/total_pay counts a broken episode as 0; life/total_pay_steps leaves out only the broken steps. Both include the random phase.
import copy
import json
import os
import random
import time
from dataclasses import dataclass
from math import erf

import gymnasium as gym
import mujoco
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import tyro
from torch.utils.tensorboard import SummaryWriter

from cleanrl.shared.graph_step import capture_steps
from cleanrl.shared.runtime import configure_runtime
from cleanrl.shared.timing import PhaseTimer


@dataclass
class Args:
    exp_name: str = os.path.basename(__file__)[: -len(".py")]
    """the name of this experiment"""
    seed: int = 1
    """seed of the experiment"""
    save_model: bool = True
    """save the policy at every sweep and at the end into the `runs/{run_name}` folder"""
    compile: bool = True
    """compile the losses with Inductor before capturing the train-step graphs"""

    # Algorithm specific arguments
    env_id: str = "HalfCheetah-v4"
    """the id of the environment"""
    total_timesteps: int = 500000
    """the life; the rule counts the episodes left in it"""
    updates_per_step: int = 2
    """training steps per lived step"""
    learning_starts: int = 25000
    """timesteps of uniform-random actions before training starts"""
    eval_freq: int = 10000
    """evaluate every N env steps"""
    eval_eps: int = 5
    """number of evaluation episodes (run as one batched rollout)"""
    buffer_size: int = 1000000
    """the replay memory buffer size"""
    batch_size: int = 256
    """the batch size of sample from the replay memory"""
    gamma: float = 0.99
    """the discount factor gamma"""
    target_update_rate: int = 250
    """hard-update the target networks and fixed encoders every N training steps"""
    exploration_noise: float = 0.1
    """the scale of exploration noise (used only when sd_noise=False, i.e. baseline TD7 behavior)"""
    sd_noise: bool = True
    """use SAC-style state-dependent Gaussian noise (learned log_std head) for exploration and the
    actor update; False falls back to exact baseline TD7 with fixed exploration_noise"""
    target_sigma: float = 0.1
    """target per-dim exploration std the alpha autotuner holds the average sigma near (TD3 budget)"""
    alpha_lr: float = 1e-3
    """learning rate of the alpha (log_alpha) optimizer"""
    target_policy_noise: float = 0.2
    """the scale of target policy smoothing noise"""
    noise_clip: float = 0.5
    """noise clip parameter of the Target Policy Smoothing Regularization"""
    policy_freq: int = 2
    """the frequency of training the policy (delayed)"""
    lap_alpha: float = 0.4
    """LAP prioritization exponent"""
    min_priority: float = 1.0
    """LAP minimum priority (and Huber loss threshold)"""
    become: bool = True
    """a backup may continue as the other drawn self when that is worth more to this one"""
    save_freq: int = 25000
    """save the networks every N env steps"""
    zs_dim: int = 256
    """dimensionality of the SALE embeddings"""
    hidden_dim: int = 256
    """hidden layer width of all networks"""
    encoder_lr: float = 3e-4
    """the learning rate of the encoder optimizer"""
    critic_lr: float = 3e-4
    """the learning rate of the critic optimizer"""
    actor_lr: float = 3e-4
    """the learning rate of the actor optimizer"""


# Log-std bounds of the state-dependent Gaussian: sigma in [~6.7e-3, 1] for actions in [-1, 1].
LOG_STD_MIN = -5
LOG_STD_MAX = 0


def avg_l1_norm(x, eps=1e-8):
    return x / x.abs().mean(-1, keepdim=True).clamp(min=eps)


def lap_huber(td_loss, min_priority=1.0):
    return torch.where(td_loss < min_priority, 0.5 * td_loss.pow(2), min_priority * td_loss).sum(1).mean()


class Actor(nn.Module):
    def __init__(self, state_dim, action_dim, want_dim, zs_dim=256, hdim=256, state_dependent=False):
        super().__init__()
        self.state_dependent = state_dependent
        self.l0 = nn.Linear(state_dim + want_dim, hdim)
        self.l1 = nn.Linear(zs_dim + hdim + want_dim, hdim)
        self.l2 = nn.Linear(hdim, hdim)
        self.l3 = nn.Linear(hdim, action_dim)
        if state_dependent:
            self.l3_logstd = nn.Linear(hdim, action_dim)

    def forward(self, state, zs, want):
        a = avg_l1_norm(self.l0(torch.cat([state, want], 1)))
        a = torch.cat([a, zs, want], 1)
        a = F.relu(self.l1(a))
        a = F.relu(self.l2(a))
        mu = torch.tanh(self.l3(a))
        if not self.state_dependent:
            return mu, None
        log_std = torch.tanh(self.l3_logstd(a))
        return mu, LOG_STD_MIN + 0.5 * (LOG_STD_MAX - LOG_STD_MIN) * (log_std + 1)


class Encoder(nn.Module):
    def __init__(self, state_dim, action_dim, zs_dim=256, hdim=256):
        super().__init__()
        self.zs1 = nn.Linear(state_dim, hdim)
        self.zs2 = nn.Linear(hdim, hdim)
        self.zs3 = nn.Linear(hdim, zs_dim)
        self.zsa1 = nn.Linear(zs_dim + action_dim, hdim)
        self.zsa2 = nn.Linear(hdim, hdim)
        self.zsa3 = nn.Linear(hdim, zs_dim)

    def zs(self, state):
        zs = F.elu(self.zs1(state))
        zs = F.elu(self.zs2(zs))
        return avg_l1_norm(self.zs3(zs))

    def zsa(self, zs, action):
        zsa = F.elu(self.zsa1(torch.cat([zs, action], 1)))
        zsa = F.elu(self.zsa2(zsa))
        return self.zsa3(zsa)


class EnsembleLinear(nn.Module):
    """``members`` independent nn.Linear layers applied to (members, batch, in) as one baddbmm."""

    def __init__(self, members, in_features, out_features):
        super().__init__()
        bound = in_features**-0.5  # nn.Linear's default init bound, for weight and bias
        self.weight = nn.Parameter(torch.empty(members, in_features, out_features).uniform_(-bound, bound))
        self.bias = nn.Parameter(torch.empty(members, 1, out_features).uniform_(-bound, bound))

    def forward(self, x):
        return torch.baddbmm(self.bias, x, self.weight)


class TwinCritic(nn.Module):
    """TD7's two critics, fused. Each outputs psi(s, a, want): discounted future (pay, sensors) of that self."""

    def __init__(self, state_dim, action_dim, want_dim, zs_dim=256, hdim=256):
        super().__init__()
        self.hdim = hdim
        self.q0 = nn.Linear(state_dim + action_dim + want_dim, 2 * hdim)  # q01 and q02 side by side
        self.q1 = EnsembleLinear(2, 2 * zs_dim + hdim + want_dim, hdim)
        self.q2 = EnsembleLinear(2, hdim, hdim)
        self.q3 = EnsembleLinear(2, hdim, want_dim)
        # Match nn.Linear(state_dim + action_dim + want_dim, hdim) init per member (bound from fan_in, not 2*hdim).
        bound = (state_dim + action_dim + want_dim) ** -0.5
        nn.init.uniform_(self.q0.weight, -bound, bound)
        nn.init.uniform_(self.q0.bias, -bound, bound)

    def forward(self, state, action, zsa, zs, want):
        batch = state.shape[0]
        h = avg_l1_norm(self.q0(torch.cat([state, action, want], 1)).view(batch, 2, self.hdim)).transpose(0, 1)
        embeddings = torch.cat([zsa, zs, want], 1).expand(2, batch, -1)
        h = F.elu(self.q1(torch.cat([h, embeddings], 2)))
        h = F.elu(self.q2(h))
        return self.q3(h).transpose(0, 1)  # (batch, 2, want_dim)


def judge(psi, want):
    """(batch, 2, k) successor features judged by (batch, k) wants -> (batch, 2) values."""
    return torch.bmm(psi, want.unsqueeze(2)).squeeze(2)


class HostPolicy:
    """NumPy mirror of fixed_encoder.zs + actor for acting without touching the GPU.

    ``refresh`` pulls the device weights in one flat D2H copy; call it whenever the device policy
    changes (after every training burst).
    """

    def __init__(self, encoder: Encoder, actor: Actor):
        self.state_dependent = actor.state_dependent
        head_w = [actor.l3.weight] + ([actor.l3_logstd.weight] if self.state_dependent else [])
        head_b = [actor.l3.bias] + ([actor.l3_logstd.bias] if self.state_dependent else [])
        self._sources = [
            (encoder.zs1.weight,), (encoder.zs1.bias,), (encoder.zs2.weight,), (encoder.zs2.bias,),
            (encoder.zs3.weight,), (encoder.zs3.bias,), (actor.l0.weight,), (actor.l0.bias,),
            (actor.l1.weight,), (actor.l1.bias,), (actor.l2.weight,), (actor.l2.bias,),
            tuple(head_w), tuple(head_b),
        ]
        shapes = [(sum(t.shape[0] for t in group),) + tuple(group[0].shape[1:]) for group in self._sources]
        self._flat = np.zeros(sum(int(np.prod(s)) for s in shapes), dtype=np.float32)
        self._views, offset = [], 0
        for shape in shapes:
            size = int(np.prod(shape))
            view = self._flat[offset : offset + size].reshape(shape)
            self._views.append(view.T if view.ndim == 2 else view)  # weights as (in, out)
            offset += size
        self.action_dim = actor.l3.out_features

    def refresh(self):
        flat = torch.cat([t.detach().reshape(-1) for group in self._sources for t in group])
        self._flat[:] = flat.cpu().numpy()

    def frozen(self):
        """A copy that later refreshes do not touch."""
        twin = copy.copy(self)
        twin._flat, twin._views, offset = self._flat.copy(), [], 0
        for view in self._views:
            size = view.size
            shape = view.T.shape
            twin._views.append(twin._flat[offset : offset + size].reshape(shape).T)  # as in __init__; .T of a vector is itself
            offset += size
        return twin

    def __call__(self, state, want):
        (w1, b1, w2, b2, w3, b3, w0, b0, wl1, bl1, wl2, bl2, wh, bh) = self._views
        zs = state @ w1 + b1
        zs = np.where(zs > 0, zs, np.expm1(np.minimum(zs, 0)))
        zs = zs @ w2 + b2
        zs = np.where(zs > 0, zs, np.expm1(np.minimum(zs, 0)))
        zs = zs @ w3 + b3
        zs /= np.maximum(np.abs(zs).mean(-1, keepdims=True), 1e-8)
        a = np.concatenate([state, want], 1) @ w0 + b0
        a /= np.maximum(np.abs(a).mean(-1, keepdims=True), 1e-8)
        a = np.maximum(np.concatenate([a, zs, want], 1) @ wl1 + bl1, 0)
        a = np.maximum(a @ wl2 + bl2, 0)
        out = a @ wh + bh
        mu = np.tanh(out[:, : self.action_dim])
        if not self.state_dependent:
            return mu, None
        log_std = LOG_STD_MIN + 0.5 * (LOG_STD_MAX - LOG_STD_MIN) * (np.tanh(out[:, self.action_dim :]) + 1)
        return mu, log_std


class TD7Agent:
    def __init__(self, state_dim, action_dim, coords, max_episode_steps, args: Args, device, writer: SummaryWriter):
        self.args = args
        self.device = device
        self.writer = writer
        self.state_dim, self.action_dim = state_dim, action_dim
        self.coords, self.want_dim = coords, 1 + coords  # real pay, then the change of every observed coordinate
        adam = dict(fused=True)

        self.actor = Actor(state_dim, action_dim, self.want_dim, args.zs_dim, args.hidden_dim, args.sd_noise).to(device)
        self.actor_target = Actor(state_dim, action_dim, self.want_dim, args.zs_dim, args.hidden_dim, args.sd_noise).to(device)
        self.critic = TwinCritic(state_dim, action_dim, self.want_dim, args.zs_dim, args.hidden_dim).to(device)
        self.critic_target = TwinCritic(state_dim, action_dim, self.want_dim, args.zs_dim, args.hidden_dim).to(device)
        self.encoder = Encoder(state_dim, action_dim, args.zs_dim, args.hidden_dim).to(device)
        self.fixed_encoder = Encoder(state_dim, action_dim, args.zs_dim, args.hidden_dim).to(device)
        self.fixed_encoder_target = Encoder(state_dim, action_dim, args.zs_dim, args.hidden_dim).to(device)
        for target, source in (
            (self.actor_target, self.actor),
            (self.critic_target, self.critic),
            (self.fixed_encoder, self.encoder),
            (self.fixed_encoder_target, self.encoder),
        ):
            target.load_state_dict(source.state_dict())
            target.requires_grad_(False)
        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=args.actor_lr, **adam)
        self.critic_optimizer = torch.optim.Adam(self.critic.parameters(), lr=args.critic_lr, **adam)
        self.encoder_optimizer = torch.optim.Adam(self.encoder.parameters(), lr=args.encoder_lr, **adam)
        # (destination, source) pairs of every hard update, in TD7's order (target before fixed).
        self._hard_updates = [
            (list(self.actor_target.parameters()), list(self.actor.parameters())),
            (list(self.critic_target.parameters()), list(self.critic.parameters())),
            (list(self.fixed_encoder_target.parameters()), list(self.fixed_encoder.parameters())),
            (list(self.fixed_encoder.parameters()), list(self.encoder.parameters())),
        ]

        # Entropy is confined to the actor loss; autotuning holds the mean sigma near target_sigma.
        optimizers = [self.encoder_optimizer, self.critic_optimizer, self.actor_optimizer]
        if args.sd_noise:
            self.target_entropy = action_dim * float(np.log(args.target_sigma))
            self.log_alpha = torch.zeros((), device=device, requires_grad=True)
            self.alpha_optimizer = torch.optim.Adam([self.log_alpha], lr=args.alpha_lr, **adam)
            optimizers.append(self.alpha_optimizer)

        # Replay storage: rows are [state | action | next_state | change | reward | not_done].
        self.row_dim = 2 * state_dim + action_dim + coords + 2
        self.storage = torch.zeros(args.buffer_size, self.row_dim, device=device)
        self.priority = torch.zeros(args.buffer_size, device=device)  # zero == empty slot, never sampled
        # Index of the last filled slot. A parallel scan can drift a few ulps through the all-zero
        # tail in either direction, so draws are scaled by csum[last] and indices clamped to last.
        self.last = torch.zeros(1, dtype=torch.long, device=device)
        self.ptr = 0
        self.size = 0
        self.staging = torch.zeros(max_episode_steps, self.row_dim, pin_memory=True)
        self.staging_np = self.staging.numpy()
        self.staged = 0

        f32 = dict(device=device, dtype=torch.float32)
        self.max_priority = torch.ones((), **f32)
        self.running_max = torch.full((), -1e8, **f32)
        self.running_min = torch.full((), 1e8, **f32)
        self.max_target = torch.zeros((), **f32)
        self.min_target = torch.zeros((), **f32)
        # Changes are put on the pay's scale with replay statistics, refreshed at every upload. Not centred: no change is 0.
        self.change_scale = torch.ones(coords, **f32)
        # Every goal lived for so far, one row per episode; the host appends between bursts. The last row is the goal lived for now.
        self.goals = torch.zeros(args.total_timesteps // max_episode_steps * 4, self.want_dim, **f32)
        self.goals[0, 0] = 1
        self.lived = torch.ones((), **f32)
        self.metric_names = ["encoder_loss", "critic_loss", "q_values", "actor_loss", "sigma_mean", "sigma_min", "sigma_max",
                             "pay_became", "pay_gain"]
        self.metrics = torch.zeros(len(self.metric_names), **f32)

        maybe_compile = (
            (lambda fn: torch.compile(fn, fullgraph=True, dynamic=False, options={"triton.cudagraphs": False}))
            if args.compile
            else (lambda fn: fn)
        )
        self._encoder_loss = maybe_compile(self._encoder_loss_fn)
        self._critic_loss = maybe_compile(self._critic_loss_fn)
        self._actor_loss = maybe_compile(self._actor_loss_fn)
        self._entropy = maybe_compile(self._entropy_fn)
        # training_steps % policy_freq == 0 selects the actor-step graph (TD7's delayed update).
        self.graphs = capture_steps(
            [self._make_step(update_actor=False), self._make_step(update_actor=True)],
            optimizers=optimizers,
            state_tensors=[self.priority, self.max_priority, self.running_max, self.running_min, self.metrics],
        )

        self.policy = HostPolicy(self.fixed_encoder, self.actor)
        self.policy.refresh()
        self.training_steps = 0

    # ---- replay -------------------------------------------------------------------------------
    def stage(self, state, action, next_state, change, reward, done):
        row = self.staging_np[self.staged]
        s, a = self.state_dim, self.action_dim
        row[:s] = state
        row[s : s + a] = action
        row[s + a : 2 * s + a] = next_state
        row[2 * s + a : -2] = change
        row[-2] = reward
        row[-1] = 1.0 - done
        self.staged += 1

    def flush(self):
        """Upload the staged episode; new rows get the current max priority, as in LAP's add()."""
        n = self.staged
        index = (self.ptr + torch.arange(n, device=self.device)) % self.args.buffer_size
        self.storage.index_copy_(0, index, self.staging[:n].to(self.device))
        self.priority.index_put_((index,), self.max_priority.expand(n))
        self.ptr = (self.ptr + n) % self.args.buffer_size
        self.size = min(self.size + n, self.args.buffer_size)
        self.last.fill_(self.size - 1)
        self.staged = 0
        s, a = self.state_dim, self.action_dim
        rows = self.storage[: self.size]
        self.change_scale.copy_(rows[:, -2].std() / rows[:, 2 * s + a : -2].square().mean(0).sqrt().clamp(min=1e-6))

    def add_goal(self, goal, first):
        """The goal of the episode to come; the first one replaces the placeholder."""
        if not first:
            self.lived += 1
        self.goals[int(self.lived.item()) - 1] = torch.from_numpy(np.asarray(goal, dtype=np.float32))

    # ---- losses -------------------------------------------------------------------------------
    def _split(self, batch):
        s, a = self.state_dim, self.action_dim
        return batch[:, :s], batch[:, s : s + a], batch[:, s + a : 2 * s + a], batch[:, 2 * s + a : -2], batch[:, -2:-1], batch[:, -1:]

    def _encoder_loss_fn(self, batch):
        state, action, next_state, _, _, not_done = self._split(batch)
        with torch.no_grad():
            next_zs = self.encoder.zs(next_state)
        pred_zs = self.encoder.zsa(self.encoder.zs(state), action)
        # Only a break ends a life here, and where the body went is then unknown: those rows hold no transition to learn.
        return ((pred_zs - next_zs).square() * not_done).mean()

    def _draw_wants(self, n, now):
        """n goals out of the record of the life, one row per episode; a share ``now`` is the goal lived for now."""
        u = torch.rand(2, n, device=self.device)
        row = torch.where(u[0] < now, self.lived - 1, (u[1] * self.lived).floor()).clamp(max=self.lived - 1)
        return self.goals.index_select(0, row.long())

    def _critic_loss_fn(self, batch, noise, p, o, q, min_target, max_target):
        state, action, next_state, change, reward, not_done = self._split(batch)
        args, n = self.args, batch.shape[0]
        with torch.no_grad():
            felt = torch.cat([reward, change * self.change_scale], 1)
            zs2 = self.fixed_encoder_target.zs(next_state)
            noise = (noise * args.target_policy_noise).clamp(-args.noise_clip, args.noise_clip)
            # The next state continued as self p (first half) and as self o (second half), same smoothing noise.
            selves, s2, z2 = torch.cat([p, o]), next_state.repeat(2, 1), zs2.repeat(2, 1)
            next_mu, _ = self.actor_target(s2, z2, selves)
            next_action = (next_mu + noise.repeat(2, 1)).clamp(-1, 1)
            zsa2 = self.fixed_encoder_target.zsa(z2, next_action)
            psi2 = self.critic_target(s2, next_action, zsa2, z2, selves)
            stay, turn = judge(psi2[:n], p).min(1)[0], judge(psi2[n:], p).min(1)[0]
            become = (turn > stay) & args.become
            psi2 = torch.where(become[:, None, None], psi2[n:], psi2[:n])
            q_next = torch.stack([judge(psi2, p).min(1)[0], judge(psi2, q).min(1)[0]], 1).clamp(min_target, max_target)
            felt = torch.stack([(felt * p).sum(1), (felt * q).sum(1)], 1)
            q_target = felt + not_done * args.gamma * q_next  # (batch, 2 judges)
            fixed_zs = self.fixed_encoder.zs(state)
            fixed_zsa = self.fixed_encoder.zsa(fixed_zs, action)
            # How often, and by how much, the pure pay self would rather go on as the other self.
            pay = (p[:, 0] > 0.99999).float()
            count = pay.sum().clamp(min=1)
            became, gain = (become * pay).sum() / count, ((turn - stay).clamp(min=0) * pay).sum() / count
        psi = self.critic(state, action, fixed_zsa, fixed_zs, p)
        value = torch.stack([judge(psi, p), judge(psi, q)], 1)  # (batch, 2 judges, 2 critics)
        td = (value - q_target.unsqueeze(2)).abs()
        loss = 0.5 * (lap_huber(td[:, 0], args.min_priority) + lap_huber(td[:, 1], args.min_priority))
        td = td.detach().flatten(1)
        return loss, td, q_target.max(), q_target.min(), value[:, 0].detach().mean(), fixed_zs, became, gain

    def _actor_loss_fn(self, state, fixed_zs, p, eps, alpha):
        mu, log_std = self.actor(state, fixed_zs, p)
        # Reparameterized a = mu + sigma*eps (grad to mean and log_std head), unclamped as in the base.
        action = mu + log_std.exp() * eps if self.args.sd_noise else mu
        psi = self.critic(state, action, self.fixed_encoder.zsa(fixed_zs, action), fixed_zs, p)
        loss = -judge(psi, p).mean()  # TD7 averages both critics
        if self.args.sd_noise:
            loss = loss - alpha * log_std.sum(-1).mean()
        return loss, log_std

    def _entropy_fn(self, state, fixed_zs, p):
        with torch.no_grad():
            return self.actor(state, fixed_zs, p)[1].sum(-1)

    # ---- train step ---------------------------------------------------------------------------
    def _make_step(self, update_actor):
        args, device = self.args, self.device

        def step():
            csum = torch.cumsum(self.priority, 0)
            ind = torch.searchsorted(csum, torch.rand(args.batch_size, device=device) * csum.gather(0, self.last))
            ind = torch.minimum(ind, self.last)  # the scan is only monotone up to rounding
            batch = self.storage.index_select(0, ind)

            self.encoder_optimizer.zero_grad(set_to_none=False)
            encoder_loss = self._encoder_loss(batch)
            encoder_loss.backward()
            self.encoder_optimizer.step()

            noise = torch.randn(args.batch_size, self.action_dim, device=device)
            self.critic_optimizer.zero_grad(set_to_none=False)
            p, o, q = (self._draw_wants(args.batch_size, now) for now in (0.5, 0.0, 0.0))
            critic_loss, td, qt_max, qt_min, q_mean, fixed_zs, became, gain = self._critic_loss(
                batch, noise, p, o, q, self.min_target, self.max_target
            )
            critic_loss.backward()
            self.critic_optimizer.step()

            with torch.no_grad():
                torch.maximum(self.running_max, qt_max, out=self.running_max)
                torch.minimum(self.running_min, qt_min, out=self.running_min)
                priority = td.max(1)[0].clamp(min=args.min_priority).pow(args.lap_alpha)
                self.priority[ind] = priority
                torch.maximum(self.max_priority, priority.max(), out=self.max_priority)
                self.metrics[0].copy_(encoder_loss.detach())
                self.metrics[1].copy_(critic_loss.detach())
                self.metrics[2].copy_(q_mean)
                self.metrics[7].copy_(became)
                self.metrics[8].copy_(gain)

            if update_actor:
                state = batch[:, : self.state_dim]
                eps = torch.randn(args.batch_size, self.action_dim, device=device)
                alpha = self.log_alpha.detach().exp() if args.sd_noise else None
                self.actor_optimizer.zero_grad(set_to_none=False)
                actor_loss, log_std = self._actor_loss(state, fixed_zs, p, eps, alpha)
                actor_loss.backward(inputs=list(self.actor.parameters()))
                self.actor_optimizer.step()
                with torch.no_grad():
                    self.metrics[3].copy_(actor_loss.detach())
                if args.sd_noise:
                    entropy = self._entropy(state, fixed_zs, p)
                    self.alpha_optimizer.zero_grad(set_to_none=False)
                    alpha_loss = -(self.log_alpha.exp() * (self.target_entropy - entropy)).mean()
                    alpha_loss.backward()
                    self.alpha_optimizer.step()
                    with torch.no_grad():
                        sigma = log_std.detach().exp()
                        self.metrics[4:7].copy_(torch.stack([sigma.mean(), sigma.min(), sigma.max()]))

        return step

    def hard_update(self):
        with torch.no_grad():
            for destination, source in self._hard_updates:
                torch._foreach_copy_(destination, source)
            self.max_priority.copy_(self.priority.max())
            self.max_target.copy_(self.running_max)
            self.min_target.copy_(self.running_min)

    def train(self):
        self.training_steps += 1
        self.graphs[int(self.training_steps % self.args.policy_freq == 0)].replay()
        if self.training_steps % self.args.target_update_rate == 0:
            self.hard_update()
        if self.training_steps % 500 == 0:
            values = dict(zip(self.metric_names, self.metrics.tolist()))
            for name in ("encoder_loss", "critic_loss", "q_values", "actor_loss", "pay_became", "pay_gain"):
                self.writer.add_scalar(f"losses/{name}", values[name], self.training_steps)
            self.writer.add_scalar("charts/max_target", self.max_target.item(), self.training_steps)
            self.writer.add_scalar("charts/min_target", self.min_target.item(), self.training_steps)
            if self.args.sd_noise and self.training_steps % 1000 == 0:
                for name in ("sigma_mean", "sigma_min", "sigma_max"):
                    self.writer.add_scalar(f"charts/{name}", values[name], self.training_steps)
                self.writer.add_scalar("losses/alpha", self.log_alpha.exp().item(), self.training_steps)

    # ---- acting -------------------------------------------------------------------------------
    def select_action(self, policy, state, want, rng):
        mu, log_std = policy(state[None], want[None])
        sigma = np.exp(log_std) if self.args.sd_noise else self.args.exploration_noise
        return np.clip(mu + sigma * rng.standard_normal(mu.shape, dtype=np.float32), -1, 1)[0]

    def train_burst(self, steps):
        for _ in range(steps):
            self.train()
        self.policy.refresh()


def make_sense(positions):
    """Raw observation(s) with the given coordinates replaced by their sines and cosines."""
    positions = np.asarray(positions)

    def sense(obs):
        angle = obs[..., positions]
        return np.concatenate([np.sin(angle), np.cos(angle), np.delete(obs, positions, -1)], -1).astype(np.float32)

    return sense


PITCH = 1  # for counting turns in the log only


_erf = np.vectorize(erf, otypes=[float])


class Memory:
    """Linear memory with doubt, one row per episode, for a readout that moves: after each row P += q I (v = 1).

    One copy per (prior size, q). Forecasts come from the copy whose past forecasts were likeliest; the level of doubt from its last 100 errors.
    """

    SIZES, MOVES, RECENT = 10.0 ** np.arange(-3, 5), np.concatenate([[0.0], 10.0 ** np.arange(-6, 2)]), 100

    def __init__(self, keys):
        size, q = (a.ravel() for a in np.meshgrid(self.SIZES, self.MOVES, indexing="ij"))
        self.size, self.q, self.eye = size, q, np.eye(keys)
        self.W, self.P = np.zeros((len(size), keys)), size[:, None, None] * self.eye
        self.loss, self.whitened, self.pick = np.zeros(len(size)), [], 0

    def write(self, key, pay):
        """Returns forecast, its spread, for the copy in use."""
        g = self.P @ key
        spread, forecast = 1 + g @ key, self.W @ key
        error, k = pay - forecast, self.pick
        level = np.mean(self.whitened[-self.RECENT :], 0) if self.whitened else np.zeros(len(self.size))
        told = forecast[k], np.sqrt(level[k] * spread[k])
        self.whitened.append(error**2 / spread)
        if len(self.whitened) > 2:
            self.loss += 0.5 * (error**2 / spread / level + np.log(level * spread))
        self.W = self.W + g * (error / spread)[:, None]
        self.P = self.P - g[:, :, None] * g[:, None] / spread[:, None, None] + self.q[:, None, None] * self.eye
        self.pick = int(self.loss.argmin())
        return told

    def read(self):
        """Readout and covariance of its error, in units of pay."""
        k = self.pick
        return self.W[k], self.P[k], np.mean(self.whitened[-self.RECENT :], 0)[k]


class Rule:
    """Live for the goal of largest index: the largest level m of sure pay per episode that some course of b more episodes for the goal, then the
    better of m and what the learner will have become, is worth giving up for the rest of the life.

    A goal is a unit vector u over (pay, sensors). S sums u u' over the episodes lived: n = u'Su episodes have gone into any goal u, and the learner has
    become z = sqrt(n) u of it. The memory's key is z, its outcome the pay of the episode above that of random acting.
    """

    def __init__(self, sensors, life, seed):
        self.dim, self.life, self.t = 1 + sensors, life, 0
        self.memory, self.S = Memory(self.dim), np.zeros((self.dim, self.dim))
        self.random, self.rng = [], np.random.default_rng(seed)
        self.goal, self.said = None, {}
        self.saved, self.again = None, False  # the best self so far, by the pay of its own episodes; whether it is being lived again

    def begin(self):
        """End of random acting: practice of no goal more than another."""
        self.t, self.S = len(self.random), np.eye(self.dim) * len(self.random) / self.dim
        self.floor = np.mean(self.random)
        for pay in self.random:
            self.memory.write(np.zeros(self.dim), pay - self.floor)
        return self.choose()

    def lived(self, pay):
        """An episode was lived for the goal and paid `pay`. Returns the record of the decision that led to it with its outcome, and whether the self
        that lived it is the best so far, to be saved."""
        self.t += 1
        if self.again:  # a saved self: weights and practice as they were
            z = self.saved["z"]
        else:
            self.S += np.outer(self.goal, self.goal)
            z = np.sqrt(self.goal @ self.S @ self.goal) * self.goal
        mean, spread = self.memory.write(z, pay - self.floor)
        better = False
        if self.again:
            self.saved["paid"].append(pay)
        elif self.saved is None or pay > np.mean(self.saved["paid"]):
            self.saved, better = dict(goal=self.goal, z=z, paid=[pay]), True
        return dict(self.said, t=self.t - 1, forecast=mean + self.floor, spread=spread, paid=pay), better

    def index(self, U):
        """(index, the b that gives it) for unit goals U."""
        left = max(self.life - self.t, 1)
        W, P, level = self.memory.read()
        n, slope, doubt = np.einsum("ij,jk,ik->i", U, self.S, U)[:, None], (U @ W)[:, None], np.einsum("ij,jk,ik->i", U, P, U)[:, None]
        b = np.unique(np.round(np.geomspace(1, left, 24)))
        steps = np.sqrt(n + np.arange(1, left + 1))
        while_ = slope * np.cumsum(steps, 1)[:, b.astype(int) - 1]  # pay of the practice itself
        rows = b * n + b * (b + 1) / 2  # evidence of b more rows with keys sqrt(n + i) u
        mean, sd = slope * np.sqrt(n + b), np.sqrt(level * (n + b) * doubt**2 * rows / (1 + rows * doubt)) + 1e-9
        low = np.minimum(while_ + (left - b) * mean, 0) / left - 1.0
        high = (np.abs(while_) + (left - b) * (np.abs(mean) + sd)) / b + 1.0
        for _ in range(40):
            m = (low + high) / 2
            a = (mean - m) / sd
            better = m + (mean - m) * 0.5 * (1 + _erf(a / 2**0.5)) + sd * np.exp(-0.5 * a**2) / (2 * np.pi) ** 0.5
            ok = while_ + (left - b) * better >= left * m
            low, high = np.where(ok, m, low), np.where(ok, high, m)
        k = low.argmax(1)
        return low[np.arange(len(U)), k], b[k]

    def choose(self):
        # Before any goal was lived all have the same index; then the first listed, pay itself, is as good as any.
        U = np.concatenate([np.eye(self.dim), -np.eye(self.dim)] + ([self.goal[None]] if self.goal is not None else []) + [self.rng.standard_normal((512, self.dim))])
        U /= np.linalg.norm(U, axis=1, keepdims=True)
        step, value, b = 0.5, *self.index(U)
        for _ in range(0 if np.ptp(value) < 1e-6 * (1 + abs(value[0])) else 24):  # random ascent on the sphere, looking closer and closer around the best
            order = np.argsort(-value, kind="stable")[:16]
            new = np.repeat(U[order], 7, 0) + step * self.rng.standard_normal((112, self.dim)) / np.sqrt(self.dim)
            new /= np.linalg.norm(new, axis=1, keepdims=True)
            v, c = self.index(new)
            U, value, b = np.concatenate([U[order], new]), np.concatenate([value[order], v]), np.concatenate([b[order], c])
            step *= 0.8
        k = 0 if np.ptp(value) < 1e-6 * (1 + abs(value[0])) else int(value.argmax())
        best = float(value[k]) + self.floor
        self.again = self.saved is not None and np.mean(self.saved["paid"]) > best
        if self.again:  # nothing that could still be built beats living the best self again
            self.goal, best, b[k] = np.array(self.saved["goal"]), float(np.mean(self.saved["paid"])), 0
        else:
            self.goal = U[k]
        self.said = dict(goal=self.goal.tolist(), index=best, b=int(b[k]), size=self.memory.size[self.memory.pick], q=self.memory.q[self.memory.pick])
        return self.goal


class Breaks:
    """Did the simulator break in the step just taken? Reads energies only; the simulation itself is untouched."""

    WARNINGS = [int(w) for w in (mujoco.mjtWarning.mjWARN_BADQPOS, mujoco.mjtWarning.mjWARN_BADQVEL, mujoco.mjtWarning.mjWARN_BADQACC)]

    def __init__(self, env):
        self.data = env.unwrapped.data
        self.model = copy.deepcopy(env.unwrapped.model)
        self.model.opt.enableflags |= mujoco.mjtEnableBit.mjENBL_ENERGY
        self.scratch = mujoco.MjData(self.model)  # energies of the present state; mj_step leaves those of the last substep's start
        self.gear = self.model.actuator_gear[:, 0].copy()
        self.joints = self.model.jnt_qposadr[self.model.actuator_trnid[:, 0]]

    def _read(self):
        self.scratch.qpos[:], self.scratch.qvel[:] = self.data.qpos, self.data.qvel
        mujoco.mj_forward(self.model, self.scratch)
        self.potential, self.kinetic = self.scratch.energy
        self.at = self.data.qpos[self.joints].copy()

    def reset(self):
        self._read()

    def step(self, ctrl):
        """Call after env.step(ctrl). True if the integrator made more energy than there was, or MuJoCo had to reset the body."""
        total, kinetic, at = self.potential + self.kinetic, self.kinetic, self.at
        self._read()
        work = self.gear * ctrl * (self.at - at)
        made = self.potential + self.kinetic - total - work.sum()
        warned = any(self.data.warning[w].number for w in self.WARNINGS)
        for w in self.WARNINGS:
            self.data.warning[w].number = 0
        return bool(warned or not made <= kinetic + np.abs(work).sum())


def evaluate(policy: HostPolicy, sense, eval_envs, breaks, wants, max_action):
    """One deterministic episode per (env, want), in lockstep. Returns real pay, net change of every coordinate, peak joint speed,
    and whether the simulator broke in the episode (which goes on regardless: this is the benchmark)."""
    raw = np.stack([env.reset()[0] for env in eval_envs])
    broke = np.zeros(len(eval_envs), dtype=bool)
    for watch in breaks[: len(eval_envs)]:
        watch.reset()
    start = raw.copy()
    returns, speed = np.zeros(len(eval_envs)), np.zeros(len(eval_envs))
    active = np.ones(len(eval_envs), dtype=bool)
    while active.any():
        actions, _ = policy(sense(raw), wants)
        for i in np.flatnonzero(active):
            raw[i], reward, terminated, truncated, _ = eval_envs[i].step(actions[i] * max_action)
            returns[i] += reward
            broke[i] |= breaks[i].step(actions[i] * max_action)
            speed[i] = max(speed[i], np.abs(eval_envs[i].unwrapped.data.qvel[3:]).max())
            active[i] = not (terminated or truncated)
    return returns, raw - start, speed, broke


def load_checkpoint_policy(saved):
    """For benchmarks/td7_selves/physics_check.py: raw obs -> action of the self stored in the checkpoint."""
    sense, want = make_sense(saved["positions"]), saved["want"][None]
    state_dim, action_dim = saved["fixed_encoder"]["zs1.weight"].shape[1], saved["actor"]["l3.weight"].shape[0]
    encoder, actor = Encoder(state_dim, action_dim), Actor(state_dim, action_dim, want.shape[1], state_dependent=True)
    encoder.load_state_dict(saved["fixed_encoder"])
    actor.load_state_dict(saved["actor"])
    policy = HostPolicy(encoder, actor)
    policy.refresh()
    return lambda obs: policy(sense(obs), np.repeat(want, len(obs), 0))[0]


if __name__ == "__main__":
    args = tyro.cli(Args)
    run_name = f"{args.env_id}__{args.exp_name}__{args.seed}__{int(time.time())}"
    writer = SummaryWriter(f"runs/{run_name}")
    writer.add_text(
        "hyperparameters",
        "|param|value|\n|-|-|\n%s" % ("\n".join([f"|{key}|{value}|" for key, value in vars(args).items()])),
    )

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    configure_runtime()
    assert torch.cuda.is_available(), "CUDA is required"
    device = torch.device("cuda")

    env = gym.make(args.env_id)
    env.action_space.seed(args.seed)
    coords = int(np.prod(env.observation_space.shape))
    # Observations are qpos[1:] then qvel, so the first nq - 1 coordinates are positions.
    positions = list(range(env.unwrapped.model.nq - 1))
    sense = make_sense(positions)
    pay_goal = np.eye(1 + coords, dtype=np.float32)[0]
    eval_envs = [gym.make(args.env_id) for _ in range(3 * args.eval_eps)]  # the pay self, the self lived now, the best self
    for i, eval_env in enumerate(eval_envs):
        eval_env.reset(seed=args.seed + 100 + i)
    total_pay = total_pay_steps = 0.0
    breaks, eval_breaks, lived_breaks = Breaks(env), [Breaks(eval_env) for eval_env in eval_envs], 0
    assert isinstance(env.action_space, gym.spaces.Box), "only continuous action space is supported"

    state_dim = coords + len(positions)
    action_dim = int(np.prod(env.action_space.shape))
    max_action = float(env.action_space.high[0])

    agent = TD7Agent(state_dim, action_dim, coords, env.spec.max_episode_steps, args, device, writer)
    timer = PhaseTimer()

    start_time = time.time()
    allow_train = False
    episode_steps = env.spec.max_episode_steps
    rule = Rule(coords, args.total_timesteps // episode_steps, args.seed)
    goal, policy, best_policy = pay_goal, agent.policy, agent.policy.frozen()
    raw, _ = env.reset(seed=args.seed)
    breaks.reset()
    obs = sense(raw)
    ep_return, ep_length = 0.0, 0
    start_raw, decisions = raw, open(f"runs/{run_name}/decisions.jsonl", "a")

    def save(path, want):
        states = {name: getattr(agent, name).state_dict() for name in ("actor", "encoder", "fixed_encoder", "critic")}
        torch.save({**states, "change_scale": agent.change_scale, "positions": positions, "want": np.asarray(want, dtype=np.float32)}, path)

    next_timing_log = 10000
    # total_timesteps + 1 so the final evaluation at exactly total_timesteps fires (as in the original)
    for global_step in range(args.total_timesteps + 1):
        if global_step % args.eval_freq == 0:
            n, best_goal = args.eval_eps, np.asarray(rule.saved["goal"] if rule.saved else pay_goal, dtype=np.float32)
            with timer.span("eval", use_cuda=False):
                for name, who, want, at in (("pay", agent.policy, pay_goal, 0), ("goal", policy, goal, n), ("best", best_policy, best_goal, 2 * n)):
                    pays, changes, _, broken = evaluate(who, sense, eval_envs[at : at + n], eval_breaks[at : at + n], np.repeat(want[None], n, 0), max_action)
                    writer.add_scalar("charts/episodic_return" if name == "pay" else f"selves/{name}_return", pays.mean(), global_step)
                    writer.add_scalar(f"selves/{name}_turns", changes[:, PITCH].mean() / (2 * np.pi), global_step)
                    writer.add_scalar(f"breaks/{name}_episodes", broken.sum(), global_step)
                    print(f"{'step=%d ' % global_step if name == 'pay' else ''}{name}={pays.mean():.0f} (turns {changes[:, PITCH].mean() / 6.283:.0f}, broke {broken.sum()})", end="\n" if name == "best" else " ", flush=True)
        if args.save_model and global_step and global_step % args.save_freq == 0:
            save(f"runs/{run_name}/step_{global_step}.cleanrl_model", goal)

        with timer.span("rollout", use_cuda=False):
            if allow_train:
                action = agent.select_action(policy, obs, goal, rng)
            else:
                action = env.action_space.sample() / max_action
        with timer.span("env", use_cuda=False):
            next_raw, reward, terminated, truncated, _ = env.step(action * max_action)
            broke = breaks.step(action * max_action)
        if broke:  # the life ends where the body last was: no pay, no change, nothing after
            agent.stage(obs, action, obs, 0.0, 0.0, 1.0)
            terminated, lived_breaks = True, lived_breaks + 1
        else:
            next_obs = sense(next_raw)
            # The original bootstraps at the timeout step even when the env truly terminated there.
            agent.stage(obs, action, next_obs, next_raw - raw, reward, float(terminated and not truncated))
            obs, raw = next_obs, next_raw
            ep_return += float(reward)
        ep_length += 1

        if terminated or truncated:
            if allow_train:
                record, better = rule.lived(ep_return)
                if better:  # these weights lived it; training goes on from here
                    best_policy = policy.frozen()
                    if args.save_model:
                        save(f"runs/{run_name}/best.cleanrl_model", goal)
                rule.t = (global_step + 1) // episode_steps  # a broken episode is shorter
                scale, change = agent.change_scale.cpu().numpy(), raw - start_raw
                record.update(step=global_step + 1, length=ep_length, broke=bool(broke), turns=float(change[PITCH] / (2 * np.pi)),
                              felt=np.round(np.concatenate([[ep_return], change * scale]) / ep_length, 5).tolist())
                decisions.write(json.dumps(record) + "\n")
                decisions.flush()
                for name in ("index", "b", "forecast", "spread", "paid", "q", "size", "turns"):
                    writer.add_scalar(f"rule/{name}", record[name], global_step)
                writer.add_scalar("rule/pay_part", record["goal"][0], global_step)
            else:
                rule.random.append(ep_return)
            total_pay, total_pay_steps = total_pay + ep_return * (not broke), total_pay_steps + ep_return
            writer.add_scalar("life/mixed_return", ep_return, global_step)
            writer.add_scalar("life/total_pay", total_pay, global_step)
            writer.add_scalar("life/total_pay_steps", total_pay_steps, global_step)
            writer.add_scalar("breaks/episode", float(broke), global_step)
            writer.add_scalar("breaks/lived_episodes", lived_breaks, global_step)
            writer.add_scalar("charts/episodic_length", ep_length, global_step)
            writer.add_scalar("charts/SPS", int(global_step / (time.time() - start_time)), global_step)
            with timer.span("update"):
                agent.flush()
                if allow_train and not rule.again:  # living a saved self builds nothing
                    agent.train_burst(args.updates_per_step * ep_length)
            if allow_train or global_step >= args.learning_starts:
                with timer.span("rule", use_cuda=False):
                    goal = (rule.choose() if allow_train else rule.begin()).astype(np.float32)
                agent.add_goal(goal, first=not allow_train)
                policy, allow_train = best_policy if rule.again else agent.policy, True
            if global_step >= next_timing_log:
                next_timing_log += 10000
                for name, stats in timer.summary().items():
                    writer.add_scalar(f"time/{name}_s", stats["total_s"], global_step)
                timer.reset()
            raw, _ = env.reset()
            breaks.reset()
            obs = sense(raw)
            start_raw = raw
            ep_return, ep_length = 0.0, 0

    if args.save_model:
        save(f"runs/{run_name}/{args.exp_name}.cleanrl_model", goal)
        torch.save(dict(rows=agent.storage[: agent.size].cpu(), goals=agent.goals[: int(agent.lived.item())].cpu()), f"runs/{run_name}/replay.pt")
    decisions.close()

    env.close()
    for eval_env in eval_envs:
        eval_env.close()
    writer.close()

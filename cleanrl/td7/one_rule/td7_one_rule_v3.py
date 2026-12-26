# TD7 ONE RULE v3: what each episode is lived for is decided by one rule on one belief, for the whole life. Networks and training: td7_practice_value_v11.
#
# Skills: pay, and the change of each sensor up or down, 35 in all. Every episode after random acting is practice of the skill of least price (largest index:
# the largest sure pay per episode worth giving up for a stretch of it that may stop on what it sees), as long as that beats the best saved state; else the
# best saved state is lived again (least_price.py, exact_price.py). The belief is an argument; it is told movement and pay of whole episodes, in the mean and
# spread of the 26 random ones, and nothing else. v11's shares, its rays in life and its reading of random acting for "free" sensors are gone.
#   Taken over from v11, not from the rule: what a practice trains on. Half of the wants in a batch are pay, a quarter the goal practised, a quarter between
#   the two; v11 spread the goals by its shares, here there is one goal, the present one. In an episode of the pay skill all wants are pay. A saved state
#   lived again trains nothing. Goals not practised get no training, and the belief doesn't know that they may fade.
#   Also by hand: 26 random episodes, two updates per step, all network settings, looks at doublings.
#   The burst that belongs to a practice comes before it is lived, on its goal: v11 trained after an episode. In all as many bursts as episodes lived.
#   A broken episode is told to the belief as unpractised pay; it counts 0 in life/total_pay, which is more, and a break must not look like a success.
#   What makes me drop it is fixed in benchmarks/one_rule/DESIGN.md. episodes.jsonl holds every episode, the random ones too, with all 17 net changes, so
#   that any belief can be replayed on this life; decisions.jsonl holds all 35 indices of every choice.
# life/total_pay counts a broken episode as 0; life/total_pay_steps leaves out only the broken steps. Both include the random phase.
import copy
import json
import math
import os
import random
import shutil
import time
from dataclasses import dataclass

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
from cleanrl.td7.one_rule.least_price import OneRule, load_belief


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
    total_timesteps: int = 1000000
    """total timesteps of the experiments; the rule counts the episodes left"""
    stop_at: int = 500000
    """end the run here; the rule still counts on total_timesteps"""
    belief: str = "benchmarks/practice_law/common_belief.py:CommonBelief"
    """file:class of the belief, called with (floor, spread, skills, seed)"""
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
    target_update_rate: int = 50
    """hard-update the target networks, with the encoder they read, every N training steps"""
    encoder_update_rate: int = 250
    """refresh the encoder the critic and the actor read every N training steps; a multiple of target_update_rate"""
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
    """save the networks with the pay self, and the best saved state, every N env steps"""
    sweep_freq: int = 100000
    """live one evaluation episode with every skill every N env steps; the rule isn't told"""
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

    def state_dicts(self, encoder, actor):
        """The weights held here as the state dicts of the two modules; what acting doesn't use is taken from the modules as they are."""
        out = {"fixed_encoder": encoder, "actor": actor}
        place = {id(p): (name, key) for name, module in out.items() for key, p in module.named_parameters()}
        out = {name: {key: v.detach().cpu().clone() for key, v in module.state_dict().items()} for name, module in out.items()}
        for group, view in zip(self._sources, self._views):
            rows = np.split(view.T, len(group))
            for p, w in zip(group, rows):
                name, key = place[id(p)]
                out[name][key] = torch.from_numpy(w.copy())
        return out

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
        assert args.encoder_update_rate % args.target_update_rate == 0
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
        # The goal practised now, as (pay, coordinates); pay alone in an episode of the pay skill.
        self.goal = torch.zeros(self.want_dim, **f32)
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

    def practise(self, want):
        self.goal.copy_(torch.from_numpy(want))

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

    def _draw_wants(self, n):
        """n unit vectors: half pay, a quarter the goal practised now, a quarter on the ray between them. All pay if the goal is pay."""
        u = torch.rand(2, n, device=self.device)
        angle = (u[0] < 0.5).float() * (2 * u[1]).clamp(max=1) * (math.pi / 2)
        want = angle.sin().unsqueeze(1) * self.goal
        # Exactly 0 pay on the bare goal; on the pay skill the two parts must not add up to more than 1.
        cos = torch.where(angle < math.pi / 2, angle.cos(), 0.0)
        want[:, 0] = torch.where(self.goal[0] > 0, 1.0, cos)
        return want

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
            stay, turn = judge(psi2[:n], p).mean(1), judge(psi2[n:], p).mean(1)
            become = (turn > stay) & args.become
            psi2 = torch.where(become[:, None, None], psi2[n:], psi2[:n])
            q_next = torch.stack([judge(psi2, p).mean(1), judge(psi2, q).mean(1)], 1).clamp(min_target, max_target)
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
            p, o, q = (self._draw_wants(args.batch_size) for _ in range(3))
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

    def hard_update(self, refresh_encoder):
        """Targets always move together with the encoder their weights were trained on; the last pair is that encoder's refresh."""
        with torch.no_grad():
            for destination, source in self._hard_updates if refresh_encoder else self._hard_updates[:-1]:
                torch._foreach_copy_(destination, source)
            self.max_priority.copy_(self.priority.max())
            self.max_target.copy_(self.running_max)
            self.min_target.copy_(self.running_min)

    def train(self):
        self.training_steps += 1
        self.graphs[int(self.training_steps % self.args.policy_freq == 0)].replay()
        if self.training_steps % self.args.target_update_rate == 0:
            self.hard_update(self.training_steps % self.args.encoder_update_rate == 0)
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
    wants_count = 2 * coords + 1
    eval_envs = [gym.make(args.env_id) for _ in range(max(3 * args.eval_eps, wants_count))]  # the pay self, the skill practised, the best saved state
    for i, eval_env in enumerate(eval_envs):
        eval_env.reset(seed=args.seed + 100 + i)
    total_pay = total_pay_steps = 0.0
    breaks, eval_breaks, lived_breaks = Breaks(env), [Breaks(eval_env) for eval_env in eval_envs], 0
    assert isinstance(env.action_space, gym.spaces.Box), "only continuous action space is supported"

    state_dim = coords + len(positions)
    action_dim = int(np.prod(env.action_space.shape))
    max_action = float(env.action_space.high[0])
    episode_steps = env.spec.max_episode_steps

    agent = TD7Agent(state_dim, action_dim, coords, episode_steps, args, device, writer)
    timer = PhaseTimer()

    # The belief as it is now goes with the run: its folder may change.
    make_belief, belief_dir = load_belief(args.belief), os.path.dirname(args.belief.split(":")[0])
    for folder in (belief_dir, os.path.dirname(os.path.abspath(__file__))):
        shutil.copytree(folder, f"runs/{run_name}/code/{os.path.basename(folder)}", ignore=lambda _, files: [f for f in files if not f.endswith(".py")])

    start_time = time.time()
    one = OneRule(make_belief, coords, args.total_timesteps, episode_steps, args.seed, f"runs/{run_name}")
    wants, pay_want = one.wants, one.wants[one.PAY]
    allow_train, policy, kept = False, agent.policy, []  # one frozen policy per saved state of the rule
    raw, _ = env.reset(seed=args.seed)
    breaks.reset()
    obs = sense(raw)
    start_raw, ep_return, ep_length = raw, 0.0, 0

    def save(path, want, policy=None):
        """The networks as they are; or, for a saved state, only the weights that act."""
        if policy is None:
            states = {name: getattr(agent, name).state_dict() for name in ("actor", "encoder", "fixed_encoder", "critic")}
        else:
            states = policy.state_dicts(agent.fixed_encoder, agent.actor)
        torch.save({**states, "change_scale": agent.change_scale, "positions": positions, "want": want}, path)

    next_timing_log = 10000
    # + 1 so the final evaluation at exactly the last step fires (as in the original)
    for global_step in range(min(args.stop_at, args.total_timesteps) + 1):
        if global_step % args.eval_freq == 0:
            n, best = args.eval_eps, one.best()
            who = [("pay", agent.policy, pay_want), ("skill", policy, one.want)] + ([("best", kept[best[0]], best[1])] if best else [])
            line = f"global_step={global_step}"
            with timer.span("eval", use_cuda=False):
                for i, (name, self_, self_want) in enumerate(who):
                    at = slice(i * n, (i + 1) * n)
                    pays, changes, _, broken = evaluate(self_, sense, eval_envs[at], eval_breaks[at], np.repeat(self_want[None], n, 0), max_action)
                    writer.add_scalar("charts/episodic_return" if name == "pay" else f"selves/{name}_return", pays.mean(), global_step)
                    writer.add_scalar(f"selves/{name}_turns", changes[:, PITCH].mean() / (2 * np.pi), global_step)
                    writer.add_scalar("breaks/eval_episodes" if name == "pay" else f"breaks/{name}_episodes", broken.sum(), global_step)
                    line += f", {name}{'_self' if name == 'pay' else ''}={pays.mean():.1f} broke={broken.sum()}/{n}"
            print(f"{line}, practising {one.names[one.skill] if allow_train else None}, lived breaks={lived_breaks}", flush=True)
        if global_step and global_step % args.sweep_freq == 0:
            with timer.span("eval", use_cuda=False):
                pays, changes, speeds, broken = evaluate(agent.policy, sense, eval_envs[: len(wants)], eval_breaks, wants, max_action)
            with open(f"runs/{run_name}/selves.jsonl", "a") as f:
                f.write(json.dumps({"step": global_step, "names": one.names, "pay": pays.round(1).tolist(), "change": changes.round(3).tolist(),
                                    "joint_speed": speeds.round(1).tolist(), "broke": broken.tolist(), "practice": one.practice.tolist()}) + "\n")
        if args.save_model and global_step and global_step % args.save_freq == 0:
            save(f"runs/{run_name}/pay_{global_step}.cleanrl_model", pay_want)
            if one.best():
                state, want = one.best()
                save(f"runs/{run_name}/best_{global_step}.cleanrl_model", want, kept[state])

        with timer.span("rollout", use_cuda=False):
            if allow_train:
                action = agent.select_action(policy, obs, one.want, rng)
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
            if one.ended(global_step + 1, ep_length, ep_return, raw - start_raw, broke):
                kept.append(policy.frozen())  # these weights lived it; training goes on from here
            counted = ep_return * (not broke)
            total_pay, total_pay_steps = total_pay + counted, total_pay_steps + ep_return
            writer.add_scalar("life/mixed_return", ep_return, global_step)
            writer.add_scalar("life/total_pay", total_pay, global_step)
            writer.add_scalar("life/total_pay_steps", total_pay_steps, global_step)
            writer.add_scalar("breaks/episode", float(broke), global_step)
            writer.add_scalar("breaks/lived_episodes", lived_breaks, global_step)
            writer.add_scalar("charts/episodic_length", ep_length, global_step)
            writer.add_scalar("charts/SPS", int(global_step / (time.time() - start_time)), global_step)
            with timer.span("update"):
                agent.flush()
            allow_train = global_step >= args.learning_starts
            if allow_train:
                for name, x in one.choose(global_step + 1).items():
                    writer.add_scalar(f"rule/{name}", float(x), global_step)
                policy = agent.policy if one.again is None else kept[one.again]
                # What belongs to a practice is learnt before it is lived. Living a saved state builds nothing.
                if one.again is None and global_step + 1 < args.stop_at:
                    agent.practise(one.want)
                    with timer.span("update"):
                        agent.train_burst(args.updates_per_step * ep_length)
            if global_step >= next_timing_log:
                next_timing_log += 10000
                for name, stats in timer.summary().items():
                    writer.add_scalar(f"time/{name}_s", stats["total_s"], global_step)
                timer.reset()
            raw, _ = env.reset()
            breaks.reset()
            obs = sense(raw)
            start_raw, ep_return, ep_length = raw, 0.0, 0

    if args.save_model:
        save(f"runs/{run_name}/{args.exp_name}.cleanrl_model", pay_want)
    one.close()

    env.close()
    for eval_env in eval_envs:
        eval_env.close()
    writer.close()

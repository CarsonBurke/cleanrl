# TD7 INFOGAIN v4: the proved rule with features that really are known. v3 with another belief.
#
# v1-v3 took phi from the encoder's last hidden layer. That layer is itself learned from the gait, so a linear readout of it believes it can
# predict everything: after 100k steps, rolling or 20 m/s, never lived, carried only 2-4x the leverage of the gait, about 5 reward
# per step. An offline study (life-like data from the control's policies, 95k steps) compared beliefs by their one-step error on the next policy's data:
#   encoder's last layer 0.127; 2048 random Fourier features of standardized (s, a) 0.049.
# and by leverage of unlived motion over the gait: rolling 1.7-2.8x against 5-33x, 20 m/s 3.4x against 17x.
#
#   phi   sin and cos of 1024 fixed random projections of (s, a), standardized with the life's own mean and spread: a Gaussian
#         process on the body's one-step dynamics, kernel width 2 sqrt(inputs) standard deviations. Never drifts with a network, and is bounded.
#   P     A = ridge I + sum phi phi' over the life, in double precision (single precision errors exceed the ridge). Each episode is
#         written exactly. When the life has grown by a quarter, inputs are re-standardized and A is recomputed from all of it.
#   ridge v / p, chosen then by the error on the last 5 episodes of a fit without them (so v and p are never set by hand).
#   lam   as v1: budget / (d log(1 + N snr / d)), snr = 1 / ridge because |phi| = 1. About 60 reward per nat.
# Value, discount, in-box actions and encoding: v1 and v3.
#
# Criteria, written before launch: v1's (pass: evaluation at 1M >= control + 1000 or lived reward above the control's; strong pass:
# above 18.5k and physical; fail: lived reward < 90% or evaluation at 500k < 80% of the control's). Mechanism: lived max leverage and nats well
# above the control's features-for-features; motion unlike the gait (turns, inversion, speed) shows up in life.jsonl before 300k.
import json
import math
import os
import random
import time
from collections import deque
from dataclasses import dataclass

import gymnasium as gym
import mujoco
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import tyro
from torch.utils.tensorboard import SummaryWriter

from cleanrl.shared.graph_step import ReplayWindow, capture_steps
from cleanrl.shared.runtime import configure_runtime
from cleanrl.shared.timing import PhaseTimer


@dataclass
class Args:
    exp_name: str = os.path.basename(__file__)[: -len(".py")]
    """the name of this experiment"""
    seed: int = 1
    """seed of the experiment"""
    save_model: bool = True
    """save the policy every `save_freq` steps and at the end into the `runs/{run_name}` folder"""
    save_freq: int = 100000
    """env steps between saved policies"""
    compile: bool = True
    """compile the losses with Inductor before capturing the train-step graphs"""

    # Algorithm specific arguments
    env_id: str = "HalfCheetah-v4"
    """the id of the environment"""
    total_timesteps: int = 1000000
    """total timesteps of the experiments"""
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
    """the discount factor gamma, of pay and of information"""
    target_update_rate: int = 250
    """hard-update the target networks and fixed encoders every N training steps"""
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
    explore: bool = True
    """the actor ascends pay + information; False is the control (information is only logged)"""
    info_budget: float = 1.47e6
    """reward the life may spend on information: a tenth of what td7_selves_v1_control earned in 1M steps"""
    belief_features: int = 2048
    """random Fourier features of the belief about the one-step dynamics"""
    belief_width: float = 2.0
    """kernel width, in units of sqrt(number of inputs) standard deviations"""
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
SCAN_ROWS = 16384  # replay rows featurized at once when the belief is rebuilt
HELD_OUT = 5  # episodes the ridge is judged on
RIDGES = [10.0**-k for k in (1, 1.5, 2, 2.5, 3, 3.5, 4)]


def avg_l1_norm(x, eps=1e-8):
    return x / x.abs().mean(-1, keepdim=True).clamp(min=eps)


def lap_huber(td_loss, min_priority=1.0):
    return torch.where(td_loss < min_priority, 0.5 * td_loss.pow(2), min_priority * td_loss).sum(1).mean()


class Actor(nn.Module):
    def __init__(self, state_dim, action_dim, zs_dim=256, hdim=256, state_dependent=False):
        super().__init__()
        self.state_dependent = state_dependent
        self.l0 = nn.Linear(state_dim, hdim)
        self.l1 = nn.Linear(zs_dim + hdim, hdim)
        self.l2 = nn.Linear(hdim, hdim)
        self.l3 = nn.Linear(hdim, action_dim)
        if state_dependent:
            self.l3_logstd = nn.Linear(hdim, action_dim)

    def forward(self, state, zs):
        a = avg_l1_norm(self.l0(state))
        a = torch.cat([a, zs], 1)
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


class Critics(nn.Module):
    """TD7's two pay critics and two information critics, fused; no weights are shared. Returns (batch, 4): pay, pay, info, info."""

    def __init__(self, state_dim, action_dim, zs_dim=256, hdim=256):
        super().__init__()
        self.hdim = hdim
        self.q0 = nn.Linear(state_dim + action_dim, 4 * hdim)  # the four first layers side by side
        self.q1 = EnsembleLinear(4, 2 * zs_dim + hdim, hdim)
        self.q2 = EnsembleLinear(4, hdim, hdim)
        self.q3 = EnsembleLinear(4, hdim, 1)

    def forward(self, state, action, zsa, zs):
        batch = state.shape[0]
        h = avg_l1_norm(self.q0(torch.cat([state, action], 1)).view(batch, 4, self.hdim)).transpose(0, 1)
        embeddings = torch.cat([zsa, zs], 1).expand(4, batch, -1)
        h = F.elu(self.q1(torch.cat([h, embeddings], 2)))
        h = F.elu(self.q2(h))
        return self.q3(h).squeeze(-1).transpose(0, 1)


class Belief:
    """Bayesian linear regression of the standardized one-step change of the state on fixed random features of (s, a).

    A = ridge I + sum phi phi' over the life, so phi' P phi / v = phi' A^-1 phi. ``white`` is the inverse Cholesky factor of A: the
    leverage is the squared length of white @ phi, accurate in single precision. Tensors read by the graphs are written in place.
    """

    def __init__(self, state_dim, action_dim, args: Args, device):
        self.args, self.state_dim, self.inputs = args, state_dim, state_dim + action_dim
        d = self.dim = args.belief_features
        f32, f64 = dict(device=device), dict(device=device, dtype=torch.float64)
        self.freq = torch.randn(self.inputs, d // 2, **f32) / (args.belief_width * self.inputs**0.5)
        self.mean, self.inv_scale = torch.zeros(self.inputs, **f32), torch.ones(self.inputs, **f32)
        self.out_mean, self.out_inv_scale = torch.zeros(state_dim, **f32), torch.ones(state_dim, **f32)
        self.gram, self.cross = torch.zeros(d, d, **f64), torch.zeros(d, state_dim, **f64)
        self.coef = torch.zeros(d, state_dim, **f32)
        self.eye = torch.eye(d, **f64)
        self.white = torch.zeros(d, d, **f32)
        self.price = torch.zeros((), **f32)  # reward per nat
        self.ridge = RIDGES[0]
        self.written = 0  # rows the current standardization was made from

    def phi(self, x):
        angle = ((x - self.mean) * self.inv_scale) @ self.freq
        return torch.cat([angle.sin(), angle.cos()], 1) * (2 / self.dim) ** 0.5

    def _pair(self, rows):
        n, s = self.inputs, self.state_dim
        change = (rows[:, n : n + s] - rows[:, :s] - self.out_mean) * self.out_inv_scale
        return self.phi(rows[:, :n]), change

    def _add(self, rows):
        for chunk in rows.split(SCAN_ROWS):
            phi, change = (t.double() for t in self._pair(chunk))
            self.gram.addmm_(phi.T, phi)
            self.cross.addmm_(phi.T, change)

    def _factor(self):
        chol = torch.linalg.cholesky_ex(self.gram + self.ridge * self.eye)[0]
        self.white.copy_(torch.linalg.solve_triangular(chol, self.eye, upper=False))
        self.coef.copy_(torch.cholesky_solve(self.cross, chol))
        self.room = 2 * chol.diagonal().log().sum() - self.dim * math.log(self.ridge)  # nats bought so far
        self.bound = self.dim * math.log1p(self.args.total_timesteps / self.ridge / self.dim)
        self.price.fill_(self.args.info_budget / self.bound)

    def rebuild(self, rows, recent):
        """``rows``: the whole life, of which ``recent`` are the last HELD_OUT episodes."""
        n, s = self.inputs, self.state_dim
        std, mean = torch.std_mean(rows[:, :n], 0)
        self.mean.copy_(mean), self.inv_scale.copy_(1 / std.clamp(min=1e-6))
        std, mean = torch.std_mean(rows[:, n : n + s] - rows[:, :s], 0)
        self.out_mean.copy_(mean), self.out_inv_scale.copy_(1 / std.clamp(min=1e-6))
        self.gram.zero_(), self.cross.zero_()
        self._add(rows)
        phi, change = (t.double() for t in self._pair(recent))
        gram, cross = self.gram - phi.T @ phi, self.cross - phi.T @ change
        errors = []
        for ridge in RIDGES:
            coef = torch.cholesky_solve(cross, torch.linalg.cholesky_ex(gram + ridge * self.eye)[0])
            errors.append((phi @ coef - change).square().mean())
        errors = torch.stack(errors).nan_to_num(nan=float("inf")).tolist()
        self.ridge = RIDGES[int(np.argmin(errors))]
        self.written = len(rows)
        self._factor()

    def write(self, rows):
        self._add(rows)
        self._factor()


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

    def __call__(self, state):
        (w1, b1, w2, b2, w3, b3, w0, b0, wl1, bl1, wl2, bl2, wh, bh) = self._views
        zs = state @ w1 + b1
        zs = np.where(zs > 0, zs, np.expm1(np.minimum(zs, 0)))
        zs = zs @ w2 + b2
        zs = np.where(zs > 0, zs, np.expm1(np.minimum(zs, 0)))
        zs = zs @ w3 + b3
        zs /= np.maximum(np.abs(zs).mean(-1, keepdims=True), 1e-8)
        a = state @ w0 + b0
        a /= np.maximum(np.abs(a).mean(-1, keepdims=True), 1e-8)
        a = np.maximum(np.concatenate([a, zs], 1) @ wl1 + bl1, 0)
        a = np.maximum(a @ wl2 + bl2, 0)
        out = a @ wh + bh
        mu = np.tanh(out[:, : self.action_dim])
        if not self.state_dependent:
            return mu, None
        log_std = LOG_STD_MIN + 0.5 * (LOG_STD_MAX - LOG_STD_MIN) * (np.tanh(out[:, self.action_dim :]) + 1)
        return mu, log_std


class TD7Agent:
    def __init__(self, state_dim, action_dim, max_episode_steps, args: Args, device, writer: SummaryWriter):
        self.args = args
        self.device = device
        self.writer = writer
        self.state_dim, self.action_dim = state_dim, action_dim
        adam = dict(fused=True)
        dims = (state_dim, action_dim, args.zs_dim, args.hidden_dim)

        self.actor, self.actor_target = (Actor(*dims, state_dependent=True).to(device) for _ in range(2))
        self.critic, self.critic_target = (Critics(*dims).to(device) for _ in range(2))
        self.encoder, self.fixed_encoder, self.fixed_encoder_target = (Encoder(*dims).to(device) for _ in range(3))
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
        self.target_entropy = action_dim * float(np.log(args.target_sigma))
        self.log_alpha = torch.zeros((), device=device, requires_grad=True)
        self.alpha_optimizer = torch.optim.Adam([self.log_alpha], lr=args.alpha_lr, **adam)

        # Replay storage: rows are [state | action | next_state | reward | not_done].
        self.row_dim = 2 * state_dim + action_dim + 2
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
        self.start_state = torch.zeros(1, state_dim, device=device)  # where the latest episode began

        f32 = dict(device=device, dtype=torch.float32)
        self.max_priority = torch.ones((), **f32)
        self.running_max = torch.full((), -1e8, **f32)
        self.running_min = torch.full((), 1e8, **f32)
        self.max_target = torch.zeros((), **f32)
        self.min_target = torch.zeros((), **f32)
        # Information values shrink as the life goes on, so their cap follows the last window of updates, not the whole past.
        self.running_info = torch.zeros((), **f32)
        self.max_info = torch.zeros((), **f32)
        self.metric_names = ["encoder_loss", "critic_loss", "q_values", "actor_loss", "sigma_mean", "sigma_min", "sigma_max",
                             "info_values", "info_bonus", "info_critic_loss"]
        self.metrics = torch.zeros(len(self.metric_names), **f32)
        self.belief = Belief(state_dim, action_dim, args, device)
        self.recent = deque(maxlen=HELD_OUT)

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
            optimizers=[self.encoder_optimizer, self.critic_optimizer, self.actor_optimizer, self.alpha_optimizer],
            state_tensors=[self.priority, self.max_priority, self.running_max, self.running_min, self.running_info, self.metrics],
        )
        self.window = ReplayWindow()

        self.policy = HostPolicy(self.fixed_encoder, self.actor)
        self.policy.refresh()
        self.training_steps = 0

    # ---- replay -------------------------------------------------------------------------------
    def stage(self, state, action, next_state, reward, done):
        row = self.staging_np[self.staged]
        s, a = self.state_dim, self.action_dim
        row[:s] = state
        row[s : s + a] = action
        row[s + a : 2 * s + a] = next_state
        row[-2] = reward
        row[-1] = 1.0 - done
        self.staged += 1

    def flush(self):
        """Upload the staged episode; new rows get the current max priority, as in LAP's add()."""
        n = self.staged
        index = (self.ptr + torch.arange(n, device=self.device)) % self.args.buffer_size
        rows = self.staging[:n].to(self.device)
        self.storage.index_copy_(0, index, rows)
        self.priority.index_put_((index,), self.max_priority.expand(n))
        self.start_state.copy_(rows[:1, : self.state_dim])
        self.ptr = (self.ptr + n) % self.args.buffer_size
        self.size = min(self.size + n, self.args.buffer_size)
        self.last.fill_(self.size - 1)
        self.staged = 0
        return rows

    # ---- information --------------------------------------------------------------------------
    @torch.no_grad()
    def live(self, rows):
        """Write one new episode into the belief; report what it taught and how good the foresight was on it."""
        belief = self.belief
        self.recent.append(rows)
        if self.training_steps == 0:
            return None
        state, action, next_state, reward, _ = self._split(rows)
        zs = self.fixed_encoder.zs(state)
        zsa = self.fixed_encoder.zsa(zs, action)
        phi, change = belief._pair(rows)
        miss = (phi @ belief.coef - change).square().mean(1)
        z = phi @ belief.white.T
        leverage = z.square().sum(1)
        claimed = torch.log1p(leverage).sum()
        n = len(rows)
        nats = torch.linalg.slogdet(torch.eye(n, device=self.device, dtype=torch.float64) + (z @ z.T).double())[1]  # sum of exact rank-one writes
        price = belief.price.clone()

        # The lived future of every step: discounted pay, features, and three ways to add up what is unknown about it.
        t = torch.arange(n, device=self.device)
        ahead = (t[None] - t[:, None]).float()
        discount = torch.where(ahead >= 0, self.args.gamma ** ahead.clamp(min=0), 0.0)
        judged = slice(0, max(n // 2, 1))  # later steps have a cut-off future
        returns = (discount @ reward).squeeze(1)[judged]
        q = self.critic(state, action, zsa, zs)
        pay_q, info_q = q[:, :2].mean(1), q[:, 2:].mean(1)
        surprise = (reward[:-1, 0] + self.args.gamma * pay_q[1:] - pay_q[:-1]).square().mean().sqrt()
        error = pay_q[judged] - returns
        shared = (discount @ z).square().sum(1).sqrt()[judged]  # sd of the return when the errors share their weights
        steps = (discount @ leverage.sqrt())[judged]  # per-step sds added up
        apart = (discount.square() @ leverage).sqrt()[judged]  # per-step errors taken as independent
        rank = torch.corrcoef(torch.stack([error.abs().argsort().argsort(), shared.argsort().argsort(), leverage[judged].argsort().argsort()]).float())
        rank_model = torch.corrcoef(torch.stack([miss.argsort().argsort(), leverage.argsort().argsort()]).float())[0, 1]
        out = torch.stack([v.double() for v in (
            nats, claimed, claimed * price / n, price, leverage.max(), surprise, error.mean(), error.square().mean().sqrt(),
            shared.mean(), steps.mean(), apart.mean(), rank[0, 1], rank[0, 2], info_q[judged].mean(),
            (discount @ torch.log1p(leverage))[judged].mean() * price, miss.mean(), rank_model)])
        # Which observed coordinates the information sits in: information-weighted mean and correlation with each of them.
        weight = torch.log1p(leverage)
        centre = (state * weight[:, None]).sum(0) / weight.sum()
        w, s = weight - weight.mean(), state - state.mean(0)
        corr = (w[:, None] * s).mean(0) / (w.std() * s.std(0)).clamp(min=1e-8)
        if self.size >= 1.25 * belief.written:
            belief.rebuild(self.storage[: self.size], torch.cat(list(self.recent)))
        else:
            belief.write(rows)
        host = torch.cat([out.float(), state.mean(0), state.std(0), centre, corr]).tolist()
        names = ("nats", "claimed", "bonus_per_step", "price", "max_leverage", "td_surprise", "q_error_mean", "q_error_rms",
                 "sd_shared", "sd_steps", "sd_apart", "rank_error_shared", "rank_error_leverage", "info_value", "info_lived", "model_error", "rank_model_leverage")
        k, d = len(names), self.state_dim
        report = dict(zip(names, host[:k]))
        detail = dict(mean=host[k : k + d], std=host[k + d : k + 2 * d], info_mean=host[k + 2 * d : k + 3 * d], info_corr=host[k + 3 * d :])
        return report, detail

    # ---- losses -------------------------------------------------------------------------------
    def _split(self, batch):
        s, a = self.state_dim, self.action_dim
        return batch[:, :s], batch[:, s : s + a], batch[:, s + a : 2 * s + a], batch[:, -2:-1], batch[:, -1:]

    def _encoder_loss_fn(self, batch):
        state, action, next_state, _, _ = self._split(batch)
        with torch.no_grad():
            next_zs = self.encoder.zs(next_state)
        pred_zs = self.encoder.zsa(self.encoder.zs(state), action)
        return F.mse_loss(pred_zs, next_zs)

    def _critic_loss_fn(self, batch, noise, min_target, max_target, max_info):
        state, action, next_state, reward, not_done = self._split(batch)
        args = self.args
        with torch.no_grad():
            # The life goes on from a start state after a true termination. Pay masks it out, information does not.
            next_state = torch.where(not_done > 0, next_state, self.start_state)
            fixed_target_zs = self.fixed_encoder_target.zs(next_state)
            noise = (noise * args.target_policy_noise).clamp(-args.noise_clip, args.noise_clip)
            next_mu, _ = self.actor_target(next_state, fixed_target_zs)
            next_action = (next_mu + noise).clamp(-1, 1)
            fixed_target_zsa = self.fixed_encoder_target.zsa(fixed_target_zs, next_action)
            q_next = self.critic_target(next_state, next_action, fixed_target_zsa, fixed_target_zs)
            pay_next = q_next[:, :2].min(1, keepdim=True)[0].clamp(min_target, max_target)
            info_next = q_next[:, 2:].min(1, keepdim=True)[0].clamp(min=0).minimum(max_info)
            fixed_zs = self.fixed_encoder.zs(state)
            fixed_zsa = self.fixed_encoder.zsa(fixed_zs, action)
            leverage = (self.belief.phi(batch[:, : self.belief.inputs]) @ self.belief.white.T).square().sum(1, keepdim=True)
            bonus = self.belief.price * torch.log1p(leverage)  # what living this step again would teach now, in reward
            pay_target = reward + not_done * args.gamma * pay_next
            info_target = bonus + args.gamma * info_next
        q = self.critic(state, action, fixed_zsa, fixed_zs)
        td_pay, td_info = (q[:, :2] - pay_target).abs(), (q[:, 2:] - info_target).abs()
        pay_loss, info_loss = lap_huber(td_pay, args.min_priority), lap_huber(td_info, args.min_priority)
        td = torch.cat([td_pay, td_info], 1) if args.explore else td_pay
        stats = torch.stack([pay_loss.detach(), q[:, :2].detach().mean(), q[:, 2:].detach().mean(), bonus.mean(), info_loss.detach()])
        return pay_loss + info_loss, td.detach(), pay_target.max(), pay_target.min(), info_target.max(), fixed_zs, stats

    def _actor_loss_fn(self, state, fixed_zs, eps, alpha):
        mu, log_std = self.actor(state, fixed_zs)
        # Reparameterized a = mu + sigma*eps (grad to mean and log_std head), unclamped as in the base.
        action = mu + log_std.exp() * eps
        value = self.critic(state, action, self.fixed_encoder.zsa(fixed_zs, action), fixed_zs)[:, :2].mean()  # TD7 averages both critics
        if self.args.explore:
            lived = action.clamp(-1, 1)
            value = value + self.critic(state, lived, self.fixed_encoder.zsa(fixed_zs, lived), fixed_zs)[:, 2:].mean()
        return -value - alpha * log_std.sum(-1).mean(), log_std

    def _entropy_fn(self, state, fixed_zs):
        with torch.no_grad():
            return self.actor(state, fixed_zs)[1].sum(-1)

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
            critic_loss, td, qt_max, qt_min, it_max, fixed_zs, stats = self._critic_loss(
                batch, noise, self.min_target, self.max_target, self.max_info
            )
            critic_loss.backward()
            self.critic_optimizer.step()

            with torch.no_grad():
                torch.maximum(self.running_max, qt_max, out=self.running_max)
                torch.minimum(self.running_min, qt_min, out=self.running_min)
                torch.maximum(self.running_info, it_max, out=self.running_info)
                priority = td.max(1)[0].clamp(min=args.min_priority).pow(args.lap_alpha)
                self.priority[ind] = priority
                torch.maximum(self.max_priority, priority.max(), out=self.max_priority)
                self.metrics[0].copy_(encoder_loss.detach())
                self.metrics[1:3].copy_(stats[:2])
                self.metrics[7:10].copy_(stats[2:])

            if update_actor:
                state = batch[:, : self.state_dim]
                eps = torch.randn(args.batch_size, self.action_dim, device=device)
                self.actor_optimizer.zero_grad(set_to_none=False)
                actor_loss, log_std = self._actor_loss(state, fixed_zs, eps, self.log_alpha.detach().exp())
                actor_loss.backward(inputs=list(self.actor.parameters()))
                self.actor_optimizer.step()
                entropy = self._entropy(state, fixed_zs)
                self.alpha_optimizer.zero_grad(set_to_none=False)
                alpha_loss = -(self.log_alpha.exp() * (self.target_entropy - entropy)).mean()
                alpha_loss.backward()
                self.alpha_optimizer.step()
                with torch.no_grad():
                    sigma = log_std.detach().exp()
                    self.metrics[3].copy_(actor_loss.detach())
                    self.metrics[4:7].copy_(torch.stack([sigma.mean(), sigma.min(), sigma.max()]))

        return step

    def hard_update(self):
        with torch.no_grad():
            for destination, source in self._hard_updates:
                torch._foreach_copy_(destination, source)
            self.max_priority.copy_(self.priority.max())
            self.max_target.copy_(self.running_max)
            self.min_target.copy_(self.running_min)
            self.max_info.copy_(self.running_info)
            self.running_info.zero_()

    def gradient_shares(self):
        """How much of the actor's gradient comes from information, on uniformly drawn states."""
        state = self.storage[torch.randint(self.size, (1024,), device=self.device), : self.state_dim]
        zs = self.fixed_encoder.zs(state)
        mu, log_std = self.actor(state, zs)
        action = mu + log_std.exp() * torch.randn_like(mu)
        lived = action.clamp(-1, 1)
        inputs = [action, *self.actor.parameters()]
        pay = torch.autograd.grad(self.critic(state, action, self.fixed_encoder.zsa(zs, action), zs)[:, :2].mean(), inputs, retain_graph=True)
        info = torch.autograd.grad(self.critic(state, lived, self.fixed_encoder.zsa(zs, lived), zs)[:, 2:].mean(), inputs)
        size = [torch.cat([g.flatten() for g in grads[1:]]) for grads in (pay, info)]
        act = [grads[0].norm(dim=1).mean() for grads in (pay, info)]
        return torch.stack([size[1].norm() / (size[0].norm() + size[1].norm()), F.cosine_similarity(*size, dim=0),
                            act[1] / (act[0] + act[1])])

    def train_burst(self, steps):
        for _ in range(steps):
            self.training_steps += 1
            self.window.replay(self.graphs[int(self.training_steps % self.args.policy_freq == 0)])
            if self.training_steps % self.args.target_update_rate == 0:
                self.hard_update()
        self.policy.refresh()

    def log(self, step):
        values = dict(zip(self.metric_names, self.metrics.tolist()))
        for name in ("encoder_loss", "critic_loss", "q_values", "actor_loss", "info_critic_loss"):
            self.writer.add_scalar(f"losses/{name}", values[name], step)
        for name in ("sigma_mean", "sigma_min", "sigma_max"):
            self.writer.add_scalar(f"charts/{name}", values[name], step)
        belief = self.belief
        scalars = torch.stack([x.double() for x in (*self.gradient_shares(), self.max_target, self.min_target, self.max_info,
                                                    self.log_alpha.detach().exp(), belief.room)]).tolist()
        names = ("info/actor_grad_share", "info/actor_grad_cosine", "info/action_grad_share", "charts/max_target", "charts/min_target",
                 "info/max_target", "losses/alpha", "info/room_used")
        for name, value in zip(names, scalars):
            self.writer.add_scalar(name, value, step)
        self.writer.add_scalar("info/room_bound", belief.bound, step)
        self.writer.add_scalar("info/snr", 1 / belief.ridge, step)
        self.writer.add_scalar("info/replay_value", values["info_values"], step)
        self.writer.add_scalar("info/replay_bonus", values["info_bonus"], step)

    def select_action(self, state, rng):
        mu, log_std = self.policy(state[None])
        return np.clip(mu + np.exp(log_std) * rng.standard_normal(mu.shape, dtype=np.float32), -1, 1)[0]


# ---- observation --------------------------------------------------------------------------------
def circle_coordinates(model):
    """Observation entries (qpos[1:] + qvel) that are angles of joints without limits."""
    free = (model.jnt_type == mujoco.mjtJoint.mjJNT_HINGE) & (model.jnt_limited == 0)
    return model.jnt_qposadr[free] - 1


def sense(obs, circle):
    angle = obs[..., circle]
    return np.concatenate([np.delete(obs, circle, -1), np.sin(angle), np.cos(angle)], -1).astype(np.float32)


def load_checkpoint_policy(saved):
    """Raw observations -> deterministic actions of a saved policy (for benchmarks/td7_selves/physics_check.py)."""
    k, a = saved["fixed_encoder"]["zs1.weight"].shape[1], saved["actor"]["l3.weight"].shape[0]
    encoder, actor = Encoder(k, a), Actor(k, a, state_dependent=True)
    encoder.load_state_dict(saved["fixed_encoder"])
    actor.load_state_dict(saved["actor"])
    policy = HostPolicy(encoder, actor)
    policy.refresh()
    return lambda obs: policy(sense(obs, saved["circle"]))[0]


def evaluate(policy: HostPolicy, eval_envs, circle, max_action):
    """One deterministic episode per env, in lockstep. Returns pay and net turns of the first circular joint."""
    raw = np.stack([env.reset()[0] for env in eval_envs])
    start = raw[:, circle[0]].copy()
    returns = np.zeros(len(eval_envs))
    active = np.ones(len(eval_envs), dtype=bool)
    while active.any():
        actions, _ = policy(sense(raw, circle))
        for i in np.flatnonzero(active):
            raw[i], reward, terminated, truncated, _ = eval_envs[i].step(actions[i] * max_action)
            returns[i] += reward
            active[i] = not (terminated or truncated)
    return returns, (raw[:, circle[0]] - start) / (2 * np.pi)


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
    # TF32 rounds features to 10 bits, an error as large as the leverages measured late in a life.
    configure_runtime(matmul_precision="highest", allow_tf32=False)
    assert torch.cuda.is_available(), "CUDA is required"
    device = torch.device("cuda")

    env = gym.make(args.env_id)
    env.action_space.seed(args.seed)
    assert isinstance(env.action_space, gym.spaces.Box), "only continuous action space is supported"
    eval_envs = [gym.make(args.env_id) for _ in range(args.eval_eps)]
    for i, eval_env in enumerate(eval_envs):
        eval_env.reset(seed=args.seed + 100 + i)
    circle = circle_coordinates(env.unwrapped.model)

    raw, _ = env.reset(seed=args.seed)
    obs = sense(raw, circle)
    state_dim = len(obs)
    action_dim = int(np.prod(env.action_space.shape))
    max_action = float(env.action_space.high[0])

    agent = TD7Agent(state_dim, action_dim, env.spec.max_episode_steps, args, device, writer)
    timer = PhaseTimer()

    def save(path):
        torch.save({"actor": agent.actor.state_dict(), "fixed_encoder": agent.fixed_encoder.state_dict(),
                    "encoder": agent.encoder.state_dict(), "critic": agent.critic.state_dict(), "circle": circle,
                    "belief": {k: getattr(agent.belief, k) for k in ("white", "coef", "freq", "mean", "inv_scale", "out_mean", "out_inv_scale", "price")}}, path)

    start_time = time.time()
    allow_train = False
    ep_return, ep_length, ep_start = 0.0, 0, raw[circle[0]]
    life_return, life_nats, life_bonus = 0.0, 0.0, 0.0
    life_log = open(f"runs/{run_name}/life.jsonl", "a", buffering=1)
    next_timing_log = 10000
    # total_timesteps + 1 so the final evaluation at exactly total_timesteps fires (as in the original)
    for global_step in range(args.total_timesteps + 1):
        if global_step % args.eval_freq == 0:
            with timer.span("eval", use_cuda=False):
                pays, turns = evaluate(agent.policy, eval_envs, circle, max_action)
            writer.add_scalar("charts/episodic_return", pays.mean(), global_step)
            writer.add_scalar("charts/eval_turns", turns.mean(), global_step)
            print(f"global_step={global_step}, pay={pays.mean():.1f}, turns={turns.mean():.1f}", flush=True)
        if args.save_model and global_step and global_step % args.save_freq == 0:
            save(f"runs/{run_name}/step_{global_step}.cleanrl_model")

        with timer.span("rollout", use_cuda=False):
            if allow_train:
                action = agent.select_action(obs, rng)
            else:
                action = env.action_space.sample() / max_action
        with timer.span("env", use_cuda=False):
            next_raw, reward, terminated, truncated, _ = env.step(action * max_action)
        next_obs = sense(next_raw, circle)
        # The original bootstraps at the timeout step even when the env truly terminated there.
        agent.stage(obs, action, next_obs, reward, float(terminated and not truncated))
        obs, raw = next_obs, next_raw
        ep_return += float(reward)
        ep_length += 1

        if terminated or truncated:
            life_return += ep_return
            ep_turns = (raw[circle[0]] - ep_start) / (2 * np.pi)
            writer.add_scalar("life/return", ep_return, global_step)
            writer.add_scalar("life/total_return", life_return, global_step)
            writer.add_scalar("life/turns", ep_turns, global_step)
            writer.add_scalar("charts/episodic_length", ep_length, global_step)
            writer.add_scalar("charts/SPS", int(global_step / (time.time() - start_time)), global_step)
            with timer.span("belief"):
                lived = agent.live(agent.flush())
                if allow_train and agent.training_steps == 0:
                    agent.belief.rebuild(agent.storage[: agent.size], torch.cat(list(agent.recent)))
            if lived:
                report, detail = lived
                life_nats += report["nats"]
                life_bonus += report["bonus_per_step"] * ep_length
                for name, value in report.items():
                    writer.add_scalar(f"info/{name}", value, global_step)
                writer.add_scalar("info/life_nats", life_nats, global_step)
                writer.add_scalar("info/life_bonus", life_bonus, global_step)
                line = dict(step=global_step, pay=ep_return, turns=ep_turns, **report, **detail)
                life_log.write(json.dumps({k: [round(x, 4) for x in v] if isinstance(v, list) else round(float(v), 6) for k, v in line.items()}) + "\n")
            if allow_train:
                with timer.span("update"):
                    agent.train_burst(ep_length)
                agent.log(global_step)
            if global_step >= args.learning_starts:
                allow_train = True
            if global_step >= next_timing_log:
                next_timing_log += 10000
                for name, stats in timer.summary().items():
                    writer.add_scalar(f"time/{name}_s", stats["total_s"], global_step)
                timer.reset()
            raw, _ = env.reset()
            obs = sense(raw, circle)
            ep_return, ep_length, ep_start = 0.0, 0, raw[circle[0]]

    if args.save_model:
        save(f"runs/{run_name}/{args.exp_name}.cleanrl_model")
        print(f"model saved to runs/{run_name}/{args.exp_name}.cleanrl_model")

    life_log.close()
    env.close()
    for eval_env in eval_envs:
        eval_env.close()
    writer.close()

# TD7 PRACTICE VALUE v10: v8 plus a charge for breaking the simulator. NOT LAUNCHED: the charge failed its test on frozen selves.
#
#   Head    C(s, a, want) = discounted chance of a break under that self, targets in [0, 1], five networks averaged, trained apart from the
#           pay critic. The batch's priorities are undone by weights; breaks are also drawn on their own, at their true share.
#   Price   the actor maximises want . psi - want[pay] * price * C. Head and critic share gamma, so value = (pay per step - price * chance
#           per step) / (1 - gamma) and the price is in plain pay: that of an episode as lived, less the 1 / (1000 (1 - gamma)) = 10% that
#           the critic already stops counting at a break.
#   Test    (fork_price.py) restarted from v8's 425k and 500k networks, 60k steps. Charged learners break as often as uncharged ones. The
#           head is right to within about 5x while nobody optimises against it and 10 to 100x too low once the actor does.
#   Also    breaking rows are left out of the encoder's loss, --no-plan keeps practice uniform when lived too, life/mixed_return leaves
#           out the pay of a broken step.
import copy
import json
import math
import os
import random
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
    """total timesteps of the experiments; the plan counts the steps left"""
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
    play: bool = True
    """draw wants from D; False makes every want the real pay (TD7 control)"""
    become: bool = True
    """a backup may continue as the other drawn self when that is worth more to this one"""
    encode: str = "positions"
    """'positions': every position coordinate enters as sine and cosine; 'pitch': only pitch does (diagnostic, as v2)"""
    charge: bool = True
    """charge a break what it forfeits; False only learns the chance of one (v8, and the control of the fork test)"""
    danger_lr: float = 3e-4
    """the learning rate of the chance-of-a-break optimizer"""
    danger_members: int = 5
    """networks whose chances of a break are averaged"""
    plan: bool = True
    """allocate practice by forecast value; False keeps it uniform"""
    sweep_freq: int = 100000
    """evaluate every named self (pay, and each want at 45 and 90 degrees) every N env steps; also saves a checkpoint"""
    select_freq: int = 25000
    """with save_model: save the pay self every N env steps and keep the best one that never broke the simulator"""
    select_from: int = 300000
    """first step at which that is done"""
    select_eps: int = 50
    """episodes that choose it; none of them is reported as charts/episodic_return"""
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


class Danger(nn.Module):
    """Discounted chance that the simulator breaks from (s, a) on under self ``want``: logits (members, batch)."""

    def __init__(self, members, in_dim, start, hdim=256):
        super().__init__()
        self.members = members
        self.l0, self.l1, self.l2 = EnsembleLinear(members, in_dim, hdim), EnsembleLinear(members, hdim, hdim), EnsembleLinear(members, hdim, 1)
        nn.init.zeros_(self.l2.weight)
        nn.init.constant_(self.l2.bias, math.log(start / (1 - start)))

    def forward(self, state, action, want):
        h = torch.cat([state, action, want], 1).expand(self.members, -1, -1)
        h = F.elu(F.layer_norm(self.l0(h), (self.l0.weight.shape[2],)))
        return self.l2(F.elu(self.l1(h))).squeeze(2)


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
        # Before any break the chance is one per life so far, seen through the discount: the same everywhere, so it steers nothing.
        start = 1 / (args.learning_starts * (1 - args.gamma))
        danger_dim = state_dim + action_dim + self.want_dim
        self.danger, self.danger_target = (Danger(args.danger_members, danger_dim, start, args.hidden_dim).to(device) for _ in range(2))
        for target, source in (
            (self.danger_target, self.danger),
            (self.actor_target, self.actor),
            (self.critic_target, self.critic),
            (self.fixed_encoder, self.encoder),
            (self.fixed_encoder_target, self.encoder),
        ):
            target.load_state_dict(source.state_dict())
            target.requires_grad_(False)
        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=args.actor_lr, **adam)
        self.critic_optimizer = torch.optim.Adam(self.critic.parameters(), lr=args.critic_lr, **adam)
        self.danger_optimizer = torch.optim.Adam(self.danger.parameters(), lr=args.danger_lr, **adam)
        self.encoder_optimizer = torch.optim.Adam(self.encoder.parameters(), lr=args.encoder_lr, **adam)
        # (destination, source) pairs of every hard update, in TD7's order (target before fixed).
        self._hard_updates = [
            (list(self.danger_target.parameters()), list(self.danger.parameters())),
            (list(self.actor_target.parameters()), list(self.actor.parameters())),
            (list(self.critic_target.parameters()), list(self.critic.parameters())),
            (list(self.fixed_encoder_target.parameters()), list(self.fixed_encoder.parameters())),
            (list(self.fixed_encoder.parameters()), list(self.encoder.parameters())),
        ]

        # Entropy is confined to the actor loss; autotuning holds the mean sigma near target_sigma.
        optimizers = [self.encoder_optimizer, self.critic_optimizer, self.danger_optimizer, self.actor_optimizer]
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
        # Cumulative allocation over the 2 * coords signed wants (up, then down); the host rewrites it between bursts.
        self.allocation = torch.arange(1, 2 * coords + 1, **f32) / (2 * coords)
        # Breaks are too rare for the batch to meet, so their rows are also drawn on their own. The price is the pay a break forfeits.
        self.broken = torch.zeros(65536, dtype=torch.long, device=device)
        self.breaks = torch.zeros(1, dtype=torch.long, device=device)
        self.price = torch.zeros((), **f32)
        self.state_mean, self.state_std = torch.zeros(state_dim, **f32), torch.ones(state_dim, **f32)
        self.metric_names = ["encoder_loss", "critic_loss", "q_values", "actor_loss", "sigma_mean", "sigma_min", "sigma_max",
                             "pay_became", "pay_gain", "danger_loss", "pay_chance"]
        self.metrics = torch.zeros(len(self.metric_names), **f32)

        maybe_compile = (
            (lambda fn: torch.compile(fn, fullgraph=True, dynamic=False, options={"triton.cudagraphs": False}))
            if args.compile
            else (lambda fn: fn)
        )
        self._encoder_loss = maybe_compile(self._encoder_loss_fn)
        self._critic_loss = maybe_compile(self._critic_loss_fn)
        self._danger_loss = maybe_compile(self._danger_loss_fn)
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
        ended = index[self.storage[index, -1] == 0]
        self.broken.index_copy_(0, self.breaks + torch.arange(len(ended), device=self.device), ended)
        self.breaks += len(ended)
        self.staged = 0
        s, a = self.state_dim, self.action_dim
        rows = self.storage[: self.size]
        self.state_mean.copy_(rows[:, :s].mean(0)), self.state_std.copy_(rows[:, :s].std(0).clamp(min=1e-3))
        self.change_scale.copy_(rows[:, -2].std() / rows[:, 2 * s + a : -2].square().mean(0).sqrt().clamp(min=1e-6))

    def set_price(self, episode_pay):
        """What a break forfeits: the pay of an episode, less the share within the discount's horizon, which the pay critic already
        stops counting at a break."""
        within = 1 / (1 - self.args.gamma) / self.staging.shape[0]
        self.price.fill_(max(episode_pay, 0.0) * (1 - within) * self.args.charge)

    def set_allocation(self, share):
        self.allocation.copy_(torch.from_numpy(np.cumsum(share).astype(np.float32)))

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
        """n draws from D as unit vectors: half pay, a quarter bare wants, a quarter on the rays between them."""
        u = torch.rand(3, n, device=self.device)
        practise = (u[0] < 0.5).float() if self.args.play else torch.zeros_like(u[0])
        angle = practise * (2 * u[1]).clamp(max=1) * (math.pi / 2)
        ray = torch.searchsorted(self.allocation, u[2] * self.allocation[-1]).clamp(max=2 * self.coords - 1)
        want = torch.zeros(n, self.want_dim, device=self.device)
        want[:, 0] = torch.where(angle < math.pi / 2, angle.cos(), 0.0)
        sign = torch.where(ray < self.coords, 1.0, -1.0)
        return want.scatter(1, (1 + ray % self.coords).unsqueeze(1), (angle.sin() * sign).unsqueeze(1))

    def _chances(self, danger, state, action, want):
        return danger((state - self.state_mean) / self.state_std, action, want).sigmoid()  # (members, batch)

    def _danger_loss_fn(self, batch, p, after, weight, broken, broken_want, broken_share):
        """Targets in [0, 1]: 1 where it broke, else the discounted chance after. ``weight`` undoes the batch's priorities, which
        depend on how the step turned out; the breaks are left out of it and enter as rows of their own, at their true share."""
        state, action, _, _, _, not_done = self._split(batch)
        s, a = self.state_dim, self.action_dim
        rows, wants = torch.cat([batch[:, : s + a], broken[:, : s + a]]), torch.cat([p, broken_want])
        logits = self.danger((rows[:, :s] - self.state_mean) / self.state_std, rows[:, s:], wants)
        n = batch.shape[0]
        lived = F.binary_cross_entropy_with_logits(logits[:, :n], self.args.gamma * after, reduction="none") * (weight * not_done[:, 0])
        return (lived.mean(1) + broken_share * F.softplus(-logits[:, n:]).mean(1)).sum()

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
            chance = self._chances(self.danger_target, s2, next_action, selves)
            cost = self.price * p[:, 0]
            become = (turn - cost * chance[:, n:].mean(0) > stay - cost * chance[:, :n].mean(0)) & args.become
            after = torch.where(become, chance[:, n:], chance[:, :n])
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
        return loss, td, q_target.max(), q_target.min(), value[:, 0].detach().mean(), fixed_zs, became, gain, after, (chance[:, :n].mean(0) * pay).sum() / count

    def _actor_loss_fn(self, state, fixed_zs, p, eps, alpha):
        mu, log_std = self.actor(state, fixed_zs, p)
        # Reparameterized a = mu + sigma*eps (grad to mean and log_std head), unclamped as in the base.
        action = mu + log_std.exp() * eps if self.args.sd_noise else mu
        psi = self.critic(state, action, self.fixed_encoder.zsa(fixed_zs, action), fixed_zs, p)
        chance = self._chances(self.danger, state, action, p).mean(0)
        loss = -(judge(psi, p).mean(1) - self.price * p[:, 0] * chance).mean()  # TD7 averages both critics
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
            weight = csum.gather(0, self.last) / ((self.last + 1) * self.priority[ind].clamp(min=1e-6))

            self.encoder_optimizer.zero_grad(set_to_none=False)
            encoder_loss = self._encoder_loss(batch)
            encoder_loss.backward()
            self.encoder_optimizer.step()

            noise = torch.randn(args.batch_size, self.action_dim, device=device)
            self.critic_optimizer.zero_grad(set_to_none=False)
            p, o, q = (self._draw_wants(args.batch_size) for _ in range(3))
            critic_loss, td, qt_max, qt_min, q_mean, fixed_zs, became, gain, after, pay_chance = self._critic_loss(
                batch, noise, p, o, q, self.min_target, self.max_target
            )
            critic_loss.backward()
            self.critic_optimizer.step()

            some = (torch.rand(64, device=device) * self.breaks).long()
            broken = self.storage.index_select(0, self.broken[some])
            self.danger_optimizer.zero_grad(set_to_none=False)
            danger_loss = self._danger_loss(batch, p, after, weight, broken, self._draw_wants(64), self.breaks / (self.last + 1))
            danger_loss.backward()
            self.danger_optimizer.step()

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
                self.metrics[9].copy_(danger_loss.detach())
                self.metrics[10].copy_(pay_chance)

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
            for name in ("encoder_loss", "critic_loss", "q_values", "actor_loss", "pay_became", "pay_gain", "danger_loss", "pay_chance"):
                self.writer.add_scalar(f"losses/{name}", values[name], self.training_steps)
            self.writer.add_scalar("charts/max_target", self.max_target.item(), self.training_steps)
            self.writer.add_scalar("charts/min_target", self.min_target.item(), self.training_steps)
            if self.args.sd_noise and self.training_steps % 1000 == 0:
                for name in ("sigma_mean", "sigma_min", "sigma_max"):
                    self.writer.add_scalar(f"charts/{name}", values[name], self.training_steps)
                self.writer.add_scalar("losses/alpha", self.log_alpha.exp().item(), self.training_steps)

    # ---- acting -------------------------------------------------------------------------------
    def select_action(self, state, want, rng):
        mu, log_std = self.policy(state[None], want[None])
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


PITCH = 1  # used by --encode pitch and the turn diagnostic only


class PracticeBelief:
    """What each want's own practice has done so far, and what more of it would be worth. See the header.

    Units: stretches in episodes of 1000 steps, own practice in 1000 steps, net change in ranges under random acting.
    """

    POWERS = (1.0, 1.5, 2.0)
    LAGS = (50, 400)
    GROWTH = (0.0, 0.2, 0.4, 0.6, 0.8, 1.0)

    def __init__(self, coords, seed, draws=256):
        self.coords, self.wants = coords, 2 * coords
        self.lo, self.hi, self.reach = np.full(coords, np.inf), np.full(coords, -np.inf), np.zeros(coords)
        self.pay_sum = self.pay_lo = self.pay_hi = self.pay_reach = 0.0
        self.rows = [[] for _ in range(self.wants + 1)]  # last list: the pay self
        self.own = np.zeros(self.wants + 1)
        self.episode, self.growth = [], []  # random acting: raw observations, then per-episode displacement growth
        self.free = np.full(self.wants, 0.5)
        rng = np.random.default_rng(seed)  # one set of draws shared by all wants: equal beliefs get equal value
        self.z, self.pick = rng.standard_normal((6, draws)), rng.random((2, draws)) * 0.999999
        # Growth to come: when, in ln(practice) from now, each power takes over, and the powers after the present one. ln(practice)
        # can still grow by 5.5 at most, so 16 renewals leave none out.
        self.renewed = np.concatenate([np.zeros((1, draws)), np.cumsum(rng.exponential(size=(17, draws)), 0)])
        self.powers = rng.choice(self.GROWTH, (16, draws))

    # -- random acting: the yardstick of each coordinate and of accumulated pay
    def random_step(self, raw, reward):
        self.episode.append(np.array(raw, dtype=np.float64))
        np.minimum(self.lo, raw, out=self.lo), np.maximum(self.hi, raw, out=self.hi)
        self.pay_sum += reward
        self.pay_lo, self.pay_hi = min(self.pay_lo, self.pay_sum), max(self.pay_hi, self.pay_sum)

    def random_episode_end(self):
        self.reach = np.maximum(self.reach, self.hi - self.lo)
        self.pay_reach = max(self.pay_reach, self.pay_hi - self.pay_lo)
        self.lo[:], self.hi[:] = np.inf, -np.inf
        x, self.episode = np.stack(self.episode)[100:], []  # past the fall from the start pose
        if len(x) > 2 * self.LAGS[1]:
            self.growth.append([((x[lag:] - x[:-lag]) ** 2).mean(0) for lag in self.LAGS])
            self._infer_free()
        self.pay_sum = self.pay_lo = self.pay_hi = 0.0

    def _infer_free(self):
        """How free each coordinate is: the part of its long-lag displacement (msd) that short lags don't already show.

        0 if displacement has stopped growing with lag, 1 - short / long = 0.875 if it drifts like a random walk."""
        short, long = np.array(self.growth).sum(0)
        self.free = np.tile(np.clip(1 - short / long, 1e-3, 0.999), 2)

    def record(self, ray, steps, change, pay):
        """A lived stretch: ray = signed want index, or -1 for the pay self."""
        sign = 1 if ray < self.coords else -1
        net = 0.0 if ray < 0 else sign * change[ray % self.coords] / self.reach[ray % self.coords]
        self.own[ray] += steps / 1000
        self.rows[ray].append((self.own[ray], steps / 1000, net, pay))

    @staticmethod
    def _fit(X, y, weight, noise, prior_sd):
        """Gaussian linear model with known noise: posterior mean, a square root of its covariance, log evidence."""
        A = (X * (weight / noise)[:, None]).T @ X + np.diag(prior_sd**-2.0)
        b = X.T @ (y * weight / noise)
        chol = np.linalg.cholesky(A)
        half = np.linalg.solve(chol, b)
        mean = np.linalg.solve(chol.T, half)
        evidence = 0.5 * half @ half - np.log(np.diag(chol)).sum() - np.log(prior_sd).sum()
        return mean, np.linalg.inv(chol).T, evidence

    def _noise(self, X, y, weight, prior_sd, guess):
        """Residual variance, shrunk to ``guess`` with the weight of four stretches; two refits suffice."""
        noise = guess
        for _ in range(2):
            mean = self._fit(X, y, weight, noise, prior_sd)[0]
            noise = (4 * guess + (weight * (y - X @ mean) ** 2).sum()) / (4 + weight.sum())
        return noise

    def pay_level(self):
        """The pay self's present pay per 1000 steps, as lived."""
        n, length, _, pay = np.array(self.rows[-1]).T
        weight = n / n[-1]
        X = np.stack([np.ones_like(n), length, length * (n - n[-1])], 1)
        scale = max(self.pay_reach, np.abs(pay / length)[length > 0.02].max(initial=0.0))
        prior = np.array([0.1 * scale, 10 * scale, 10 * scale / n[-1]])
        noise = self._noise(X, pay, weight, prior, (0.1 * scale) ** 2)
        return self._fit(X, pay, weight, noise, prior)[0][1]

    def plan(self, steps_left):
        """Share of practice per signed want, plus what it was computed from."""
        Y = self.pay_level()
        Ys = max(Y, self.pay_reach)
        reached = Ys / self.pay_reach  # the pay coordinate's own sustained change per episode, in its random ranges
        pay_own = max(self.own[-1], 1.0)
        ahead = np.linspace(0, steps_left / 1000, 41)[1:]  # episodes from now
        evidence, gain, level, slope, yields = np.zeros((5, self.wants + 1))
        for k in range(self.wants + 1):  # the last one is a want nobody has practised
            n, length, net, pay = np.array(self.rows[k] if k < self.wants else []).reshape(-1, 4).T
            weight, own = (n / n[-1] if len(n) else n), self.own[k] if k < self.wants else 0.0
            one = np.ones_like(n)
            X, prior = np.stack([one, 1 - np.exp(-10 * length), length], 1), np.array([1.0, 1.0, reached])
            noise = self._noise(X, net, weight, prior, 0.25**2)
            # A is the present level for a practised want; for an unpractised one, the level after as much practice as pay has had.
            # The clock starts one episode early, for what the shared networks already know.
            unit, late = (own + 1, 1.0) if k < self.wants else (pay_own, 0.0)
            fits = [self._fit(X * np.stack([one, one, ((n + late) / unit) ** h], 1), net, weight, noise, prior) for h in self.GROWTH]
            chance = np.array([fit[2] for fit in fits])
            evidence[k] = np.logaddexp.reduce(chance) - np.log(len(chance)) - self._fit(X[:, :2], net, weight, noise, prior[:2])[2]
            chance = np.exp(chance - np.logaddexp.reduce(chance))
            grown = np.searchsorted(np.cumsum(chance), self.pick[1]).clip(max=len(chance) - 1)
            A = np.stack([fit[0][2] + (fit[1] @ self.z[:3])[2] for fit in fits])[grown, np.arange(len(grown))]
            h = np.array(self.GROWTH)
            so_far = own + late  # bare stretches are 1/4 of life
            if k < self.wants:  # ln of the growth from here: each power times the part of ln(practice) it governs
                far = np.log((so_far + 0.25 * ahead[:, None]) / so_far)
                spans = np.diff(np.minimum(self.renewed[:, None], far), axis=0)  # (power, time, draw)
                growth = np.exp(h[grown] * spans[0] + (self.powers[:, None] * spans[1:]).sum(0))
                change = np.maximum(A * growth, 0)  # A is the level now
            else:
                change = np.maximum(A * (0.25 * ahead[:, None] / unit) ** h[grown], 0)
            now_at = np.array([fit[0][2] for fit in fits])
            level[k], slope[k] = chance @ now_at, chance @ (h * now_at) / unit
            shift = chance @ np.stack([fit[0][:2] for fit in fits])
            # Pay as a power of the change per episode, the power weighed by its evidence.
            beyond = np.maximum(net - X[:, :2] @ shift, 0)
            forecasts, weights, now = [], [], []
            for power in self.POWERS:
                x = beyond**power * length ** (1 - power)
                prior_pay = np.array([0.1 * Ys, Ys, Ys / reached**power])
                Xp = np.stack([one, length, x], 1)
                noise_pay = self._noise(Xp, pay, weight, prior_pay, (0.05 * Ys) ** 2)
                m, r, e = self._fit(Xp, pay, weight, noise_pay, prior_pay)
                c = m[:, None] + r @ self.z[3:]
                forecasts.append(c[1] + c[2] * change**power)
                weights.append(e - 0.5 * (weight.sum() * np.log(noise_pay) + (weight * pay**2).sum() / noise_pay))
                now.append(m[1] + m[2] * max(level[k], 0) ** power)
            weights = np.exp(np.array(weights) - max(weights))
            weights /= weights.sum()
            yields[k] = weights @ np.array(now)
            chosen = np.searchsorted(np.cumsum(weights), self.pick[0]).clip(max=len(self.POWERS) - 1)
            over = np.take_along_axis(np.stack(forecasts), chosen[None, None, :], 0)[0] - Y  # (time, draws)
            passed = np.maximum.accumulate(over > 0, 0)
            value = np.where(passed, over, 0.5 * over).sum(0) * (ahead[1] - ahead[0])
            gain[k] = np.where(passed[-1], np.maximum(value, 0), 0).mean()
        evidence, gain, fresh, level, slope, yields = evidence[:-1], gain[:-1], gain[-1], level[:-1], slope[:-1], yields[:-1]
        own = self.own[:-1]
        odds = self.free / np.maximum(1 - self.free, 1e-12) * np.exp(np.clip(evidence, -50, 50))
        sustained = odds / (1 + odds)
        later = np.maximum(self.free - sustained, 0) * ahead[-1] / 4 / (ahead[-1] / 4 + own + 1e-9)
        value = sustained * gain + later * fresh
        total = value.sum()
        allocation = value / total if total > 0 else self.free / self.free.sum()
        return allocation, dict(value=value, sustained=sustained, free=self.free, level=level, slope=slope, yields=yields, own=own.copy(), pay=Y, reached=reached, fresh=fresh)


def draw_want(rng, coords, play, allocation):
    """Host twin of TD7Agent._draw_wants for the self that lives next: (want, ray), ray -1 = pay, None = a mixture."""
    want = np.zeros(1 + coords, dtype=np.float32)
    if not play or rng.random() < 0.5:
        want[0] = 1
        return want, -1
    ray, part = int(rng.choice(2 * coords, p=allocation)), min(2 * rng.random(), 1.0)
    sign = 1 if ray < coords else -1
    want[1 + ray % coords] = sign * np.sin(part * np.pi / 2)
    if part < 1:
        want[0] = np.cos(part * np.pi / 2)
        return want, None
    return want, ray


def named_wants(coords):
    wants, names = [np.eye(1 + coords, dtype=np.float32)[0]], ["pay"]
    for sign in (1, -1):
        for i in range(coords):
            for degrees in (45, 90):
                want = np.zeros(1 + coords, dtype=np.float32)
                want[0], want[1 + i] = float(degrees == 45) * np.sqrt(0.5), sign * np.sin(np.radians(degrees))
                wants.append(want)
                names.append(f"{'+' if sign > 0 else '-'}{i}@{degrees}")
    return np.stack(wants), names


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
    positions = [PITCH] if args.encode == "pitch" else list(range(env.unwrapped.model.nq - 1))
    sense = make_sense(positions)
    wants, want_names = named_wants(coords)
    eval_envs = [gym.make(args.env_id) for _ in range(max(args.eval_eps, len(wants)))]
    for i, eval_env in enumerate(eval_envs):
        eval_env.reset(seed=args.seed + 100 + i)
    select_envs = [gym.make(args.env_id) for _ in range(args.select_eps if args.save_model else 0)]
    for i, select_env in enumerate(select_envs):
        select_env.reset(seed=args.seed + 1000 + i)
    select_breaks, best_unbroken = [Breaks(select_env) for select_env in select_envs], -np.inf
    breaks, eval_breaks, lived_breaks = Breaks(env), [Breaks(eval_env) for eval_env in eval_envs], 0
    assert isinstance(env.action_space, gym.spaces.Box), "only continuous action space is supported"

    state_dim = coords + len(positions)
    action_dim = int(np.prod(env.action_space.shape))
    max_action = float(env.action_space.high[0])

    agent = TD7Agent(state_dim, action_dim, coords, env.spec.max_episode_steps, args, device, writer)
    timer = PhaseTimer()

    start_time = time.time()
    allow_train = False
    belief = PracticeBelief(coords, args.seed)
    allocation = np.full(2 * coords, 0.5 / coords)  # until the random phase ends
    want, ray = draw_want(rng, coords, args.play, allocation)
    pay_wants = np.repeat(wants[:1], args.eval_eps, 0)
    raw, _ = env.reset(seed=args.seed)
    breaks.reset()
    obs = sense(raw)
    ep_return, ep_length = 0.0, 0
    stretch_raw, stretch_step, stretch_return = raw, 0, 0.0
    stretches, plan_log = open(f"runs/{run_name}/stretches.jsonl", "a"), open(f"runs/{run_name}/plan.jsonl", "a")

    def save(path, want):
        states = {name: getattr(agent, name).state_dict() for name in ("actor", "encoder", "fixed_encoder", "critic", "danger")}
        torch.save({**states, "change_scale": agent.change_scale, "state_mean": agent.state_mean, "state_std": agent.state_std, "positions": positions, "want": want}, path)

    def end_stretch(raw, step):
        """Log the stretch the present self has just lived; bare wants and pay also inform the belief."""
        global stretch_raw, stretch_step, stretch_return
        steps, change = step - stretch_step, raw - stretch_raw
        if allow_train and steps:
            stretches.write(json.dumps({"step": step, "ray": ray, "want": [round(float(x), 3) for x in want[[0, 1 + int(np.abs(want[1:]).argmax())]]],
                                        "coord": int(np.abs(want[1:]).argmax()), "steps": steps, "pay": round(stretch_return, 2),
                                        "change": np.round(change / belief.reach, 3).tolist()}) + "\n")
            if ray is not None:
                belief.record(ray, steps, change, stretch_return)
        stretch_raw, stretch_step, stretch_return = raw, step, 0.0

    next_timing_log = 10000
    # total_timesteps + 1 so the final evaluation at exactly total_timesteps fires (as in the original)
    for global_step in range(args.total_timesteps + 1):
        if global_step % args.eval_freq == 0:
            with timer.span("eval", use_cuda=False):
                eval_pays, _, _, eval_broke = evaluate(agent.policy, sense, eval_envs[: args.eval_eps], eval_breaks, pay_wants, max_action)
            writer.add_scalar("charts/episodic_return", eval_pays.mean(), global_step)
            writer.add_scalar("breaks/eval_episodes", eval_broke.sum(), global_step)
            if not eval_broke.all():
                writer.add_scalar("breaks/eval_return_unbroken", eval_pays[~eval_broke].mean(), global_step)
            print(f"global_step={global_step}, pay_self={eval_pays.mean():.1f} broke={eval_broke.sum()}/{args.eval_eps} lived breaks={lived_breaks}", flush=True)
        if args.play and global_step and global_step % args.sweep_freq == 0:
            with timer.span("eval", use_cuda=False):
                pays, changes, speeds, sweep_broke = evaluate(agent.policy, sense, eval_envs[: len(wants)], eval_breaks, wants, max_action)
            turns = changes[:, PITCH] / (2 * np.pi)
            ranges = changes / belief.reach
            leader = int(allocation.argmax())
            bare = 2 + 2 * leader  # row of the leader's bare want in named_wants
            own = np.array([(1 if k < coords else -1) * ranges[2 + 2 * k, k % coords] for k in range(2 * coords)])
            for name, x in (("leader_pay", pays[bare]), ("leader_own_change", own[leader]), ("leader_turns", turns[bare]),
                            ("pay_turns", turns[0]), ("most_own_change", own.max()), ("max_turns", np.abs(turns).max()),
                            ("best_other_pay", pays[1:].max())):
                writer.add_scalar(f"selves/{name}", x, global_step)
            print(f"  selves: leader {want_names[bare]} share={allocation[leader]:.2f} own change={own[leader]:.1f} ranges turns={turns[bare]:.1f} "
                  f"pay={pays[bare]:.0f} | most own change {want_names[2 + 2 * int(own.argmax())]} {own.max():.1f} | pay self {pays[0]:.0f} turns={turns[0]:.1f} "
                  f"| best other {want_names[1 + int(pays[1:].argmax())]} {pays[1:].max():.0f}", flush=True)
            with open(f"runs/{run_name}/selves.jsonl", "a") as f:
                f.write(json.dumps({"step": global_step, "names": want_names, "pay": pays.round(1).tolist(), "turns": turns.round(2).tolist(),
                                    "own_change": own.round(2).tolist(), "joint_speed": speeds.round(1).tolist(), "broke": sweep_broke.tolist()}) + "\n")
            if args.save_model:
                save(f"runs/{run_name}/pay_{global_step}.cleanrl_model", wants[0])
                save(f"runs/{run_name}/leader_{global_step}.cleanrl_model", wants[bare])

        if args.save_model and global_step >= args.select_from and global_step % args.select_freq == 0:
            with timer.span("eval", use_cuda=False):
                tried, _, _, tried_broke = evaluate(agent.policy, sense, select_envs, select_breaks, np.repeat(wants[:1], args.select_eps, 0), max_action)
            save(f"runs/{run_name}/pay_{global_step}.cleanrl_model", wants[0])
            kept = not tried_broke.any() and tried.mean() > best_unbroken
            if kept:
                best_unbroken = tried.mean()
                save(f"runs/{run_name}/best_unbroken.cleanrl_model", wants[0])
            writer.add_scalar("select/broken", tried_broke.sum(), global_step)
            if not tried_broke.any():
                writer.add_scalar("select/return_unbroken", tried.mean(), global_step)
            print(f"  select: step={global_step} broke={tried_broke.sum()}/{args.select_eps} "
                  f"{'pay=%.0f' % tried.mean() if not tried_broke.any() else 'not a score'}{' kept' if kept else ''}", flush=True)

        with timer.span("rollout", use_cuda=False):
            if rng.random() < 1 - args.gamma:
                end_stretch(raw, global_step)
                want, ray = draw_want(rng, coords, args.play, allocation)
            if allow_train:
                action = agent.select_action(obs, want, rng)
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
            if not allow_train:
                belief.random_step(raw, float(reward))
            stretch_return += float(reward)
            ep_return += float(reward)
        ep_length += 1

        if terminated or truncated:
            end_stretch(raw, global_step + 1)
            if not allow_train:
                belief.random_episode_end()
                if args.plan:
                    allocation = belief.free / belief.free.sum()
                    agent.set_allocation(allocation)
            elif args.play and args.plan and belief.rows[-1]:
                with timer.span("plan", use_cuda=False):
                    allocation, why = belief.plan(args.total_timesteps - global_step)
                agent.set_allocation(allocation)
                agent.set_price(why["pay"])
                writer.add_scalar("breaks/price", agent.price.item(), global_step)
                leader = int(allocation.argmax())
                for name, x in (("leader", leader), ("leader_share", allocation[leader]), ("leader_level", why["level"][leader]),
                                ("leader_yield", why["yields"][leader]), ("pay_level", why["pay"]),
                                ("effective_wants", np.exp(-(allocation * np.log(allocation + 1e-12)).sum()))):
                    writer.add_scalar(f"plan/{name}", x, global_step)
                plan_log.write(json.dumps({"step": global_step, "share": allocation.round(4).tolist(),
                                           **{name: np.round(x, 4).tolist() for name, x in why.items()}}) + "\n")
                plan_log.flush(), stretches.flush()
            writer.add_scalar("life/mixed_return", ep_return, global_step)
            writer.add_scalar("breaks/lived_episodes", lived_breaks, global_step)
            writer.add_scalar("charts/episodic_length", ep_length, global_step)
            writer.add_scalar("charts/SPS", int(global_step / (time.time() - start_time)), global_step)
            with timer.span("update"):
                agent.flush()
                if allow_train:
                    agent.train_burst(ep_length)
            if global_step >= args.learning_starts:
                allow_train = True
            if global_step >= next_timing_log:
                next_timing_log += 10000
                for name, stats in timer.summary().items():
                    writer.add_scalar(f"time/{name}_s", stats["total_s"], global_step)
                timer.reset()
            raw, _ = env.reset()
            breaks.reset()
            obs = sense(raw)
            stretch_raw = raw
            ep_return, ep_length = 0.0, 0

    if args.save_model:
        save(f"runs/{run_name}/{args.exp_name}.cleanrl_model", wants[0])
    stretches.close(), plan_log.close()

    env.close()
    for eval_env in eval_envs + select_envs:
        eval_env.close()
    writer.close()

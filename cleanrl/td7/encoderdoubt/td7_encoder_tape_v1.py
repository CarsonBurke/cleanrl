# TD7 ENCODER TAPE v1: plain TD7 that writes down every encoder it ever used and every step it lived, in order.
# Base: ../infogain/td7_infogain_v1.py with --no-explore, information critics and bonus removed. The learner is not changed.
#
# Idea: a belief over readouts of a learned encoder has to be rebuilt from the stored life at every encoder change. In
#   benchmarks/session_theory_v1/belief/bamdp/BamdpLearned.lean each rise of log det P at such a change is charged as information that
#   must be bought again (swell), and fads_loss is a case where those rises alone cost a constant loss per episode. How large they are
#   for a real TD7 encoder is not known. With the tape it can be measured offline for any feature scale, noise and change interval.
# Hypothesis: late in training one episode teaches a fraction of a nat while each encoder change moves log det P by more than that, so
#   the summed rises are comparable with the total fall. Thresholds and measurement: benchmarks/encoder_doubt/ (written before launch).
# This run makes no claim about return. It should match the control it was cut from (16.6k at 1M).
import json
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
    """the discount factor gamma"""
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
    save_tape: bool = True
    """write the lived rows and every fixed encoder to the `runs/{run_name}` folder (about 5.5 GB per 1M steps)"""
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
        return self.zsa3(F.elu(self.zsa2(zsa)))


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
    """TD7's two critics, fused; no weights are shared. Returns (batch, 2)."""

    def __init__(self, state_dim, action_dim, zs_dim=256, hdim=256):
        super().__init__()
        self.hdim = hdim
        self.q0 = nn.Linear(state_dim + action_dim, 2 * hdim)  # both first layers side by side
        self.q1 = EnsembleLinear(2, 2 * zs_dim + hdim, hdim)
        self.q2 = EnsembleLinear(2, hdim, hdim)
        self.q3 = EnsembleLinear(2, hdim, 1)

    def forward(self, state, action, zsa, zs):
        batch = state.shape[0]
        h = avg_l1_norm(self.q0(torch.cat([state, action], 1)).view(batch, 2, self.hdim)).transpose(0, 1)
        embeddings = torch.cat([zsa, zs], 1).expand(2, batch, -1)
        h = F.elu(self.q1(torch.cat([h, embeddings], 2)))
        h = F.elu(self.q2(h))
        return self.q3(h).squeeze(-1).transpose(0, 1)


class Tape:
    """The life and every network that was in force, on disk and in order.

    life.f32      one row per lived step: state | action | next_state | reward | not_done
    encoders.f32  one flat fixed encoder per swap, layers in the order of ``layout`` in tape.json
    swaps.i64     (lived steps, training steps) at each swap
    """

    def __init__(self, folder, encoder, row_dim, state_dim, action_dim):
        self.life, self.encoders, self.swaps = (open(f"{folder}/{name}", "wb") for name in ("life.f32", "encoders.f32", "swaps.i64"))
        layout = [(name, list(p.shape)) for name, p in encoder.named_parameters()]
        with open(f"{folder}/tape.json", "w") as f:
            json.dump(dict(row_dim=row_dim, state_dim=state_dim, action_dim=action_dim, layout=layout), f)

    def live(self, rows):
        rows.tofile(self.life)

    def swap(self, encoder, lived, trained):
        torch.cat([p.detach().reshape(-1) for p in encoder.parameters()]).cpu().numpy().tofile(self.encoders)
        np.array([lived, trained], dtype=np.int64).tofile(self.swaps)

    def close(self):
        for f in (self.life, self.encoders, self.swaps):
            f.close()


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
    def __init__(self, state_dim, action_dim, max_episode_steps, args: Args, device, writer: SummaryWriter, folder):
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

        f32 = dict(device=device, dtype=torch.float32)
        self.max_priority = torch.ones((), **f32)
        self.running_max = torch.full((), -1e8, **f32)
        self.running_min = torch.full((), 1e8, **f32)
        self.max_target = torch.zeros((), **f32)
        self.min_target = torch.zeros((), **f32)
        self.metric_names = ["encoder_loss", "critic_loss", "q_values", "actor_loss", "sigma_mean", "sigma_min", "sigma_max"]
        self.metrics = torch.zeros(len(self.metric_names), **f32)
        self.tape = Tape(folder, self.fixed_encoder, self.row_dim, state_dim, action_dim) if args.save_tape else None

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
            state_tensors=[self.priority, self.max_priority, self.running_max, self.running_min, self.metrics],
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
        self.ptr = (self.ptr + n) % self.args.buffer_size
        self.size = min(self.size + n, self.args.buffer_size)
        self.last.fill_(self.size - 1)
        if self.tape:
            self.tape.live(self.staging_np[:n])
        self.staged = 0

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

    def _critic_loss_fn(self, batch, noise, min_target, max_target):
        state, action, next_state, reward, not_done = self._split(batch)
        args = self.args
        with torch.no_grad():
            fixed_target_zs = self.fixed_encoder_target.zs(next_state)
            noise = (noise * args.target_policy_noise).clamp(-args.noise_clip, args.noise_clip)
            next_mu, _ = self.actor_target(next_state, fixed_target_zs)
            next_action = (next_mu + noise).clamp(-1, 1)
            fixed_target_zsa = self.fixed_encoder_target.zsa(fixed_target_zs, next_action)
            q_next = self.critic_target(next_state, next_action, fixed_target_zsa, fixed_target_zs)
            q_next = q_next.min(1, keepdim=True)[0].clamp(min_target, max_target)
            q_target = reward + not_done * args.gamma * q_next
            fixed_zs = self.fixed_encoder.zs(state)
            fixed_zsa = self.fixed_encoder.zsa(fixed_zs, action)
        q = self.critic(state, action, fixed_zsa, fixed_zs)
        td = (q - q_target).abs()
        return lap_huber(td, args.min_priority), td.detach(), q_target.max(), q_target.min(), fixed_zs, q.detach().mean()

    def _actor_loss_fn(self, state, fixed_zs, eps, alpha):
        mu, log_std = self.actor(state, fixed_zs)
        # Reparameterized a = mu + sigma*eps (grad to mean and log_std head), unclamped as in the base.
        action = mu + log_std.exp() * eps
        q = self.critic(state, action, self.fixed_encoder.zsa(fixed_zs, action), fixed_zs)
        return -q.mean() - alpha * log_std.sum(-1).mean(), log_std  # TD7 averages both critics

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
            critic_loss, td, qt_max, qt_min, fixed_zs, q_mean = self._critic_loss(batch, noise, self.min_target, self.max_target)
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

    def train_burst(self, steps):
        for _ in range(steps):
            self.training_steps += 1
            self.window.replay(self.graphs[int(self.training_steps % self.args.policy_freq == 0)])
            if self.training_steps % self.args.target_update_rate == 0:
                self.hard_update()
                if self.tape:
                    self.tape.swap(self.fixed_encoder, self.size, self.training_steps)
        self.policy.refresh()

    def log(self, step):
        values = dict(zip(self.metric_names, self.metrics.tolist()))
        for name in ("encoder_loss", "critic_loss", "q_values", "actor_loss"):
            self.writer.add_scalar(f"losses/{name}", values[name], step)
        for name in ("sigma_mean", "sigma_min", "sigma_max"):
            self.writer.add_scalar(f"charts/{name}", values[name], step)
        scalars = torch.stack([self.max_target, self.min_target, self.log_alpha.detach().exp()]).tolist()
        for name, value in zip(("charts/max_target", "charts/min_target", "losses/alpha"), scalars):
            self.writer.add_scalar(name, value, step)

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
    configure_runtime(matmul_precision="highest", allow_tf32=False)  # as the base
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

    agent = TD7Agent(state_dim, action_dim, env.spec.max_episode_steps, args, device, writer, f"runs/{run_name}")
    timer = PhaseTimer()

    def save(path):
        torch.save({"actor": agent.actor.state_dict(), "fixed_encoder": agent.fixed_encoder.state_dict(),
                    "encoder": agent.encoder.state_dict(), "critic": agent.critic.state_dict(), "circle": circle}, path)

    start_time = time.time()
    allow_train = False
    ep_return, ep_length, ep_start = 0.0, 0, raw[circle[0]]
    life_return = 0.0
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
            agent.flush()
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

    if agent.tape:
        agent.tape.close()
    env.close()
    for eval_env in eval_envs:
        eval_env.close()
    writer.close()

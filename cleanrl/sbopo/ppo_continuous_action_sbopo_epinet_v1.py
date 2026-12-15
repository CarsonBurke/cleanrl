# SB-OPO Epinet v1. Fit an odd nonlinear perturbation of the twin TD(0)
# critic using a frozen random prior and replay-stable wild TD residuals.
# Evaluate one exploit policy under every index. Paired actor updates keep
# its gradient intact while learning episode-coherent exploratory actions.
# Hypothesis: sampling only the centered residual preserves fast exploitation.
import os
import random
import time
from contextlib import ExitStack
from copy import deepcopy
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
    # critic (posterior mean): on-policy TD(0) twin Q over SALE features
    zs_dim: int = 256
    hidden_dim: int = 256
    critic_lr: float = 3e-4
    encoder_lr: float = 3e-4
    critic_batch_size: int = 256
    target_block: int = 16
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

    belief_window: int = 8
    zeta_dim: int = 16
    epinet_updates: int = 128
    epinet_batch_size: int = 512
    epinet_lr: float = 1e-3
    prior_scale: float = 1.0
    bootstrap: bool = True
    bonus: bool = True
    thompson_behavior: bool = True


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


class OddHead(nn.Module):
    """Antisymmetrize MLP(x,z) dot z, sharing the feature projection."""

    def __init__(self, features, dim, width=64):
        super().__init__()
        self.x = nn.Linear(features, width)
        self.z = nn.Linear(dim, width, bias=False)
        self.out = nn.Linear(width, dim, bias=False)

    def forward(self, x, z):
        h, u = self.x(x), self.z(z)
        even = 0.5 * (F.relu(h + u) + F.relu(h - u))
        return (self.out(even) * z).sum(-1)


class Epinet(nn.Module):
    def __init__(self, obs_dim, action_dim, args):
        super().__init__()
        inputs = obs_dim + action_dim
        self.prior = OddHead(inputs, args.zeta_dim).requires_grad_(False)
        self.learned = OddHead(inputs + args.zs_dim, args.zeta_dim)
        nn.init.zeros_(self.learned.out.weight)
        self.scale = args.prior_scale

    def forward(self, raw_obs, action, zsa, z):
        # Fixed coordinates keep the prior invariant as replay normalization evolves.
        x = torch.cat((raw_obs.asinh(), action), 1)
        features = torch.cat((x, zsa), 1)
        return self.learned(features, z) + self.scale * self.prior(x, z)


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
        self.epinet = Epinet(obs_dim, action_dim, args)
        self.epinet_target = deepcopy(self.epinet).requires_grad_(False)
        self.bonus = args.bonus
        self.bootstrap = args.bootstrap
        self.fixed_encoder.load_state_dict(self.encoder.state_dict())
        self.refresh_targets()

    def q_values(self, obs, action, target=False):
        encoder = self.fixed_encoder_target if target else self.fixed_encoder
        critic = self.critic_target if target else self.critic
        zs = encoder.zs(obs)
        return critic(obs, action, encoder.zsa(zs, action), zs)

    @torch.no_grad()
    def refresh_targets(self):
        for destination, source in ((self.epinet_target, self.epinet),
                                    (self.critic_target, self.critic),
                                    (self.fixed_encoder_target, self.fixed_encoder),
                                    (self.fixed_encoder, self.encoder)):
            torch._foreach_copy_(list(destination.parameters()), list(source.parameters()))


def epinet_loss(agent, obs, raw, action, next_obs, raw_next, next_action, reward, discount, context, z):
    # The same detached predictor and feature snapshot evaluate both ends.
    # The row-specific random sign is fixed for a given function over replay.
    with torch.no_grad():
        encoder = agent.fixed_encoder_target
        zs, ns = encoder.zs(obs), encoder.zs(next_obs)
        zsa, nsa = encoder.zsa(zs, action), encoder.zsa(ns, next_action)
        continuation = agent.epinet_target(raw_next, next_action, nsa, z)
        label = discount * continuation
        if agent.bootstrap:
            q = agent.critic_target(obs, action, zsa, zs).mean(1)
            successor = agent.critic_target(next_obs, next_action, nsa, ns).amin(1)
            td = reward + discount * successor - q
            label = label + torch.sign((context * z).sum(1)) * td
    return F.mse_loss(agent.epinet(raw, action, zsa, z), label)


def actor_loss(agent, obs, raw_obs, zeta):
    rows = len(obs)
    states = obs.repeat(2, 1)
    actions = agent.actor(states, torch.cat((torch.zeros_like(zeta), zeta)))
    encoder = agent.fixed_encoder_target
    zs = encoder.zs(obs).repeat(2, 1)
    zsa = encoder.zsa(zs, actions)
    q = agent.critic_target(states, actions, zsa, zs).mean(1)
    # Keep dQ/da through both the frozen encoder and the action inputs.
    spread = agent.epinet_target(raw_obs, actions[rows:], zsa[rows:], zeta)
    loss = -q.mean() - 0.5 * float(agent.bonus) * spread.mean()
    return loss, q[:rows].mean(), spread.std(), (actions[rows:] - actions[:rows]).abs().mean()


@torch.no_grad()
def diagnostics(agent, obs, raw, z):
    encoder = agent.fixed_encoder_target
    a = agent.actor(obs, z)
    base = agent.actor(obs, torch.zeros_like(z))
    zs = encoder.zs(obs)
    def scores(action):
        zsa = encoder.zsa(zs, action)
        return (agent.critic_target(obs, action, zsa, zs).mean(1),
                agent.epinet_target(raw, action, zsa, z))
    qa, ea = scores(a)
    qb, eb = scores(base)
    return {"belief/exploit_cost": (qb - qa).mean().item(),
            "belief/gap_rms": (ea - eb).square().mean().sqrt().item(),
            "belief/own_gain": (qa - qb + ea - eb).mean().item()}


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


def capture_updates(args, agent, data, filled_rows, metrics):
    device = metrics.device
    encoder_opt = torch.optim.Adam(agent.encoder.parameters(), lr=args.encoder_lr, fused=True)
    critic_opt = torch.optim.Adam(agent.critic.parameters(), lr=args.critic_lr, fused=True)
    epi_opt = torch.optim.Adam(agent.epinet.learned.parameters(), lr=args.epinet_lr, fused=True)
    actor_opt = torch.optim.Adam(agent.actor.parameters(), lr=args.actor_lr, fused=True)
    block = FrozenTargets(args, data)

    def critic_step():
        encoder_opt.zero_grad(set_to_none=False)
        critic_opt.zero_grad(set_to_none=False)
        enc, loss, q = block.loss(agent, data)
        (enc + loss).backward()
        encoder_opt.step()
        critic_opt.step()
        with torch.no_grad():
            metrics[:3].add_(torch.stack((enc, loss, q)))

    def epinet_step():
        i = (torch.rand(args.epinet_batch_size, device=device) * filled_rows).long()
        z = torch.randn(args.epinet_batch_size, args.zeta_dim, device=device)
        epi_opt.zero_grad(set_to_none=False)
        loss = epinet_loss(agent, data["obs"][i], data["raw_obs"][i], data["action"][i],
                           data["next_obs"][i], data["raw_next"][i], data["next_action"][i],
                           data["reward"][i], data["discount"][i], data["context"][i], z)
        loss.backward()
        epi_opt.step()
        with torch.no_grad():
            metrics[7].add_(loss)

    def actor_step():
        i = (torch.rand(args.actor_batch_size, device=device) * filled_rows).long()
        z = torch.randn(args.actor_batch_size, args.zeta_dim, device=device)
        actor_opt.zero_grad(set_to_none=False)
        loss, q, spread, dist = actor_loss(agent, data["obs"][i], data["raw_obs"][i], z)
        loss.backward()
        actor_opt.step()
        with torch.no_grad():
            metrics[3:7].add_(torch.stack((q, spread, dist, loss)))

    opts = [encoder_opt, critic_opt, epi_opt, actor_opt]
    graphs = capture_steps([lambda: block.prepare(agent, data, filled_rows), critic_step, epinet_step, actor_step],
                           optimizers=opts, state_tensors=[metrics, block.cursor, block.index, block.target, block.embedding])
    return graphs, opts, block


def main():
    args = tyro.cli(Args)
    assert torch.cuda.is_available(), "CUDA is required"
    if min(args.target_block, args.target_refresh, args.critic_updates, args.epinet_updates,
           args.actor_updates, args.belief_window, args.zeta_dim) < 1 or (
           args.target_refresh % args.target_block or args.critic_updates % args.target_refresh):
        raise ValueError("require whole target blocks and refresh periods with positive update counts")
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
    # Static rollout tensors: overwritten in place each rollout, read by the captured steps.
    f32 = dict(device=device, dtype=torch.float32)
    # Rows are K window slots of one rollout each; slot k holds rows [k * batch, (k + 1) * batch).
    rows = args.belief_window * batch
    data = {name: torch.zeros(rows, width, **f32) for name, width in (
        ("obs", obs_dim), ("next_obs", obs_dim), ("raw_obs", obs_dim), ("raw_next", obs_dim),
        ("context", args.zeta_dim), ("action", action_dim), ("next_action", action_dim))}
    data.update(reward=torch.zeros(rows, **f32), discount=torch.zeros(rows, **f32))
    slots = {name: tensor.view(args.belief_window, batch, *tensor.shape[1:]) for name, tensor in data.items()}
    filled_rows = torch.zeros((), **f32)  # slots fill 0, 1, ... so the filled rows are a prefix
    metrics = torch.zeros(8, **f32)  # encoder, critic, q | actor q, bonus std, explore, actor loss, epinet

    graphs, optimizers, block = capture_updates(args, agent, data, filled_rows, metrics)
    prepare, critic_graph, epi_graph, actor_graph = graphs
    replay_window = ReplayWindow()
    zero_zeta = torch.zeros(batch, args.zeta_dim, **f32)
    diagnostic_z = torch.randn(batch, args.zeta_dim, **f32)

    host_actor = make_host_mirror(agent.actor.net, args.num_envs)
    joint = np.zeros((args.num_envs, obs_dim + args.zeta_dim), dtype=np.float32)
    zeta_rng = np.random.default_rng(args.seed + 17)
    zeta = zeta_rng.standard_normal((args.num_envs, args.zeta_dim)).astype(np.float32) \
        if args.thompson_behavior else \
        np.zeros((args.num_envs, args.zeta_dim), dtype=np.float32)
    zeta[0] = 0.0  # env 0 always runs the posterior-mean (Bayes) policy

    @torch.no_grad()
    def reexpress(order, mean, scale):
        """Normalize every window slot with today's statistics and give it today's pi0 next action."""
        for k in order:
            slots["obs"][k].copy_(((slots["raw_obs"][k] - mean) / scale).clamp(-10.0, 10.0))
            slots["next_obs"][k].copy_(((slots["raw_next"][k] - mean) / scale).clamp(-10.0, 10.0))
            slots["next_action"][k].copy_(agent.actor(slots["next_obs"][k], zero_zeta))

    def act(observations):
        joint[:, :obs_dim] = observations
        joint[:, obs_dim:] = zeta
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
            warm_rng = np.random.default_rng(args.seed + 29)

            def warmup_action(obs):
                return warm_rng.uniform(-action_high, action_high, (len(obs), action_dim)).astype(np.float32)

            warm = run_phase_warmup(envs, obs_norm=obs_norm, act_fn=warmup_action,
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
                    if args.thompson_behavior and done.any():  # Thompson: a fresh posterior sample per episode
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

            with timer.span("data"), torch.no_grad():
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
                slots["context"][slot].normal_()

            with timer.span("critic"):
                metrics.zero_()
                for step in range(args.critic_updates):
                    if step % args.target_block == 0:
                        replay_window.replay(prepare)
                    replay_window.replay(critic_graph)
                    if (step + 1) % args.target_refresh == 0:
                        agent.refresh_targets()
            with timer.span("epinet"), torch.no_grad():
                for _ in range(args.epinet_updates):
                    replay_window.replay(epi_graph)
                torch._foreach_copy_(list(agent.epinet_target.learned.parameters()),
                                     list(agent.epinet.learned.parameters()))
            with timer.span("actor"):
                for _ in range(args.actor_updates):
                    replay_window.replay(actor_graph)
                values = metrics.tolist()
                belief_stats = diagnostics(agent, slots["obs"][slot], raw_o, diagnostic_z)
                belief_stats["losses/epinet"] = values[7] / args.epinet_updates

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
            totals["update"] = totals["critic"] + totals["epinet"] + totals["actor"]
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

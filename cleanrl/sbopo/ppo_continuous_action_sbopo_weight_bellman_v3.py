# Weight Bellman v3. Keep v2's TD-centered readout uncertainty. Test the
# actor's twin reduction separately from conditioning width. The compact
# code uses the symmetric square root of the centered draw Gram matrix,
# padded to 16 inputs. This preserves within-bank inner products and the
# capacity of the first linear layer on that bank. Orientation relative to
# previous banks is lost. Both reductions keep clipped double TD targets.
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
from cleanrl.shared.rlsvi_sparse import SolveStats, solve_draws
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
    """compile the critic, capture the actor eagerly. Both training steps use GPU graphs"""

    # Twin TD representation learner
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

    draws: int = 8
    sample_weights: bool = True
    """Disable posterior sampling for the TD point-estimate control."""
    prior_scale: float = 1.0
    """Readout prior standard deviation times sqrt(hidden_dim)."""
    fit_chunk: int = 8192
    compact: bool = True
    """Use a 16-dimensional Gram representation of at most 16 draws."""
    actor_average: bool = True
    """Ascend the twin mean. Disable to use the twin minimum as in v2."""

    mean_behavior: bool = False
    """Collect with zero conditioning after first rollout, keeping all weight samples in training."""
    audit_every: int = 4
    """Every N rollouts, evaluate paired actions on copies of fresh HalfCheetah states. Zero disables."""
    actor_hidden: int = 256
    actor_lr: float = 1e-4
    actor_batch_size: int = 2048
    actor_updates: int = 256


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
    """Each branch exposes the features of its own linear readout."""

    def __init__(self, state_dim, action_dim, zs_dim, hdim):
        super().__init__()
        self.q01, self.q02 = nn.Linear(state_dim + action_dim, hdim), nn.Linear(state_dim + action_dim, hdim)
        self.q1, self.q4 = nn.Linear(2 * zs_dim + hdim, hdim), nn.Linear(2 * zs_dim + hdim, hdim)
        self.q2, self.q5 = nn.Linear(hdim, hdim), nn.Linear(hdim, hdim)
        self.q3, self.q6 = nn.Linear(hdim, 1), nn.Linear(hdim, 1)

    def features(self, state, action, zsa, zs):
        sa, emb = torch.cat((state, action), 1), torch.cat((zsa, zs), 1)
        h1 = F.elu(self.q2(F.elu(self.q1(torch.cat((avg_l1_norm(self.q01(sa)), emb), 1)))))
        h2 = F.elu(self.q5(F.elu(self.q4(torch.cat((avg_l1_norm(self.q02(sa)), emb), 1)))))
        return h1, h2

    def forward(self, state, action, zsa, zs):
        h1, h2 = self.features(state, action, zsa, zs)
        return torch.cat((self.q3(h1), self.q6(h2)), 1)


def mlp(inputs, hidden, outputs):
    return nn.Sequential(nn.Linear(inputs, hidden), nn.SiLU(), nn.Linear(hidden, hidden), nn.SiLU(),
                         nn.Linear(hidden, outputs))


class Actor(nn.Module):
    """Condition on the centered weights of both readouts."""

    def __init__(self, obs_dim, code_dim, action_dim, hidden):
        super().__init__()
        self.net = mlp(obs_dim + code_dim, hidden, action_dim)

    def forward(self, obs, code):
        return torch.tanh(self.net(torch.cat([obs, code], -1)))


def compact_codes(centered):
    if len(centered) > 16:
        raise ValueError("compact conditioning supports at most 16 draws")
    matrix = centered.double()
    eigenvalues, vectors = torch.linalg.eigh(matrix @ matrix.T)
    root = (vectors * eigenvalues.clamp_min(0).sqrt()) @ vectors.T
    return F.pad(root.to(centered.dtype), (0, 16 - len(centered)))


class Agent(nn.Module):
    def __init__(self, obs_dim, action_dim, args):
        super().__init__()
        self.compact = args.compact
        self.actor_average = args.actor_average
        width = 16 if args.compact else 2 * args.hidden_dim + 1
        self.actor = Actor(obs_dim, width, action_dim, args.actor_hidden)
        self.critic = Critic(obs_dim, action_dim, args.zs_dim, args.hidden_dim)
        self.encoder = Encoder(obs_dim, action_dim, args.zs_dim, args.hidden_dim)
        self.tau = args.prior_scale / math.sqrt(args.hidden_dim)
        # Match expected prior input energy to standardized state input energy.
        self.code_scale = math.sqrt(obs_dim / (2 * args.hidden_dim + 1)) / self.tau
        self.register_buffer("weights", torch.zeros(args.draws, 2, args.hidden_dim + 1))
        self.register_buffer("codes", torch.zeros(args.draws, width))
        # TD7 staging: critic inputs come from fixed_encoder, targets from the *_target copies.
        self.critic_target = Critic(obs_dim, action_dim, args.zs_dim, args.hidden_dim)
        self.fixed_encoder = Encoder(obs_dim, action_dim, args.zs_dim, args.hidden_dim)
        self.fixed_encoder_target = Encoder(obs_dim, action_dim, args.zs_dim, args.hidden_dim)
        for module in (self.critic_target, self.fixed_encoder, self.fixed_encoder_target):
            module.requires_grad_(False)
        self.refresh_targets()

    def readout(self):
        layers = (self.critic_target.q3, self.critic_target.q6)
        return torch.stack([torch.cat((layer.weight[0], layer.bias)) for layer in layers])

    def phi(self, obs, action):
        enc = self.fixed_encoder_target
        zs = enc.zs(obs)
        h = self.critic_target.features(obs, action, enc.zsa(zs, action), zs)
        return F.pad(torch.stack(h, 1), (0, 1), value=1.0)

    @torch.no_grad()
    def install(self, weights):
        self.weights.copy_(weights)
        # A common bias cancels, but the difference can switch the minimizing twin.
        slopes = self.weights[..., :-1].flatten(1)
        delta = (self.weights[:, 0, -1:] - self.weights[:, 1, -1:]) / math.sqrt(2)
        features = torch.cat((slopes, delta), 1)
        centered = (features - features.mean(0)) * self.code_scale
        self.codes.copy_(compact_codes(centered) if self.compact else centered)

    def actor_value(self, twins):
        return twins.mean(-1) if self.actor_average else twins.min(-1).values

    def q_values(self, obs, action, target=False):
        encoder = self.fixed_encoder_target if target else self.fixed_encoder
        zs = encoder.zs(obs)
        return (self.critic_target if target else self.critic)(obs, action, encoder.zsa(zs, action), zs)

    @torch.no_grad()
    def refresh_targets(self):
        for destination, source in ((self.critic_target, self.critic),
                                    (self.fixed_encoder_target, self.fixed_encoder),
                                    (self.fixed_encoder, self.encoder)):
            torch._foreach_copy_(list(destination.parameters()), list(source.parameters()))


def critic_loss(agent, obs, action, next_obs, reward, discount, draw):
    """TD fit for the shared hidden layers and noise scale."""
    with torch.no_grad():
        next_zs = agent.encoder.zs(next_obs)
        policy = agent.actor(next_obs, agent.codes[draw])
        target = reward + discount * agent.q_values(next_obs, policy, target=True).min(1).values
    encoder_loss = F.mse_loss(agent.encoder.zsa(agent.encoder.zs(obs), action), next_zs)
    q = agent.q_values(obs, action)
    loss = (q - target[:, None]).square().mean()
    return encoder_loss, loss, q.detach().mean(), loss.detach()


def actor_loss(agent, obs, draw):
    action = agent.actor(obs, agent.codes[draw])
    q = (agent.phi(obs, action) * agent.weights[draw]).sum(-1)
    return -agent.actor_value(q).mean()


def design(current, successor, discount):
    return current.double() - discount.double()[None, :, None, None] * successor.double()


@torch.no_grad()
def fit_weights(agent, data, prior, sigma, chunk, sample):
    """Accumulate FP64 sufficient statistics once per row, independent of replay count."""
    k, twins, width = prior.shape
    center = agent.readout().double().expand(k, -1, -1)
    stats = SolveStats()
    if not sample:
        return center, stats
    gram = prior.new_zeros(k, twins, width, width, dtype=torch.float64)
    rhs = gram.new_zeros(k, twins, width)
    for start in range(0, len(data["reward"]), chunk):
        part = slice(start, start + chunk)
        nxt = data["next_obs"][part]
        current = agent.phi(data["obs"][part], data["action"][part])
        repeated = nxt.repeat(k, 1)
        actions = agent.actor(repeated, agent.codes.repeat_interleave(len(nxt), 0))
        successor = agent.phi(repeated, actions).view(k, len(nxt), twins, width)
        d = design(current, successor, data["discount"][part]).transpose(1, 2).contiguous()
        y = sigma * data["noise"][part].double().permute(1, 2, 0).unsqueeze(-1)
        gram.add_(d.mT @ d)
        rhs.add_((d.mT @ y).squeeze(-1))
    # The checked solver reconstructs the upper triangle from lower storage.
    fitted, _ = solve_draws(gram.tril_().flatten(0, 1), rhs.flatten(0, 1), prior.flatten(0, 1),
                            (sigma / agent.tau) ** 2, stats=stats)
    return center + fitted.view(k, twins, width), stats


@torch.no_grad()
def disagreement(agent, obs):
    k = len(agent.codes)
    repeated = obs.repeat(k, 1)
    actions = agent.actor(repeated, agent.codes.repeat_interleave(len(obs), dim=0))
    scores = torch.einsum("ntd,ktd->nkt", agent.phi(repeated, actions), agent.weights)
    mean_action = actions.view(k, len(obs), -1).mean(0)
    center = agent.actor_value((agent.phi(obs, mean_action) * agent.readout()).sum(-1))
    twin_gap = (scores[..., 0] - scores[..., 1]).abs().mean()
    scores = agent.actor_value(scores).view(k, len(obs), k)
    return {
        "belief/twin_gap": twin_gap.item(),
        "belief/center_at_mean_action": center.mean().item(),
        "belief/weight_rms": (agent.weights - agent.readout()).square().mean().sqrt().item(),
        "belief/action_disagreement": actions.view(k, len(obs), -1).std(0, correction=0).mean().item(),
        "belief/q_disagreement": scores.std(2, correction=0).mean().item(),
        "belief/own_draw_gain": (scores.diagonal(dim1=0, dim2=2) - scores.mean(0)).mean().item(),
    }


def payoff_metrics(panel, gamma):
    """All comparisons include losses as well as wins. Report differences per initial state."""
    results = {}
    for name in ("first", "policy"):
        diff = panel[name]
        cumulative = np.cumsum(diff * gamma ** np.arange(diff.shape[1]), axis=1)
        for horizon in (1, 10, 50, 100, 448):
            results[f"{name}/gain_{horizon}"] = cumulative[:, horizon - 1].mean()
        results[f"{name}/raw_gain_448"] = diff.sum(1).mean()
        cost = cumulative[:, 9] < 0
        recovered = cost & (cumulative[:, -1] > 0)
        results[f"{name}/cost_rate"] = cost.mean()
        results[f"{name}/payback_rate"] = recovered.mean()
        results[f"{name}/reverse_rate"] = ((cumulative[:, 9] > 0) & (cumulative[:, -1] < 0)).mean()
    results["first/predicted_gain"] = panel["sample_q"].mean()
    results["first/center_gain"] = panel["center_q"].mean()
    return results


class PairedAudit:
    """Copy each live state three times. Compare sampled actions with the
    same actor at the draw center for one step or for the whole horizon.
    All branches run a frozen policy and never enter replay.
    """

    def __init__(self, agent, args, resources, backend):
        self.n = args.num_envs
        self.env = make_mujoco_vector_env(args.env_id, 3 * self.n, backend=backend, num_threads=args.env_threads)
        resources.callback(self.env.close)
        self.actor = make_host_mirror(agent.actor.net, 3 * self.n)

    @torch.no_grad()
    def evaluate_center(self, agent, mean, scale):
        """Same held-out initial states and decision rule in both collection arms."""
        state, _ = self.env.reset(seed=1_000_001)
        self.actor.refresh()
        joint = np.zeros((len(state), state.shape[1] + agent.codes.shape[1]), np.float32)
        mu, std = mean.cpu().numpy(), scale.cpu().numpy()
        returns = np.zeros(len(state), np.float64)
        for step in range(1000):
            joint[:, :state.shape[1]] = ((state - mu) / std).clip(-10, 10)
            state, reward, terminal, truncated, _ = self.env.step(np.tanh(self.actor(joint)))
            if terminal.any() or (step < 999 and truncated.any()):
                raise RuntimeError("Unexpected episode end during HalfCheetah evaluation")
            returns += reward
        return returns

    @torch.no_grad()
    def run(self, agent, live, raw, mean, scale, lanes):
        self.env.reset(seed=1)
        for i, wrapper in enumerate(self.env.envs):
            source = live.envs[i % self.n].unwrapped.data
            dest = wrapper.unwrapped
            dest.set_state(source.qpos.copy(), source.qvel.copy())
            dest.data.qacc_warmstart[:] = source.qacc_warmstart
            dest.data.time = source.time
        ids = torch.as_tensor(lanes, device=mean.device)
        x = torch.as_tensor(raw, device=mean.device, dtype=mean.dtype)
        obs = ((x - mean) / scale).clamp(-10, 10)
        code = agent.codes[ids]
        a = agent.actor(obs, code)
        b = agent.actor(obs, torch.zeros_like(code))
        left, right = agent.phi(obs, a), agent.phi(obs, b)

        def predicted_gap(weights):
            return (agent.actor_value((left * weights).sum(-1))
                    - agent.actor_value((right * weights).sum(-1))).cpu().numpy()

        self.actor.refresh()
        action = torch.cat((a, b, b)).cpu().numpy()
        joint = np.zeros((3 * self.n, obs.shape[1] + agent.codes.shape[1]), np.float32)
        joint[:2 * self.n, obs.shape[1]:] = np.tile(code.cpu().numpy(), (2, 1))
        mu, std = mean.cpu().numpy(), scale.cpu().numpy()
        rewards = np.empty((3, self.n, 448), np.float64)
        for step in range(448):
            state, reward, terminal, truncated, _ = self.env.step(action)
            if terminal.any() or truncated.any():
                raise RuntimeError("HalfCheetah branch ended inside the audit horizon")
            rewards[:, :, step] = reward.reshape(3, self.n)
            joint[:, :obs.shape[1]] = ((state - mu) / std).clip(-10, 10)
            action = np.tanh(self.actor(joint))
        return dict(first=rewards[0] - rewards[1], policy=rewards[0] - rewards[2],
                    sample_q=predicted_gap(agent.weights[ids]), center_q=predicted_gap(agent.readout()),
                    draw=lanes.copy(), action_distance=(a - b).abs().mean(1).cpu().numpy())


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
    assert args.critic_updates % args.target_refresh == 0, "actor reads targets refreshed at the end"
    configure_runtime(matmul_precision="highest", allow_tf32=False)
    if torch.version.hip:
        torch.backends.cuda.preferred_linalg_library("cusolver")
    assert args.draws > 0 and args.prior_scale > 0 and args.fit_chunk > 0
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
    samples = args.draws

    agent = Agent(obs_dim, action_dim, args).to(device)
    adam = dict(fused=True)
    encoder_optimizer = torch.optim.Adam(agent.encoder.parameters(), lr=args.encoder_lr, **adam)
    critic_optimizer = torch.optim.Adam(agent.critic.parameters(), lr=args.critic_lr, **adam)
    actor_optimizer = torch.optim.Adam(agent.actor.parameters(), lr=args.actor_lr, **adam)

    f32 = dict(device=device, dtype=torch.float32)
    rows = args.window * batch  # slot j holds rows [j * batch, (j + 1) * batch)
    data = {name: torch.zeros(rows, width, **f32) for name, width in (
        ("obs", obs_dim), ("next_obs", obs_dim), ("raw_obs", obs_dim), ("raw_next", obs_dim),
        ("action", action_dim))}
    data["noise"] = torch.zeros(rows, samples, 2, **f32)
    data.update(reward=torch.zeros(rows, **f32), discount=torch.zeros(rows, **f32))
    slots = {name: tensor.view(args.window, batch, *tensor.shape[1:]) for name, tensor in data.items()}
    filled_rows = torch.zeros((), **f32)
    prior = torch.randn_like(agent.weights) * agent.tau
    # Matched prior warmup and initial rollout in both conditions.
    agent.install(prior)
    codes_host = agent.codes.cpu().numpy()
    draw_rng = np.random.default_rng(args.seed + 101)
    lanes = draw_rng.integers(samples, size=args.num_envs)
    metrics = torch.zeros(5, **f32)

    maybe_compile = ((lambda fn: torch.compile(fn, fullgraph=True, dynamic=False, options={"triton.cudagraphs": False}))
                     if args.compile else (lambda fn: fn))
    compiled_critic_loss = maybe_compile(critic_loss)

    def critic_step():
        index = (torch.rand(args.critic_batch_size, device=device) * filled_rows).long()
        draw = torch.randint(samples, index.shape, device=device)
        encoder_optimizer.zero_grad(set_to_none=False)
        critic_optimizer.zero_grad(set_to_none=False)
        encoder_loss, loss, q, td = compiled_critic_loss(
            agent, data["obs"][index], data["action"][index], data["next_obs"][index], data["reward"][index],
            data["discount"][index], draw)
        (encoder_loss + loss).backward()
        encoder_optimizer.step()
        critic_optimizer.step()
        with torch.no_grad():
            metrics[:4].add_(torch.stack([encoder_loss.detach(), loss.detach(), q, td]))

    def actor_step():
        index = (torch.rand(args.actor_batch_size, device=device) * filled_rows).long()
        sample = torch.randint(samples, index.shape, device=device)
        actor_optimizer.zero_grad(set_to_none=False)
        loss = actor_loss(agent, data["obs"][index], sample)
        loss.backward(inputs=list(agent.actor.parameters()))
        actor_optimizer.step()
        with torch.no_grad():
            metrics[4].add_(loss)

    replay_window = ReplayWindow()
    critic_graph, actor_graph = capture_steps(
        [critic_step, actor_step],
        optimizers=[encoder_optimizer, critic_optimizer, actor_optimizer],
        state_tensors=[metrics])

    actor_host = make_host_mirror(agent.actor.net, args.num_envs)
    joint = np.zeros((args.num_envs, obs_dim + agent.codes.shape[1]), dtype=np.float32)
    paired = (PairedAudit(agent, args, resources, backend) if args.audit_every > 0 and args.sample_weights
              and args.draws > 1 and args.env_id == "HalfCheetah-v4" else None)

    @torch.no_grad()
    def reexpress(order, mean, scale):
        for k in order:
            slots["obs"][k].copy_(((slots["raw_obs"][k] - mean) / scale).clamp(-10.0, 10.0))
            slots["next_obs"][k].copy_(((slots["raw_next"][k] - mean) / scale).clamp(-10.0, 10.0))

    def act(observations):
        joint[:, :obs_dim] = observations
        joint[:, obs_dim:] = codes_host[lanes]
        action = np.tanh(actor_host(joint))
        if not np.isfinite(action).all():
            raise FloatingPointError("actor produced nonfinite actions")
        return action.astype(np.float32)

    def redraw(done):
        ended = np.flatnonzero(done)
        if ended.size:
            lanes[ended] = draw_rng.integers(samples, size=ended.size)

    transfer = RolloutTransfer(args.num_steps, args.num_envs, obs_shape, device,
                               fields={"raw_obs": obs_shape, "raw_next": obs_shape, "action": (action_dim,)})
    resources.callback(transfer.close)
    obs_norm = TrackingObsNorm(args.num_envs, obs_shape)
    timer = PhaseTimer()
    start_time = time.perf_counter()
    suppress = np.zeros(args.num_envs, dtype=bool)
    try:
        actor_host.refresh()
        if horizon:
            warm = run_phase_warmup(envs, obs_norm=obs_norm, act_fn=lambda obs: act(obs) * action_high,
                                    horizon=horizon, phase_offsets=compute_phase_offsets(args.num_envs, horizon, args.seed),
                                    seed=args.seed)
            next_obs_np, global_step, suppress = warm.next_obs, warm.transitions, warm.suppress_mask
        else:
            next_obs_np, global_step = obs_norm.normalize(envs.reset(seed=args.seed)[0]), 0
        interval_start, interval_step = time.perf_counter(), global_step

        for iteration in range(1, num_iterations + 1):
            actor_host.refresh()
            codes_host = agent.codes.cpu().numpy()
            audit = {}
            if paired is not None and iteration > 1 and (iteration - 1) % args.audit_every == 0:
                with timer.span("paired"):
                    panel = paired.run(agent, envs, obs_norm.raw, mean, scale, lanes)
                    np.savez(f"runs/{run_name}/payoff_{global_step}.npz", **panel)
                    audit = payoff_metrics(panel, args.gamma)
                    if (iteration - 1) % (4 * args.audit_every) == 0:
                        evaluation = paired.evaluate_center(agent, mean, scale)
                        np.save(f"runs/{run_name}/center_{global_step}.npy", evaluation)
                        audit["audit/heldout_center_return"] = evaluation.mean()
            if args.mean_behavior and iteration > 1:
                codes_host.fill(0.0)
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
                    redraw(np.logical_or(terminated, truncated))
                global_step += args.num_envs
                for index, info in enumerate(infos.get("final_info", ())):
                    if info and "episode" in info:
                        if suppress[index]:
                            suppress[index] = False
                            continue
                        writer.add_scalar("charts/episodic_return", float(info["episode"]["r"]), global_step)
                        writer.add_scalar("charts/episodic_length", float(info["episode"]["l"]), global_step)

            with timer.span("data"), torch.no_grad():
                rollout = transfer.upload()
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
                mean = torch.as_tensor(obs_norm.means[0], **f32)
                scale = torch.as_tensor(np.sqrt(obs_norm.variances[0] + 1e-8), **f32)
                reexpress(order, mean, scale)

            if not args.sample_weights:
                agent.codes.zero_()
            with timer.span("critic"):
                metrics.zero_()
                for update in range(1, args.critic_updates + 1):
                    replay_window.replay(critic_graph)
                    if update % args.target_refresh == 0:
                        agent.refresh_targets()
                values = metrics[:4].tolist()

            with timer.span("posterior"):
                sigma = max(math.sqrt(values[3] / args.critic_updates), 1e-5)
                fitted, stats = fit_weights(agent, {k: v[:filled * batch] for k, v in data.items()},
                                            prior, sigma, args.fit_chunk, args.sample_weights)
                agent.install(fitted)

            with timer.span("actors"):
                for _ in range(args.actor_updates):
                    replay_window.replay(actor_graph)
                values += metrics[4:].tolist()

            scalars = {
                "losses/encoder_loss": values[0] / args.critic_updates,
                "losses/critic_loss": values[1] / args.critic_updates,
                "losses/q": values[2] / args.critic_updates,
                "losses/td_rms": math.sqrt(values[3] / args.critic_updates),
                "losses/actor_loss": values[4] / args.actor_updates,
                **audit, **stats.scalars(),
                **disagreement(agent, slots["obs"][slot, :1024]),
            }
            for name, value in scalars.items():
                writer.add_scalar(name, value, global_step)
            elapsed = time.perf_counter() - interval_start
            writer.add_scalar("charts/SPS", int((global_step - interval_step) / elapsed), global_step)
            totals = {name: stats["total_s"] for name, stats in timer.summary().items()}
            totals["update"] = totals["critic"] + totals["actors"]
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

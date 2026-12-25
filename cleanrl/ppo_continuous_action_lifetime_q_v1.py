# Lifetime Q v1. One memory, one Bellman equation, one lifetime objective.
#
# The learner's state IS the fast-weight state S of Kimi Delta Attention. Its write
#   S' = (I - beta k k^T) Diag(alpha) S + beta k v^T
# is per-channel decay followed by one SGD step on 0.5 |v - S^T k|^2, so S learns online
# and the slow weights phi learn the learning rule. S is never cleared: an episode reset
# is an observed input flag, not a terminal. Each env is one uninterrupted lifetime.
#
#   max_phi J = E[sum_t gamma^t r_t] over the whole stream, gamma = 0.9999
#   a_t ~ pi(.|o_t, S_t),  S_{t+1} = U(S_t, o_t, a_t, r_t, reset)
# V(S, o) only estimates J, by V = E[r + gamma V'] with no cut at resets.
#
# On-policy V with GAE stands in for Q_life: averaged over a ~ pi it is the same fixed
# point, and the advantage r + gamma V' - V is Q - V, with no action maximisation bias.
# V = mu + sigma * net. Shifting V by mu is the constant reward baseline c = (1 - gamma) mu,
# exact in a stream that never ends. mu is solved per rollout for zero mean Bellman
# residual, because bootstrapping alone would correct the level by only ~6% per rollout.
#
# Gradient over an n-step window from a stored S_0 (S_0 constant, A detached):
#   sum_t gamma^t A_t grad log pi(a_t|o_t, S_t(phi)) + gamma^n grad V(S_n(phi), o_n)
# The second term is the pathwise effect of the writes on everything after the window,
# with the evaluating network frozen. V enters at the window end only: V(S_t) at an
# interior t already contains the later policy terms and V(S_n).
# Scale: weighting every step equally (PPO's dropped gamma^t) multiplies the term at
# time t by gamma^-t, so the V term's weight becomes 1. The mean over n steps and the
# advantage division by std(A) divide both terms, leaving grad V / (n std(A)).
# Approximations: this holds at ratio = 1. Clipping zeroes some policy terms but never
# the V term, so its relative weight grows with clipfrac, and it has no trust region.
#
# State handling: S_t is treated as part of the MDP state, so windows start from the
# S the agent actually had and learning-rule changes never rewrite the past. Gradients
# are truncated at --window steps.
#
# Hypothesis: when value survives resets, information gained now raises value now, so
# exploration and memory are reinforced by the ordinary advantage.
# Approximation: V does not model future slow-weight updates.
import math
import os
import time
from collections import deque
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
import tyro
from torch import nn
from torch.distributions import Beta
from torch.func import functional_call
from torch.utils.tensorboard import SummaryWriter

from cleanrl.shared.mujoco_env import make_mujoco_vector_env, make_rollout_step
from cleanrl.shared.ppo_loop import device_minibatches, explained_variance, gather_metrics, get_gae_fn
from cleanrl.shared.rollout_graph import RolloutStepGraph, graph_compile
from cleanrl.shared.rollout_transfer import RolloutTransfer
from cleanrl.shared.rollout_update import RolloutUpdate
from cleanrl.shared.runtime import configure_runtime
from cleanrl.shared.sampling import make_beta_sampler
from cleanrl.shared.staggered_envs import compute_phase_offsets, episode_horizon, run_phase_warmup
from cleanrl.shared.timing import PhaseTimer
from cleanrl.shared.vector_norm import VectorObsNorm


@dataclass
class Args:
    exp_name: str = os.path.basename(__file__)[: -len(".py")]
    env_id: str = "HalfCheetah-v4"
    seed: int = 1
    total_timesteps: int = 8_000_000
    num_envs: int = 16
    env_threads: int = 2
    num_steps: int = 1024
    window: int = 256
    """truncated-backprop length"""
    width: int = 128
    layers: int = 2
    heads: int = 8
    head_dim: int = 32
    gamma: float = 0.9999
    actor_lambda: float = 0.95
    critic_lambda: float = 0.999
    """slow value errors shrink by about (1-gamma)/(1-gamma*lambda) per rollout: 0.2% at 0.95, 9% at 0.999"""
    write_value_grad: bool = True
    """train writes on dV/dS at each window end"""
    learning_rate: float = 3e-4
    update_epochs: int = 5
    minibatch_windows: int = 8
    clip_coef: float = 0.2
    vf_coef: float = 0.5
    max_grad_norm: float = 0.5
    scale_rate: float = 0.1
    """step size of the running value scale"""
    calibration_rollouts: int = 30
    """rollouts between a value prediction and its comparison with realized return"""
    compile: bool = True
    compile_mode: str = "reduce-overhead"
    """accepted for the shared launch command; the manual CUDA graphs supersede it"""


def unit_lower_inverse(lower):
    """(I + strict_tril(lower))^-1 by block doubling; the size must be a power of two."""
    size = lower.shape[-1]
    inverse = torch.ones(*lower.shape[:-2], size, 1, 1, device=lower.device, dtype=lower.dtype)
    span = 1
    while span < size:
        blocks = size // (2 * span)
        starts = torch.arange(blocks, device=lower.device) * 2 * span
        offsets = torch.arange(span, device=lower.device)
        rows = (starts[:, None] + span + offsets)[:, :, None]
        cols = (starts[:, None] + offsets)[:, None, :]
        coupling = lower[..., rows, cols]
        first, second = inverse[..., 0::2, :, :], inverse[..., 1::2, :, :]
        corner = -second @ coupling @ first
        top = torch.cat((first, torch.zeros_like(first)), -1)
        inverse = torch.cat((top, torch.cat((corner, second), -1)), -2)
        span *= 2
    return inverse[..., 0, :, :]


def kda_step(q, k, v, beta, log_decay, state):
    """One write then read. q, k, log_decay: (B,H,K), v: (B,H,V), beta: (B,H), state: (B,H,K,V)."""
    state = state * log_decay.exp()[..., None]
    error = v - (k[..., None, :] @ state).squeeze(-2)
    state = state + (beta[..., None] * k)[..., None] * error[..., None, :]
    return (q[..., None, :] @ state).squeeze(-2), state


def kda_sequence(q, k, v, beta, log_decay, state, chunk=64):
    """Chunk-parallel KDA over (B,H,T,...): Kimi Linear (arXiv 2510.26692), eqs. for M, W, U
    and the chunk recurrence, following flash-linear-attention's naive_chunk_kda (MIT).

    Decays enter only as exp(c_i - c_j), i >= j, of per-channel log-decay sums within a chunk.
    The paper's Gamma * K and K / Gamma factors would overflow for a fast learned channel.
    """
    chunk = min(chunk, q.shape[2])
    q, k, v, beta, log_decay = (t.unflatten(2, (-1, chunk)) for t in (q, k, v, beta, log_decay))
    total = log_decay.cumsum(-2)
    causal = torch.ones(chunk, chunk, device=q.device, dtype=torch.bool).tril()[..., None]
    gap = (total[..., :, None, :] - total[..., None, :, :]).masked_fill(~causal, 0.0)
    keys = gap.exp() * k[..., None, :, :] * causal
    lower = beta[..., None] * (keys @ k[..., None]).squeeze(-1)
    solve = unit_lower_inverse(lower.tril(-1)) * beta[..., None, :]
    from_start = total.exp()
    w, u = solve @ (from_start * k), solve @ v
    read = (keys @ q[..., None]).squeeze(-1)
    outputs = []
    for i in range(q.shape[2]):
        writes = u[:, :, i] - w[:, :, i] @ state
        outputs.append((from_start[:, :, i] * q[:, :, i]) @ state + read[:, :, i] @ writes)
        state = from_start[:, :, i, -1, :, None] * state + keys[:, :, i, -1].mT @ writes
    return torch.cat(outputs, 2), state


class KimiDeltaLayer(nn.Module):
    """KDA: S = (I - beta k k^T) Diag(alpha) S + beta k v^T, o = S^T q, S is key x value.

    Normalization and gates follow the released Kimi Linear layer: L2-normalized q and k,
    low-rank per-channel decay, per-head RMSNorm on the read, low-rank sigmoid output gate.
    State is (S, conv lags); step and sequence forms share parameters.
    """

    lags = 3

    def __init__(self, width, heads, head_dim, min_half_life=20.0, max_half_life=40_000.0):
        super().__init__()
        self.heads, self.head_dim = heads, head_dim
        inner = heads * head_dim
        self.qkv = nn.Linear(width, 3 * inner, bias=False)
        # Depthwise causal convolution, initialised near identity. Seeing the previous
        # step lets one write bind (o, a) to the outcome it produced.
        kernel = torch.randn(3 * inner, 1, self.lags + 1) * 0.1
        kernel[..., -1] += 1.0
        self.conv = nn.Parameter(kernel)
        self.rate = nn.Linear(width, heads)
        self.forget = nn.Sequential(nn.Linear(width, head_dim, bias=False), nn.Linear(head_dim, inner))
        self.gate = nn.Sequential(nn.Linear(width, head_dim, bias=False), nn.Linear(head_dim, inner, bias=False))
        self.norm_scale = nn.Parameter(torch.ones(head_dim))
        self.out = nn.Linear(inner, width, bias=False)
        # Decay is -softplus(.) in log space, exact arbitrarily close to alpha = 1; the input
        # shifts it from a learned bias. Half-lives start log-uniform across all channels, each
        # head holding one contiguous band. This is initialization only: every rate is learned.
        # Later unit keys also erase S, by about beta / head_dim per step, so each head's write
        # rate starts matched to its band (the released layer has no bias here: beta ~ 0.5
        # would erase everything within a few hundred steps whatever alpha is).
        half_life = torch.logspace(math.log10(min_half_life), math.log10(max_half_life), inner)
        decay = math.log(2) / half_life
        beta = (head_dim * decay.view(heads, head_dim).log().mean(1).exp()).clamp(max=0.5)
        with torch.no_grad():
            self.rate.weight.mul_(0.1)
            self.forget[1].weight.mul_(0.1)
            self.rate.bias.copy_(torch.logit(beta))
            self.forget[1].bias.copy_(torch.log(torch.expm1(decay)))

    def initial_state(self, batch, device):
        return (
            torch.zeros(batch, self.heads, self.head_dim, self.head_dim, device=device),
            torch.zeros(batch, self.lags, 3 * self.heads * self.head_dim, device=device),
        )

    def half_life(self):
        """Per-channel half-life in steps at zero input modulation."""
        return math.log(2) / F.softplus(self.forget[1].bias)

    def _split(self, qkv):
        q, k, v = F.silu(qkv).unflatten(-1, (3, self.heads, self.head_dim)).unbind(-3)
        return F.normalize(q, dim=-1, eps=1e-6), F.normalize(k, dim=-1, eps=1e-6), v

    def _controls(self, x):
        return self.rate(x).sigmoid(), -F.softplus(self.forget(x)).unflatten(-1, (self.heads, self.head_dim))

    def _read(self, x, out):
        out = out * out.square().mean(-1, keepdim=True).add(1e-5).rsqrt() * self.norm_scale
        return self.out(out.flatten(-2) * self.gate(x).sigmoid())

    def step(self, x, state):
        memory, lagged = state
        frames = torch.cat((lagged, self.qkv(x)[:, None]), 1)
        out, memory = kda_step(*self._split((frames * self.conv[:, 0].T).sum(1)), *self._controls(x), memory)
        return self._read(x, out), (memory, frames[:, 1:])

    def sequence(self, x, state):
        memory, lagged = state
        frames = torch.cat((lagged, self.qkv(x)), 1)
        mixed = F.conv1d(frames.mT, self.conv, groups=self.conv.shape[0]).mT
        parts = (t.transpose(1, 2) for t in (*self._split(mixed), *self._controls(x)))
        out, memory = kda_sequence(*parts, memory)
        return self._read(x, out.transpose(1, 2)), (memory, frames[:, -self.lags :])


class Agent(nn.Module):
    """x_t = (o_t, a_{t-1}, r_{t-1}, reset_t). S absorbs x_t, then is read for pi and V.

    Any memory layer offering initial_state, step and sequence can replace KimiDeltaLayer.
    """

    def __init__(self, input_dim, act_dim, width=128, layers=2, heads=8, head_dim=32):
        super().__init__()
        self.embed = nn.Linear(input_dim, width)
        self.memories = nn.ModuleList(KimiDeltaLayer(width, heads, head_dim) for _ in range(layers))
        self.memory_norms = nn.ModuleList(nn.RMSNorm(width, eps=1e-5) for _ in range(layers))
        self.mlps = nn.ModuleList(
            nn.Sequential(nn.RMSNorm(width, eps=1e-5), nn.Linear(width, 2 * width), nn.SiLU(), nn.Linear(2 * width, width))
            for _ in range(layers)
        )
        self.norm = nn.RMSNorm(width, eps=1e-5)
        self.actor = nn.Linear(width, 2 * act_dim)
        self.critic = nn.Linear(width, 1)
        nn.init.orthogonal_(self.actor.weight, 0.01)
        nn.init.zeros_(self.actor.bias)
        nn.init.zeros_(self.critic.weight)
        nn.init.zeros_(self.critic.bias)
        self.register_buffer("value_mean", torch.zeros(()))
        self.register_buffer("value_scale", torch.ones(()))

    def initial_state(self, batch, device):
        return tuple(layer.initial_state(batch, device) for layer in self.memories)

    def forward(self, x, state, sequence):
        """Return (Beta logits, normalized value, next state); x is (B,T,D) or (B,D)."""
        h, following = self.embed(x), []
        for memory, norm, mlp, layer_state in zip(self.memories, self.memory_norms, self.mlps, state):
            out, layer_state = (memory.sequence if sequence else memory.step)(norm(h), layer_state)
            h = h + out
            h = h + mlp(h)
            following.append(layer_state)
        h = self.norm(h)
        return self.actor(h), self.critic(h).squeeze(-1), tuple(following)

    @torch.no_grad()
    def rescale_value(self, spread, rate):
        """Track the within-rollout spread of targets while leaving every raw V unchanged."""
        old = self.value_scale.clone()
        self.value_scale.lerp_(spread.clamp_min(1e-3), rate)
        self.critic.weight.mul_(old / self.value_scale)
        self.critic.bias.mul_(old / self.value_scale)


def lifetime_gae(gae, rewards, values, tail, gamma, lam):
    """GAE on the uninterrupted stream. The shared helper is given no boundaries at all,
    so value and trace both cross terminations and time limits into the post-reset state."""
    uncut = torch.zeros_like(rewards)
    return gae(rewards, values, uncut, uncut, uncut, tail, gamma, lam)


def value_level(rewards, values, tail, gamma):
    """Constant mu for which V = mu + values has zero mean Bellman residual on this rollout."""
    following = torch.cat((values[1:], tail[None]))
    return (rewards + gamma * following - values).mean() / (1 - gamma)


def beta_log_prob(logits, native):
    alpha, beta = (1.0 + F.softplus(logits)).chunk(2, -1)
    dist = Beta(alpha, beta, validate_args=False)
    return dist.log_prob(native).sum(-1), dist.entropy().sum(-1)


def write_value(agent, state, next_x):
    """V(S_L, o_L) with every evaluating parameter frozen: gradient reaches S_L only."""
    frozen = {name: p.detach() for name, p in agent.named_parameters()}
    return functional_call(agent, frozen, (next_x, state, False))[1]


def make_loss(agent, args):
    def ppo_loss(x, next_x, native, log_prob, advantage, target, write_scale, **stored):
        state = tuple((stored[f"memory{i}"], stored[f"lags{i}"]) for i in range(args.layers))
        logits, value, final_state = agent(x, state, True)
        new_log_prob, entropy = beta_log_prob(logits, native)
        log_ratio = new_log_prob - log_prob
        ratio = log_ratio.exp()
        policy_loss = -torch.minimum(
            advantage * ratio, advantage * ratio.clamp(1 - args.clip_coef, 1 + args.clip_coef)
        ).mean()
        value_loss = 0.5 * (value - target).square().mean()
        loss = policy_loss + args.vf_coef * value_loss
        write_loss = torch.zeros((), device=x.device)
        if args.write_value_grad:
            write_loss = -(write_scale * write_value(agent, final_state, next_x)).mean()
            loss = loss + write_loss
        with torch.no_grad():
            kl = (ratio - 1 - log_ratio).mean()
            clipped = ((ratio - 1).abs() > args.clip_coef).float().mean()
        return loss, torch.stack(
            [t.detach() for t in (policy_loss, value_loss, write_loss, entropy.mean(), kl, clipped)]
        )

    return ppo_loss


METRICS = ("policy_loss", "value_loss", "write_loss", "entropy", "approx_kl", "clipfrac")


def peek(agent, x, flat):
    """Step from the flat state (S, lags per layer) without committing the write."""
    logits, value, following = agent(x, tuple(zip(flat[::2], flat[1::2])), False)
    return logits, value, [t for layer in following for t in layer]


def make_step_graph(agent, flat, steps, input_dim, compiled=True):
    """One captured acting step that advances the persistent state ``flat`` in place.
    Capture advances the state too, so it is restored before returning."""
    step = lambda x, *state: peek(agent, x, state)  # noqa: E731
    step = graph_compile(step) if compiled else step

    def policy(x):
        logits, value, following = step(x, *flat)
        for target, source in zip(flat, following):
            target.copy_(source)
        return {"action": logits, "logits": logits, "value": value}

    saved = [t.clone() for t in flat]
    graph = RolloutStepGraph(policy, steps, flat[0].shape[0], (input_dim,), flat[0].device)
    for tensor, source in zip(flat, saved):
        tensor.copy_(source)
    return graph


def save_checkpoint(path, agent, flat, obs_norm, args, global_step):
    """Everything a frozen-weight evaluation needs, including every lifetime's S."""
    torch.save(
        {
            "agent": agent.state_dict(),
            "state": [t.cpu() for t in flat],
            "obs_mean": obs_norm.means.copy(),
            "obs_variance": obs_norm.variances.copy(),
            "obs_epsilon": obs_norm.epsilon,
            "args": vars(args),
            "global_step": global_step,
        },
        path,
    )


def as_windows(tensor, window):
    """(T, N, ...) -> (T/window * N, window, ...), ordered by window then env."""
    steps, envs = tensor.shape[:2]
    return tensor.reshape(steps // window, window, envs, *tensor.shape[2:]).transpose(1, 2).flatten(0, 1)


def encode_input(out, obs, action, reward, reset):
    """Pack x_t into a host row; rewards are symlog-compressed on a fixed scale."""
    obs_dim, act_dim = obs.shape[1], action.shape[1]
    out[:, :obs_dim] = obs
    out[:, obs_dim : obs_dim + act_dim] = 2.0 * action - 1.0
    out[:, -2] = np.sign(reward) * np.log1p(np.abs(reward))
    out[:, -1] = reset
    return out


class Calibration:
    """Compare V with the discounted return that followed, over a multi-rollout delay."""

    def __init__(self, delay, step_discount):
        self.entries, self.delay, self.discount = deque(), delay, step_discount
        self.pairs = deque(maxlen=delay)

    def update(self, start_value, segment_return, tail_value):
        """All (N,) host arrays for one rollout; returns metrics once the delay has elapsed."""
        self.entries.append((start_value, segment_return))
        if len(self.entries) < self.delay:
            return {}
        realized = sum(self.discount**i * ret for i, (_, ret) in enumerate(self.entries))
        realized = realized + self.discount**self.delay * tail_value
        predicted, _ = self.entries.popleft()
        self.pairs.append((predicted, realized))
        p, r = (np.concatenate(side) for side in zip(*self.pairs))
        # Within-time correlation: a rising return trend alone would look like skill.
        pc, rc = (np.concatenate([a - a.mean() for a in side]) for side in zip(*self.pairs))
        spread = math.sqrt(float((pc**2).sum() * (rc**2).sum()))
        return {
            "lifetime/predicted": float(predicted.mean()),
            "lifetime/realized": float(realized.mean()),
            "lifetime/inflation": float((p - r).mean()),
            "lifetime/across_env_corr": float((pc * rc).sum()) / spread if spread > 0 else 0.0,
        }


def main():
    args = tyro.cli(Args)
    if args.num_steps % args.window or args.window & (args.window - 1):
        raise ValueError("window must be a power of two dividing num_steps")
    windows = args.num_steps // args.window * args.num_envs
    if windows % args.minibatch_windows:
        raise ValueError("minibatch_windows must divide the number of windows")
    configure_runtime()
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    device = torch.device("cuda")
    steps, n = args.num_steps, args.num_envs

    envs = make_mujoco_vector_env(args.env_id, n, num_threads=args.env_threads)
    step_env = make_rollout_step(envs)
    obs_dim, act_dim = envs.single_observation_space.shape[0], envs.single_action_space.shape[0]
    input_dim = obs_dim + act_dim + 2
    agent = Agent(input_dim, act_dim, args.width, args.layers, args.heads, args.head_dim).to(device)
    optimizer = torch.optim.Adam(agent.parameters(), lr=args.learning_rate, eps=1e-5, fused=True)
    sampler = make_beta_sampler(n, act_dim, envs.single_action_space.low, envs.single_action_space.high)
    transfer = RolloutTransfer(steps, n, (obs_dim,), device, fields={"native": (act_dim,)})
    obs_norm = VectorObsNorm(n, (obs_dim,))
    gae = get_gae_fn(compiled=args.compile, mode="default")
    timer = PhaseTimer()

    live = agent.initial_state(n, device)
    flat_live = [t for layer in live for t in layer]

    step_graph = make_step_graph(agent, flat_live, steps, input_dim, args.compile)
    snapshots = [torch.empty(steps // args.window, *t.shape, device=device) for t in flat_live]

    run_name = f"{args.env_id}__{args.exp_name}__{args.seed}__{int(time.time())}"
    writer = SummaryWriter(f"runs/{run_name}")
    writer.add_text("hyperparameters", "|param|value|\n|-|-|\n" + "\n".join(f"|{k}|{v}|" for k, v in vars(args).items()))

    # Warmup only staggers episode ages: stochastic draws from the initial Beta(1+log 2, 1+log 2) policy.
    neutral = np.zeros((n, 2 * act_dim), dtype=np.float32)
    horizon = episode_horizon(args.env_id)
    warm = run_phase_warmup(
        envs, obs_norm=obs_norm, act_fn=lambda _: sampler(neutral, rng)[1], horizon=horizon,
        phase_offsets=compute_phase_offsets(n, horizon, args.seed), seed=args.seed,
    )
    global_step, suppress = warm.transitions, warm.suppress_mask
    x = encode_input(
        np.zeros((n, input_dim), dtype=np.float32), warm.next_obs, np.full((n, act_dim), 0.5), np.zeros(n), np.ones(n)
    )
    calibration = Calibration(args.calibration_rollouts, args.gamma**steps)
    discounts = args.gamma ** torch.arange(steps, device=device, dtype=torch.float32)[:, None]
    update = None
    start = previous = time.perf_counter()

    iterations = (args.total_timesteps - global_step) // (steps * n)
    for iteration in range(iterations):
        step_graph.reset()
        for step in range(steps):
            with timer.span("rollout", use_cuda=False):
                if step % args.window == 0:
                    for buffer, tensor in zip(snapshots, flat_live):
                        buffer[step // args.window].copy_(tensor)
                native, action = sampler(step_graph.step(x), rng)
            with timer.span("env", use_cuda=False):
                raw_obs, reward, terminated, truncated, infos = step_env(action)
            with timer.span("rollout", use_cuda=False):
                transfer.push(step, reward, terminated, truncated, native=native)
                obs, _ = obs_norm.normalize_step(raw_obs, terminated, truncated, infos)
                encode_input(x, obs, native, reward, np.logical_or(terminated, truncated))
            global_step += n
            for lane, info in enumerate(infos.get("final_info", ())):
                if info and "episode" in info:
                    if suppress[lane]:
                        suppress[lane] = False
                    else:
                        writer.add_scalar("charts/episodic_return", float(info["episode"]["r"]), global_step)
                        writer.add_scalar("charts/episodic_length", float(info["episode"]["l"]), global_step)

        with timer.span("update"), torch.no_grad():
            batch = transfer.upload()
            rewards, native_actions = batch.rewards, batch.fields["native"]
            inputs = step_graph.observations
            next_x = torch.as_tensor(x, device=device).clone()
            # V of the state after the rollout, evaluated without committing its write.
            tail = peek(agent, next_x, flat_live)[1]
            # Bellman equation in v = V - mu with rewards r - c, c = (1 - gamma) mu: exact and well conditioned.
            values, tail = step_graph.outputs["value"] * agent.value_scale, tail * agent.value_scale
            agent.value_mean.copy_(value_level(rewards, values, tail, args.gamma))
            centered = rewards - (1 - args.gamma) * agent.value_mean
            advantage = lifetime_gae(gae, centered, values, tail, args.gamma, args.actor_lambda)[0].clone()
            returns = lifetime_gae(gae, centered, values, tail, args.gamma, args.critic_lambda)[1].clone()
            agent.rescale_value(returns.std(), 1.0 if iteration == 0 else args.scale_rate)
            target = returns / agent.value_scale
            advantage_scale = advantage.std() + 1e-8
            log_prob, _ = beta_log_prob(step_graph.outputs["logits"], native_actions)
            follow_x = torch.cat((inputs[args.window :: args.window], next_x[None])).flatten(0, 1)
            fields = {
                "x": as_windows(inputs, args.window),
                "next_x": follow_x,
                "native": as_windows(native_actions, args.window),
                "log_prob": as_windows(log_prob, args.window),
                "advantage": as_windows((advantage - advantage.mean()) / advantage_scale, args.window),
                "target": as_windows(target, args.window),
                "write_scale": (agent.value_scale / (args.window * advantage_scale)).expand(windows),
            }
            for i in range(args.layers):
                fields[f"memory{i}"] = snapshots[2 * i].flatten(0, 1)
                fields[f"lags{i}"] = snapshots[2 * i + 1].flatten(0, 1)
            fields = {name: tensor.contiguous() for name, tensor in fields.items()}

        with timer.span("update"):
            if update is None:
                update = RolloutUpdate(
                    make_loss(agent, args), optimizer, fields, args.minibatch_windows,
                    modules=(agent,), clip_groups=(tuple(agent.parameters()),), max_grad_norm=args.max_grad_norm,
                )
            update.stage(**fields)
            totals, count = torch.zeros(len(METRICS) + 1, device=device), 0
            for _ in range(args.update_epochs):
                for indices in device_minibatches(windows, args.minibatch_windows, device):
                    metrics, grad_norms = update(indices)
                    totals += torch.cat((metrics, grad_norms))
                    count += 1

        with torch.no_grad():
            log = {f"losses/{name}": totals[i] / count for i, name in enumerate((*METRICS, "grad_norm"))}
            log["losses/explained_variance"] = explained_variance(values, returns)
            log["lifetime/reward_baseline"] = (1 - args.gamma) * agent.value_mean
            log["lifetime/value_scale"] = agent.value_scale
            log["lifetime/advantage_scale"] = advantage_scale
            log["lifetime/write_scale"] = fields["write_scale"][0]
            for i in range(args.layers):
                log[f"memory/norm_{i}"] = flat_live[2 * i].square().mean().sqrt()
                half_life = agent.memories[i].half_life()
                for name, q in (("min", 0.0), ("p25", 0.25), ("median", 0.5), ("p75", 0.75), ("max", 1.0)):
                    log[f"memory/half_life_{name}_{i}"] = half_life.quantile(q)
                log[f"memory/half_life_over_episode_{i}"] = (half_life > horizon).float().mean()
            # Did value move when a reset arrived? (reset_t marks the first post-reset step.)
            resets = inputs[1:, :, -1]
            log["lifetime/value_jump_at_reset"] = ((values[1:] - values[:-1]) * resets).sum() / resets.sum().clamp_min(1)
            host = torch.stack((values[0] + agent.value_mean, (discounts * rewards).sum(0), tail + agent.value_mean)).cpu().double().numpy()
        log = gather_metrics(log)
        if not all(math.isfinite(value) for name, value in log.items() if name != "losses/explained_variance"):
            raise RuntimeError(f"non-finite training metrics: {log}")
        log.update(calibration.update(*host))
        log.update({f"timing/{phase}_s": timing["total_s"] for phase, timing in timer.summary().items()})
        timer.reset()
        now = time.perf_counter()
        log["charts/SPS"] = global_step / (now - start)
        log["charts/interval_SPS"] = steps * n / (now - previous)
        previous = now
        for tag, value in log.items():
            writer.add_scalar(tag, value, global_step)
        if iteration + 1 in (iterations // 2, iterations):
            name = "final" if iteration + 1 == iterations else "middle"
            save_checkpoint(f"runs/{run_name}/{name}.pt", agent, flat_live, obs_norm, args, global_step)
        if iteration % 10 == 0:
            print(f"step={global_step} SPS={log['charts/SPS']:.0f} kl={log['losses/approx_kl']:.4f}", flush=True)

    transfer.close()
    envs.close()
    writer.close()


if __name__ == "__main__":
    main()

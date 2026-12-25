# Session belief v2. Several rollouts are one chain of attempts; weights are the prior,
# the KDA state S is the in-session posterior, and the weight update consolidates it.
#
# A session is M whole episodes per env with frozen weights. S starts blank and is carried
# through the resets inside the session. Then the weights train on the session and S is dropped.
#
#   belief: max log p(o_{t+1}, r_t, return-to-go_t, R_{j+1} | S_t, o_t, a_t)   first epoch only
#   action: max E[R_1 + ... + R_M]  under a KL penalty to the acting policy
#
# Credit, in raw reward units for both terms (t inside episode j, F_j = R_{j+1} + ... + R_M):
#   A_t     = A_ep_t + A_fut_t
#   A_ep    = GAE(gamma=0.99, lambda) inside the episode, bootstrapped at the time limit
#   A_fut   = sum_l lambda^l dW_{t+l},  dW_t = W(h_{t+1}) - W(h_t),  dW = 0 on the last step
# W(h) regresses the F_j that actually happened, minus its mean over the parallel streams.
# F_j is one number per episode, so W(h_t) = E[F_j | h_t] is a martingale in t and its
# increments say WHEN the outlook for later episodes changed. Paying F_j - mean to every
# action instead has the same expectation but puts hundreds of units of shared noise on
# each of them.
# New in v2: W is only paid for what it has shown it can predict. In v1 W trained for every
# epoch on 48 targets per update, memorized them, and issued credit 2-5x the within-episode
# credit with no skill on the next session. Now W trains in the first epoch only, and
#   A_fut <- c A_fut,  c = E[W F] / E[W^2] clipped to [0, 1],
# with both moments (stream-relative, at episode ends) scored on past sessions before W
# trained on them. c is the regression of truth on forecast: the least-squares shrinkage,
# measured rather than tuned, zero for a W without skill.
# Bias: (1) credit is only as good as W, and is near zero while W has no proven skill;
# (2) lambda < 1 trusts W; (3) the last step's residual F_j - W(h_T) is dropped, mean zero
# if W is calibrated; (4) gamma = 0.99 truncates within-episode effects, as in PPO.
# Apart from c, which is measured, there is no coefficient between the two terms.
#
# --no-carry is the M=1 control: S is cleared and the previous action and reward are
# blanked at every reset, and A_fut is left out. Everything else is identical, including
# the W and belief losses, the data per update and the number of optimizer steps.
#
# Episode starts are synchronized, not staggered: a session must begin at an episode start
# in every env. This needs fixed-length episodes (HalfCheetah), and is checked.
# Rewards stay raw (value heads carry the scale) so that A_ep and A_fut share units.
import math
import os
import time
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
import tyro
from torch import nn
from torch.distributions import Beta
from torch.utils.tensorboard import SummaryWriter

from cleanrl.ppo_continuous_action_lifetime_q_v1 import KimiDeltaLayer, encode_input, unit_lower_inverse
from cleanrl.shared.mujoco_env import make_mujoco_vector_env, make_rollout_step
from cleanrl.shared.ppo_loop import device_minibatches, explained_variance, gather_metrics, get_gae_fn
from cleanrl.shared.rollout_graph import RolloutStepGraph, graph_compile
from cleanrl.shared.rollout_transfer import RolloutTransfer
from cleanrl.shared.rollout_update import RolloutUpdate
from cleanrl.shared.runtime import configure_runtime
from cleanrl.shared.sampling import make_beta_sampler
from cleanrl.shared.staggered_envs import episode_horizon
from cleanrl.shared.timing import PhaseTimer
from cleanrl.shared.vector_norm import VectorObsNorm

CHUNK = 32


@dataclass
class Args:
    exp_name: str = os.path.basename(__file__)[: -len(".py")]
    env_id: str = "HalfCheetah-v4"
    seed: int = 1
    total_timesteps: int = 8_000_000
    num_envs: int = 16
    env_threads: int = 2
    episodes: int = 4
    """whole episodes per session and env (M)"""
    carry: bool = True
    """carry S across resets inside a session and credit later episodes; off is the M=1 control"""
    width: int = 128
    layers: int = 2
    heads: int = 8
    head_dim: int = 32
    gamma: float = 0.99
    gae_lambda: float = 0.95
    learning_rate: float = 3e-4
    update_epochs: int = 10
    minibatch_sessions: int = 2
    clip_coef: float = 0.2
    target_kl: float = 0.03
    """the KL penalty coefficient is adapted once per update toward this"""
    vf_coef: float = 0.5
    max_grad_norm: float = 0.5
    scale_rate: float = 0.1
    """step size of the running target scales"""
    snr_every: int = 10
    """updates between gradient signal-to-noise measurements"""
    compile: bool = True
    compile_mode: str = "reduce-overhead"
    """accepted for the shared launch command; the manual CUDA graphs supersede it"""


def kda_scan(q, k, v, beta, log_decay, state, chunk=CHUNK):
    """kda_sequence of lifetime_q_v1 without its loop over chunks.

    A chunk maps S to P S + Q. Those maps compose associatively, so every chunk's starting
    state comes from a log-depth prefix scan and all reads run in one batch.
    """
    q, k, v, beta, log_decay = (t.unflatten(2, (-1, chunk)) for t in (q, k, v, beta, log_decay))
    total = log_decay.cumsum(-2)
    causal = torch.ones(chunk, chunk, device=q.device, dtype=torch.bool).tril()[..., None]
    gap = (total[..., :, None, :] - total[..., None, :, :]).masked_fill(~causal, 0.0)
    keys = gap.exp() * k[..., None, :, :] * causal
    lower = beta[..., None] * (keys @ k[..., None]).squeeze(-1)
    solve = unit_lower_inverse(lower.tril(-1)) * beta[..., None, :]
    from_start = total.exp()
    w, u = solve @ (from_start * k), solve @ v
    last = keys[..., -1, :, :].mT
    p, r = torch.diag_embed(from_start[..., -1, :]) - last @ w, last @ u
    span, count = 1, p.shape[2]
    while span < count:
        head_p, tail_p = p[:, :, :span], p[:, :, span:]
        r = torch.cat((r[:, :, :span], tail_p @ r[:, :, :-span] + r[:, :, span:]), 2)
        p = torch.cat((head_p, tail_p @ p[:, :, :-span]), 2)
        span *= 2
    after = p @ state[:, :, None] + r
    before = torch.cat((state[:, :, None], after[:, :, :-1]), 2)
    writes = u - w @ before
    read = (keys @ q[..., None]).squeeze(-1)
    return ((from_start * q) @ before + read @ writes).flatten(2, 3), after[:, :, -1]


class ScanKimiDeltaLayer(KimiDeltaLayer):
    def sequence(self, x, state):
        memory, lagged = state
        frames = torch.cat((lagged, self.qkv(x)), 1)
        mixed = F.conv1d(frames.mT, self.conv, groups=self.conv.shape[0]).mT
        parts = (t.transpose(1, 2) for t in (*self._split(mixed), *self._controls(x)))
        out, memory = kda_scan(*parts, memory)
        return self._read(x, out.transpose(1, 2)), (memory, frames[:, -self.lags :])


class Agent(nn.Module):
    """x_t = (o_t, a_{t-1}, r_{t-1}, reset_t). S absorbs x_t, then every head reads it."""

    noise_floor = 1e-2
    """variance floor of the belief, in normalized target units: errors below 0.1 sd are not chased"""

    def __init__(self, obs_dim, act_dim, width=128, layers=2, heads=8, head_dim=32):
        super().__init__()
        self.embed = nn.Linear(obs_dim + act_dim + 2, width)
        self.memories = nn.ModuleList(ScanKimiDeltaLayer(width, heads, head_dim) for _ in range(layers))
        self.memory_norms = nn.ModuleList(nn.RMSNorm(width, eps=1e-5) for _ in range(layers))
        self.mlps = nn.ModuleList(
            nn.Sequential(nn.RMSNorm(width, eps=1e-5), nn.Linear(width, 2 * width), nn.SiLU(), nn.Linear(2 * width, width))
            for _ in range(layers)
        )
        self.norm = nn.RMSNorm(width, eps=1e-5)
        self.actor = nn.Linear(width, 2 * act_dim)
        self.critic = nn.Linear(width, 1)
        self.future = nn.Linear(width, 1)
        self.belief = nn.Sequential(nn.Linear(width + act_dim, 2 * width), nn.SiLU(), nn.Linear(2 * width, 2 * (obs_dim + 3)))
        nn.init.orthogonal_(self.actor.weight, 0.01)
        nn.init.zeros_(self.actor.bias)
        for head in (self.critic, self.future):
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)
        self.register_buffer("value_mean", torch.zeros(()))
        self.register_buffer("value_scale", torch.ones(()))
        self.register_buffer("future_scale", torch.ones(()))
        # Running E[W F] and E[W^2] of forecasts scored before training on their outcome.
        self.register_buffer("future_moments", torch.zeros(2))
        # reward, return-to-go, next episode's return
        self.register_buffer("outcome_mean", torch.zeros(3))
        self.register_buffer("outcome_scale", torch.ones(3))

    def initial_state(self, batch, device):
        return tuple(layer.initial_state(batch, device) for layer in self.memories)

    def trunk(self, x, state, sequence):
        h, following = self.embed(x), []
        for memory, norm, mlp, layer_state in zip(self.memories, self.memory_norms, self.mlps, state):
            out, layer_state = (memory.sequence if sequence else memory.step)(norm(h), layer_state)
            h = h + out
            h = h + mlp(h)
            following.append(layer_state)
        return self.norm(h), tuple(following)

    def heads_of(self, h):
        """Beta logits, normalized V, normalized W."""
        return self.actor(h), self.critic(h).squeeze(-1), self.future(h).squeeze(-1)

    def predict(self, h, native):
        """Gaussian mean and variance of the normalized outcome of taking ``native``."""
        mean, raw = self.belief(torch.cat((h, 2.0 * native - 1.0), -1)).chunk(2, -1)
        return mean, self.noise_floor + F.softplus(raw)

    @torch.no_grad()
    def rescale(self, values, futures, rate):
        """Move the value scales toward this session's, leaving raw V and W unchanged."""
        mean, scale = self.value_mean.clone(), self.value_scale.clone()
        self.value_mean.lerp_(values.mean(), rate)
        self.value_scale.lerp_(values.std().clamp_min(1e-3), rate)
        self.critic.weight.mul_(scale / self.value_scale)
        self.critic.bias.mul_(scale).add_(mean - self.value_mean).div_(self.value_scale)
        old = self.future_scale.clone()
        self.future_scale.lerp_(futures.std().clamp_min(1e-3), rate)
        self.future.weight.mul_(old / self.future_scale)
        self.future.bias.mul_(old / self.future_scale)


def forecast_gain(moments):
    """Least-squares shrinkage of W toward zero from out-of-sample moments (E[W F], E[W^2])."""
    return torch.where(moments[1] > 0, (moments[0] / moments[1].clamp_min(1e-12)).clamp(0.0, 1.0), 0.0)


def run_sequence(agent, x, state):
    """Trunk over (B,T,D), right-padded to whole chunks; padding is causal-safe and discarded."""
    steps = x.shape[1]
    return agent.trunk(F.pad(x, (0, 0, 0, -steps % CHUNK)), state, True)[0][:, :steps]


def run_session(agent, x, episodes, carry):
    """Trunk over whole sessions (B, M*T, D) from a blank S, cleared at resets unless carried."""
    rows = x if carry else x.unflatten(1, (episodes, -1)).flatten(0, 1)
    h = run_sequence(agent, rows, agent.initial_state(rows.shape[0], x.device))
    return h if carry else h.unflatten(0, (-1, episodes)).flatten(1, 2)


def beta_of(logits):
    alpha, beta = (1.0 + F.softplus(logits)).chunk(2, -1)
    return Beta(alpha, beta, validate_args=False)


def beta_kl(p, q):
    """KL(p || q); torch's dispatching kl_divergence does not trace under torch.compile."""
    a, b, c, d = p.concentration1, p.concentration0, q.concentration1, q.concentration0
    log_ratio = torch.lgamma(c) + torch.lgamma(d) + torch.lgamma(a + b) - torch.lgamma(a) - torch.lgamma(b) - torch.lgamma(c + d)
    return log_ratio + (a - c) * torch.digamma(a) + (b - d) * torch.digamma(b) + (c - a + d - b) * torch.digamma(a + b)


def gaussian_nll(mean, variance, target):
    return 0.5 * (variance.log() + (target - mean).square() / variance + math.log(2 * math.pi))


def future_returns(episode_returns):
    """(M,N) episode returns -> F_j = sum of the later episodes' returns, zero for the last."""
    return episode_returns.flip(0).cumsum(0).flip(0) - episode_returns


def relative_to_streams(x):
    """(M,N) minus the mean over streams at the same point of the session."""
    return x - x.mean(1, keepdim=True)


def per_episode(x, episodes):
    """(M*T, N) -> (T, M*N), one column per episode, ordered by episode then env."""
    return x.unflatten(0, (episodes, -1)).transpose(0, 1).flatten(1)


def per_session(x, episodes):
    """Inverse of per_episode."""
    return x.unflatten(1, (episodes, -1)).transpose(0, 1).flatten(0, 1)


def credit(gae, rewards, values, finals, futures, episodes, gamma, lam):
    """(M*T,N) raw rewards, V and W, (M,N) V at each time-limit observation -> A_ep, A_fut."""
    r, v, w = (per_episode(x, episodes) for x in (rewards, values, futures))
    uncut = torch.zeros_like(r)
    within = gae(r, v, uncut, uncut, uncut, finals.flatten(), gamma, lam)[0].clone()
    # W's own last value as the tail makes the last increment zero.
    later = gae(uncut, w, uncut, uncut, uncut, w[-1].clone(), 1.0, lam)[0].clone()
    later[:, (episodes - 1) * (w.shape[1] // episodes) :] = 0.0  # nothing follows the last episode
    return per_session(within, episodes), per_session(later, episodes)


def outcome_targets(next_obs, rewards, episodes):
    """Raw belief targets (M*T,N,obs+3) and the mask of targets that exist.

    Built from the recorded future, so they may only ever enter a loss.
    """
    r = rewards.unflatten(0, (episodes, -1))
    to_go = r.flip(1).cumsum(1).flip(1)
    following = torch.zeros_like(r)
    following[:-1] = r.sum(1)[1:, None]
    target = torch.cat((next_obs, torch.stack([t.flatten(0, 1) for t in (r, to_go, following)], -1)), -1)
    mask = torch.ones_like(target)
    mask[(episodes - 1) * r.shape[1] :, :, -1] = 0.0
    return target, mask


def make_loss(agent, args, with_belief):
    """``with_belief`` marks the single pass that trains both forecasts, the belief and W."""
    def session_loss(x, native, logits, log_prob, advantage, target, future_target, future_mask, outcome, mask, kl_coef):
        h = run_session(agent, x, args.episodes, args.carry)
        new_logits, value, future = agent.heads_of(h)
        old, new = beta_of(logits), beta_of(new_logits)
        log_ratio = new.log_prob(native).sum(-1) - log_prob
        ratio = log_ratio.exp()
        policy_loss = -torch.minimum(
            advantage * ratio, advantage * ratio.clamp(1 - args.clip_coef, 1 + args.clip_coef)
        ).mean()
        kl = beta_kl(old, new).sum(-1)
        value_loss = 0.5 * (value - target).square().mean()
        future_loss = 0.5 * ((future - future_target).square() * future_mask).mean()
        loss = policy_loss + (kl_coef[:, None] * kl).mean() + args.vf_coef * value_loss
        belief_loss = torch.zeros((), device=x.device)
        if with_belief:
            belief_loss = (gaussian_nll(*agent.predict(h, native), outcome) * mask).sum() / mask.sum()
            loss = loss + belief_loss + args.vf_coef * future_loss
        with torch.no_grad():
            clipped = ((ratio - 1).abs() > args.clip_coef).float().mean()
            entropy = new.entropy().sum(-1).mean()
        parts = (policy_loss, value_loss, future_loss, belief_loss, kl.mean(), clipped, entropy)
        return loss, torch.stack([t.detach() for t in parts])

    return session_loss


METRICS = ("policy_loss", "value_loss", "future_loss", "belief_loss", "kl", "clipfrac", "entropy")


def peek(agent, x, flat):
    """Every head after absorbing x, without committing the write."""
    h, following = agent.trunk(x, tuple(zip(flat[::2], flat[1::2])), False)
    return agent.heads_of(h), [t for layer in following for t in layer]


def make_step_graph(agent, flat, steps, input_dim, compiled=True):
    """One captured acting step advancing ``flat`` in place; capture leaves it unchanged."""

    def step(x, *state):
        return peek(agent, x, state)

    step = graph_compile(step) if compiled else step

    def policy(x):
        (logits, value, future), following = step(x, *flat)
        for target, source in zip(flat, following):
            target.copy_(source)
        return {"action": logits, "logits": logits, "value": value, "future": future}

    saved = [t.clone() for t in flat]
    graph = RolloutStepGraph(policy, steps, flat[0].shape[0], (input_dim,), flat[0].device)
    for tensor, source in zip(flat, saved):
        tensor.copy_(source)
    return graph


CONTEXTS = ("own", "blank", "other")


@torch.no_grad()
def belief_by_context(agent, x, native, target, mask, starts, episodes):
    """Prediction loss on episodes 2..M under three contexts of the same agent.

    x, native, target, mask are (M*T,N,...); ``starts`` holds S at the start of episodes
    2..M as flat lists. Returns {context: (M-1, N, targets)} mean loss per episode.
    """
    split = lambda t: t.unflatten(0, (episodes, -1))[1:].permute(0, 2, 1, 3).flatten(0, 1)  # noqa: E731
    x, native, target, mask = split(x), split(native), split(target), split(mask)
    obs_dim = target.shape[-1] - 3
    result = {}
    for context in CONTEXTS:
        rows = x
        if context == "own":
            state = [torch.cat(parts) for parts in zip(*starts)]
        elif context == "other":
            state = [torch.cat([p.roll(1, 0) for p in parts]) for parts in zip(*starts)]
        else:
            state = [torch.cat([torch.zeros_like(p) for p in parts]) for parts in zip(*starts)]
            rows = x.clone()
            rows[:, 0, obs_dim:-1] = 0.0
        # A few rows at a time: the chunk tensors are quadratic in CHUNK.
        parts = zip(rows.split(8), *(t.split(8) for t in state))
        h = torch.cat([run_sequence(agent, part[0], tuple(zip(part[1::2], part[2::2]))) for part in parts])
        loss = gaussian_nll(*agent.predict(h, native), target) * mask
        result[context] = (loss.sum(1) / mask.sum(1).clamp_min(1)).unflatten(0, (episodes - 1, -1))
    return result


def belief_groups(loss):
    """(M-1,N,targets) -> per-stream (N,) means for each kind of target."""
    return {
        "obs": loss[..., :-3].mean((0, 2)), "reward": loss[..., -3].mean(0), "to_go": loss[..., -2].mean(0),
        "next_return": loss[:-1, :, -1].mean(0) if loss.shape[0] > 1 else loss[..., -1].mean(0),
    }


def gradient_snr(agent, args, x, native, credits):
    """Signal-to-noise of the batch-mean policy gradient for each credit, from per-session gradients.

    With g_i from session i: signal |E g|^2 is estimated without bias by the mean of g_i.g_j over
    i != j, noise by what remains of mean |g_i|^2, divided by n for the batch mean. A signal
    estimate can be negative, which means none was detected.
    """
    parameters = [p for name, p in agent.named_parameters() if not name.startswith(("critic", "future", "belief"))]
    n = x.shape[0]
    total = {name: [torch.zeros_like(p) for p in parameters] for name in credits}
    squares = {name: 0.0 for name in credits}
    for i in range(n):
        logits = agent.actor(run_session(agent, x[i : i + 1], args.episodes, args.carry))
        log_prob = beta_of(logits).log_prob(native[i : i + 1]).sum(-1)
        for name, values in credits.items():
            grads = torch.autograd.grad((log_prob * values[i : i + 1]).mean(), parameters, retain_graph=True)
            squares[name] = squares[name] + sum(g.square().sum() for g in grads)
            torch._foreach_add_(total[name], list(grads))
    result = {}
    for name in credits:
        summed = sum(g.square().sum() for g in total[name])
        signal = (summed - squares[name]) / (n * (n - 1))
        noise = (squares[name] / n - signal) / n
        result[f"snr/{name}"] = signal / noise.clamp_min(1e-30)
        result[f"snr/{name}_grad_norm"] = summed.sqrt() / n
    return result


def to_rows(x):
    """(T,N,...) -> (N,T,...) contiguous."""
    return x.transpose(0, 1).contiguous()


def save_checkpoint(path, agent, obs_norm, args, global_step):
    torch.save(
        {
            "agent": agent.state_dict(), "obs_mean": obs_norm.means.copy(), "obs_variance": obs_norm.variances.copy(),
            "obs_epsilon": obs_norm.epsilon, "args": vars(args), "global_step": global_step,
        },
        path,
    )


def main():
    args = tyro.cli(Args)
    if args.episodes < 2 or args.num_envs % args.minibatch_sessions:
        raise ValueError("need at least two episodes and equal session minibatches")
    configure_runtime()
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    device = torch.device("cuda")
    n, m, horizon = args.num_envs, args.episodes, episode_horizon(args.env_id)
    steps = m * horizon

    envs = make_mujoco_vector_env(args.env_id, n, num_threads=args.env_threads)
    step_env = make_rollout_step(envs)
    obs_dim, act_dim = envs.single_observation_space.shape[0], envs.single_action_space.shape[0]
    input_dim = obs_dim + act_dim + 2
    agent = Agent(obs_dim, act_dim, args.width, args.layers, args.heads, args.head_dim).to(device)
    optimizer = torch.optim.Adam(agent.parameters(), lr=args.learning_rate, eps=1e-5, fused=True)
    sampler = make_beta_sampler(n, act_dim, envs.single_action_space.low, envs.single_action_space.high)
    transfer = RolloutTransfer(steps, n, (obs_dim,), device, fields={"native": (act_dim,), "next_obs": (obs_dim,)})
    obs_norm = VectorObsNorm(n, (obs_dim,))
    gae = get_gae_fn(compiled=args.compile, mode="default")
    timer = PhaseTimer()

    flat = [t for layer in agent.initial_state(n, device) for t in layer]
    step_graph = make_step_graph(agent, flat, steps, input_dim, args.compile)
    starts = [[torch.empty_like(t) for t in flat] for _ in range(m - 1)]
    finals = torch.empty(m, n, device=device)
    kl_coef = torch.ones((), device=device)

    run_name = f"{args.env_id}__{args.exp_name}__{args.seed}__{int(time.time())}"
    writer = SummaryWriter(f"runs/{run_name}")
    writer.add_text("hyperparameters", "|param|value|\n|-|-|\n" + "\n".join(f"|{k}|{v}|" for k, v in vars(args).items()))

    obs = obs_norm.normalize(envs.reset(seed=args.seed)[0])
    x = np.zeros((n, input_dim), dtype=np.float32)
    policy_update = belief_update = None
    global_step, start = 0, time.perf_counter()
    previous = start
    iterations = args.total_timesteps // (steps * n)
    for iteration in range(iterations):
        step_graph.reset()
        for tensor in flat:
            tensor.zero_()
        encode_input(x, obs, np.full((n, act_dim), 0.5), np.zeros(n), np.ones(n))
        for step in range(steps):
            with timer.span("rollout", use_cuda=False):
                native, action = sampler(step_graph.step(x), rng)
            with timer.span("env", use_cuda=False):
                raw_obs, reward, terminated, truncated, infos = step_env(action)
            with timer.span("rollout", use_cuda=False):
                obs, reached = obs_norm.normalize_step(raw_obs, terminated, truncated, infos)
                transfer.push(step, reward, terminated, truncated, native=native, next_obs=reached)
                boundary = (step + 1) % horizon == 0
                done = np.logical_or(terminated, truncated)
                if done.any() != boundary or done.all() != boundary:
                    raise RuntimeError("sessions need fixed-length episodes that end together")
                encode_input(x, obs, native, reward, done)
                if boundary:
                    # V at the observation actually reached, before the reset enters S.
                    reached_x = encode_input(np.empty_like(x), reached, native, reward, np.zeros(n))
                    with torch.no_grad():
                        value = peek(agent, torch.as_tensor(reached_x, device=device), flat)[0][1]
                        finals[step // horizon].copy_(value)
                        if step + 1 < steps:
                            for buffer, tensor in zip(starts[step // horizon], flat):
                                buffer.copy_(tensor)
                            if not args.carry:
                                for tensor in flat:
                                    tensor.zero_()
                    if not args.carry:
                        x[:, obs_dim:-1] = 0.0
            global_step += n
            if boundary:
                for info in infos.get("final_info", ()):
                    writer.add_scalar("charts/episodic_return", float(info["episode"]["r"]), global_step)
                    writer.add_scalar("charts/episodic_length", float(info["episode"]["l"]), global_step)

        with timer.span("update"), torch.no_grad():
            batch = transfer.upload()
            rewards, native_actions, next_obs = batch.rewards, batch.fields["native"], batch.fields["next_obs"]
            inputs, logits = step_graph.observations, step_graph.outputs["logits"]
            values = agent.value_mean + agent.value_scale * step_graph.outputs["value"]
            futures = agent.future_scale * step_graph.outputs["future"]
            within, later = credit(
                gae, rewards, values, agent.value_mean + agent.value_scale * finals, futures, m, args.gamma, args.gae_lambda
            )
            # Skill proven on past sessions only: this session's outcomes must not scale its own credit.
            gain = forecast_gain(agent.future_moments)
            paid = gain * later
            advantage = within + paid if args.carry else within
            advantage_scale = advantage.std() + 1e-8
            returns = within + values
            episode_returns = rewards.unflatten(0, (m, horizon)).sum(1)
            relative = relative_to_streams(future_returns(episode_returns))
            future_mask = torch.ones_like(rewards)
            future_mask[(m - 1) * horizon :] = 0.0
            future_target = relative.repeat_interleave(horizon, 0)

            # Scales move before the loss sees the targets; raw V and W are unchanged by it.
            rate = 1.0 if iteration == 0 else args.scale_rate
            known = relative_to_streams(futures.unflatten(0, (m, horizon))[:-1, -1])
            agent.future_moments.lerp_(torch.stack(((known * relative[:-1]).mean(), known.square().mean())), rate)
            agent.rescale(returns, relative[:-1], rate)
            outcome, mask = outcome_targets(next_obs, rewards, m)
            for i in range(3):
                present = outcome[..., obs_dim + i][mask[..., obs_dim + i] > 0]
                agent.outcome_mean[i].lerp_(present.mean(), rate)
                agent.outcome_scale[i].lerp_(present.std().clamp_min(1e-3), rate)
            outcome[..., obs_dim:] = (outcome[..., obs_dim:] - agent.outcome_mean) / agent.outcome_scale

            # Measured before these weights train on this session.
            belief = {c: belief_groups(v) for c, v in belief_by_context(agent, inputs, native_actions, outcome, mask, starts, m).items()}
            log_prob = beta_of(logits).log_prob(native_actions).sum(-1)
            fields = {
                "x": to_rows(inputs), "native": to_rows(native_actions), "logits": to_rows(logits), "log_prob": to_rows(log_prob),
                "advantage": to_rows((advantage - advantage.mean()) / advantage_scale),
                "target": to_rows((returns - agent.value_mean) / agent.value_scale),
                "future_target": to_rows(future_target / agent.future_scale), "future_mask": to_rows(future_mask),
                "outcome": to_rows(outcome), "mask": to_rows(mask), "kl_coef": kl_coef.expand(n).contiguous(),
            }

        snr = {}
        if iteration % args.snr_every == 0 or iteration + 1 == iterations:
            with timer.span("diagnostics"):
                snr = gradient_snr(agent, args, fields["x"], fields["native"], {
                    "within": to_rows(within), "later": to_rows(later), "used": to_rows(advantage),
                    "later_naive": to_rows(future_target * future_mask),
                })

        with timer.span("update"):
            if policy_update is None:
                build = lambda with_belief: RolloutUpdate(  # noqa: E731
                    make_loss(agent, args, with_belief), optimizer, fields, args.minibatch_sessions,
                    modules=(agent,), clip_groups=(tuple(agent.parameters()),), max_grad_norm=args.max_grad_norm,
                )
                # Policy graph first: the belief and W heads then have no gradient, so Adam skips them there.
                policy_update = build(False)
                # The second capture replaces p.grad; the first graph still writes to its own buffers.
                kept_gradients = [p.grad for p in agent.parameters()]  # noqa: F841
                belief_update = build(True)
            policy_update.stage(**fields)
            belief_update.stage(**fields)
            totals = torch.zeros(args.update_epochs, len(METRICS) + 1, device=device)
            for epoch in range(args.update_epochs):
                update = belief_update if epoch == 0 else policy_update
                for indices in device_minibatches(n, args.minibatch_sessions, device):
                    totals[epoch] += torch.cat(update(indices))
            totals /= n // args.minibatch_sessions

        with torch.no_grad():
            log = {f"losses/{name}": totals[:, i].mean() for i, name in enumerate((*METRICS, "grad_norm"))}
            log["losses/belief_loss"] = totals[0, METRICS.index("belief_loss")]
            final_kl = totals[-1, METRICS.index("kl")]
            log["losses/final_kl"], log["losses/kl_coef"] = final_kl, kl_coef.clone()
            kl_coef.mul_(torch.where(final_kl > 1.5 * args.target_kl, 2.0, torch.where(final_kl < args.target_kl / 1.5, 0.5, 1.0)))
            log["losses/explained_variance"] = explained_variance(values, returns)
            log["credit/within_std"], log["credit/later_std"] = within.std(), later[: (m - 1) * horizon].std()
            log["credit/gain"], log["credit/paid_std"] = gain, paid[: (m - 1) * horizon].std()
            log["credit/later_naive_std"] = relative[:-1].std()
            # Does W, at the end of an episode and before training on it, know which streams will do better?
            log["credit/future_skill"] = 1 - (relative[:-1] - known).square().sum() / relative[:-1].square().sum().clamp_min(1e-6)
            log["credit/future_corr"] = torch.corrcoef(torch.stack((known.flatten(), relative[:-1].flatten())))[0, 1].nan_to_num()
            for j in range(m):
                log[f"session/return_{j + 1}"] = episode_returns[j].mean()
            climb = episode_returns[-1] - episode_returns[0]
            log["session/climb"], log["session/climb_se"] = climb.mean(), climb.std() / math.sqrt(n)
            for kind in belief["own"]:
                log[f"belief/{kind}_own"] = belief["own"][kind].mean()
                for other in ("blank", "other"):
                    gain = belief[other][kind] - belief["own"][kind]
                    log[f"belief/{kind}_gain_vs_{other}"] = gain.mean()
                    log[f"belief/{kind}_gain_vs_{other}_se"] = gain.std() / math.sqrt(n)
            for i, layer in enumerate(agent.memories):
                log[f"memory/half_life_median_{i}"] = layer.half_life().median()
                log[f"memory/half_life_over_episode_{i}"] = (layer.half_life() > horizon).float().mean()
                log[f"memory/norm_{i}"] = flat[2 * i].square().mean().sqrt()
        log = gather_metrics({**log, **snr})
        if not all(math.isfinite(value) for name, value in log.items() if name != "losses/explained_variance"):
            raise RuntimeError(f"non-finite training metrics: {log}")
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
            save_checkpoint(f"runs/{run_name}/{name}.pt", agent, obs_norm, args, global_step)
        if iteration % 5 == 0:
            by_episode = " ".join(f"{log[f'session/return_{j + 1}']:.0f}" for j in range(m))
            print(
                f"step={global_step} SPS={log['charts/SPS']:.0f} returns={by_episode} kl={log['losses/final_kl']:.4f} "
                f"paid/within={log['credit/paid_std'] / log['credit/within_std']:.3f} skill={log['credit/future_skill']:.3f}",
                flush=True,
            )
    print(f"peak VRAM allocated {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB", flush=True)

    transfer.close()
    envs.close()
    writer.close()


if __name__ == "__main__":
    main()

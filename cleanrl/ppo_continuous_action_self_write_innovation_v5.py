# Self-write v5. A change in the network's response across a transition
# generates a signed rank-one delta, including for the writer itself.
# Hypothesis: writing innovations avoids erasing the current policy.
# A normalized gated policy/value trunk uses the same matrix as the writer.
import time
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import tyro
from torch import nn
from torch.distributions import Beta
from torch.utils.tensorboard import SummaryWriter

from cleanrl.shared.host_graph import make_host_mirror
from cleanrl.shared.mujoco_env import make_mujoco_vector_env, make_rollout_step
from cleanrl.shared.ppo_loop import device_minibatches, explained_variance, gather_metrics, get_gae_fn
from cleanrl.shared.rollout_graph import graph_compile
from cleanrl.shared.rollout_transfer import RolloutTransfer
from cleanrl.shared.runtime import configure_runtime
from cleanrl.shared.sampling import make_beta_sampler
from cleanrl.shared.staggered_envs import compute_phase_offsets, episode_horizon, run_phase_warmup
from cleanrl.shared.timing import PhaseTimer
from cleanrl.shared.vector_norm import VectorObsNorm, VectorRewardNorm


@dataclass
class Args:
    exp_name: str = "self_write_innovation_v5"
    env_id: str = "HalfCheetah-v4"
    seed: int = 1
    total_timesteps: int = 8_000_000
    num_envs: int = 16
    env_threads: int = 2
    num_steps: int = 1024
    unroll: int = 16
    update_epochs: int = 10
    learning_rate: float = 0.0015
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_coef: float = 0.2
    max_grad_norm: float = 0.5
    writes: bool = True
    detach_delta: bool = False
    save_model: bool = True


D = 32


def mv(w, x):
    return torch.bmm(w, x.unsqueeze(-1)).squeeze(-1)


def read(w, state):
    """The last output is V. All preceding outputs parameterize the Beta policy."""
    gate, up = mv(w[:, :2 * D], state).chunk(2, dim=-1)
    hidden = D ** 0.5 * F.normalize(F.silu(gate) * up, dim=-1, eps=1e-6)
    return mv(w[:, 2 * D:-D-1], hidden)


def delta(w, event, successor):
    """Encode the state change under the same action and reward on both sides."""
    query = mv(w[:, -D-1:], event)
    key = F.normalize(query[:, :D], dim=-1, eps=1e-6)
    strength = torch.sigmoid(query[:, D:] - 6.0)
    current = torch.tanh(mv(w[:, :D], event))
    following = torch.tanh(mv(w[:, :D], successor))
    change = torch.tanh(mv(w, following - current)) * (D ** -0.5)
    return (strength * change).unsqueeze(-1) * key.unsqueeze(1)


def cell(w, state, event, successor):
    return read(w, state), delta(w, event, successor)


class Agent(nn.Module):
    def __init__(self, actions):
        super().__init__()
        self.matrix = nn.Linear(D, 2 * D + 2 * actions + 1 + D + 1, bias=False)
        with torch.no_grad():
            w = self.matrix.weight
            nn.init.orthogonal_(w[:D], gain=1.4)
            nn.init.orthogonal_(w[D:2 * D], gain=1.4)
            nn.init.orthogonal_(w[2 * D:2 * D + 2 * actions], gain=0.1)
            nn.init.orthogonal_(w[-D-1:-1])
            w[-1].mul_(0.1)

    def replay(self, initial, state, event, successor, step, writes=True, detach_delta=False):
        # initial is the detached lane offset at each window's first decision.
        w = self.matrix.weight + initial
        outputs = []
        for x, e, y in zip(state.unbind(), event.unbind(), successor.unbind()):
            if writes:
                out, update = step(w, x, e, y)
                w = w + (update.detach() if detach_delta else update)
            else:
                out = read(w, x)
            outputs.append(out)
        return torch.stack(outputs), w


class HostWeights:
    """One shared linear mirror plus per-lane residuals for the current weights."""

    def __init__(self, agent, lanes, obs_dim, act_dim):
        self.mirror = make_host_mirror(nn.Sequential(agent.matrix), lanes)
        self.obs_dim, self.act_dim = obs_dim, act_dim
        self.x = np.zeros((lanes, D), np.float32)
        self.x[:, obs_dim] = 1
        self.offset = np.zeros((lanes, *agent.matrix.weight.shape), np.float32)
        self.refresh(agent)

    def refresh(self, agent):
        self.mirror.refresh()
        self.base = agent.matrix.weight.detach().cpu().numpy().copy()
        self.w = self.base + self.offset

    @staticmethod
    def product(w, x):
        return np.matmul(w, x[..., None])[..., 0]

    def act(self, obs):
        self.x[:, :self.obs_dim] = obs
        shared = self.mirror(self.x)
        pre = shared[:, :2 * D] + self.product(self.offset[:, :2 * D], self.x)
        gate, up = pre[:, :D], pre[:, D:]
        product = (gate / (1 + np.exp(-gate))) * up
        hidden = np.float32(D ** 0.5) * product / np.maximum(np.linalg.norm(product, axis=1, keepdims=True), 1e-6)
        return self.product(self.w[:, 2 * D:-D-1], hidden)

    def transition(self, action, reward, final_obs, writes):
        event = self.x.copy()
        start = self.obs_dim + 1
        event[:, start:start + self.act_dim] = action
        event[:, start + self.act_dim] = reward
        successor = event.copy()
        successor[:, :self.obs_dim] = final_obs
        if writes:
            query = self.product(self.w[:, -D-1:], event)
            key = query[:, :D]
            key = key / np.maximum(np.linalg.norm(key, axis=1, keepdims=True), 1e-6)
            strength = 1 / (1 + np.exp(6 - query[:, D:]))
            current = np.tanh(self.product(self.w[:, :D], event))
            following = np.tanh(self.product(self.w[:, :D], successor))
            change = strength * np.tanh(self.product(self.w, following - current)) * np.float32(D ** -0.5)
            self.w += change[:, :, None] * key[:, None, :]
            np.subtract(self.w, self.base, out=self.offset)
        return event, successor


def logprob(outputs, native):
    a, b = (1 + F.softplus(outputs[..., :-1])).chunk(2, -1)
    return Beta(a, b, validate_args=False).log_prob(native).sum(-1)


def objective(outputs, native, old_logp, adv, returns, clip):
    log_ratio = logprob(outputs, native) - old_logp
    ratio = log_ratio.exp()
    loss_pi = -torch.minimum(ratio * adv, ratio.clamp(1 - clip, 1 + clip) * adv).mean()
    loss_v = 0.5 * (outputs[..., -1] - returns).square().mean()
    kl = (ratio - 1 - log_ratio).mean()
    return loss_pi + 0.5 * loss_v, torch.stack((loss_pi, loss_v, kl)).detach()


def windows(x, length):
    """[time, lane, ...] to [within-window time, independent sequence, ...]."""
    return x.unflatten(0, (-1, length)).transpose(0, 1).flatten(1, 2).contiguous()


def train(args, env, writer, root, resources):
    n, t, k = args.num_envs, args.num_steps, args.unroll
    horizon = episode_horizon(args.env_id)
    iterations = (args.total_timesteps - n * horizon) // (n * t)
    if k < 2 or t % k or iterations < 1 or args.update_epochs < 1:
        raise ValueError("need complete rollouts, positive epochs and a window length >= 2 dividing num_steps")
    obs_shape = env.single_observation_space.shape
    action_space = env.single_action_space
    a = action_space.shape[0]
    if obs_shape[0] + a + 2 > D:
        raise ValueError("transition does not fit the input width")
    device = torch.device("cuda")
    agent = Agent(a).to(device)
    host = HostWeights(agent, n, obs_shape[0], a)
    sample = make_beta_sampler(n, a, action_space.low, action_space.high)
    rng = np.random.default_rng(args.seed)
    obs_norm = VectorObsNorm(n, obs_shape)
    rew_norm = VectorRewardNorm(n, args.gamma)
    phases = compute_phase_offsets(n, horizon, args.seed)
    warm = run_phase_warmup(
        env, obs_norm=obs_norm, rew_norm=rew_norm, horizon=horizon, phase_offsets=phases,
        act_fn=lambda x: sample(np.ascontiguousarray(host.act(x)[:, :-1]), rng)[1], seed=args.seed,
    )
    obs, total, suppress = warm.next_obs, warm.transitions, warm.suppress_mask
    env_step = make_rollout_step(env)
    transfer = RolloutTransfer(t, n, (D,), device, fields={
        "state": (D,), "event": (D,), "successor": (D,), "native": (a,), "output": (2 * a + 1,),
    })
    resources.callback(transfer.close)
    starts = torch.empty((t // k, *host.offset.shape), pin_memory=True)
    offsets = starts.numpy()
    # Outer training only. No optimizer state enters the network or its writes.
    optimizer = torch.optim.RMSprop(agent.parameters(), lr=args.learning_rate, momentum=0, alpha=0.95)
    step = graph_compile(cell)
    loss_fn = graph_compile(objective)
    gae = get_gae_fn(compiled=True, mode="default")
    order = torch.Generator(device=device).manual_seed(args.seed)
    timer = PhaseTimer()
    start = time.perf_counter()
    for iteration in range(iterations):
        host.refresh(agent)
        for i in range(t):
            with timer.span("rollout", use_cuda=False):
                if i % k == 0:
                    offsets[i // k] = host.offset
                prediction = host.act(obs)
                native, action = sample(np.ascontiguousarray(prediction[:, :-1]), rng)
            with timer.span("env", use_cuda=False):
                raw, reward, terms, truncs, infos = env_step(action)
            with timer.span("write", use_cuda=False):
                reward = rew_norm.normalize(reward, terms)
                obs, final = obs_norm.normalize_step(raw, terms, truncs, infos)
                event, successor = host.transition(action, reward, final, args.writes)
                transfer.push(i, reward, terms, truncs, state=host.x, event=event, successor=successor,
                              native=native, output=prediction)
            total += n
            for lane, info in enumerate(infos.get("final_info", ())):
                if info and "episode" in info:
                    if suppress[lane]:
                        suppress[lane] = False
                        continue
                    writer.add_scalar("charts/episodic_return", float(info["episode"]["r"]), total)
                    writer.add_scalar("charts/episodic_length", float(info["episode"]["l"]), total)

        with torch.no_grad(), timer.span("bootstrap"):
            batch = transfer.upload()
            data = batch.fields
            initial = starts.flatten(0, 1).to(device)
            state, event, successor, native = [windows(data[name], k) for name in ("state", "event", "successor", "native")]
            old, end = agent.replay(initial, state, event, successor, step, args.writes)
            parity = (old - windows(data["output"], k)).abs().amax()
            logp = logprob(old, native)
            values = old[..., -1].view(k, t // k, n).transpose(0, 1).reshape(t, n).contiguous()
            host.act(obs)
            tail = read(end[-n:], transfer.observation(host.x))[:, -1].contiguous()
            # Continuing lifetime. The write sees the true final observation.
            # The next action and continuation at a reset see the reset state.
            zeros = torch.zeros_like(batch.rewards)
            advantages, returns = gae(batch.rewards, values, zeros, zeros, zeros, tail, args.gamma, args.gae_lambda)
            adv = windows((advantages - advantages.mean()) / (advantages.std() + 1e-8), k)
            target = windows(returns, k)
            # Same-state difference over the first write of each window.
            probe = successor[0].clone()
            probe[:, obs_shape[0] + 1:] = 0
            pre = initial + agent.matrix.weight
            if args.writes:
                post = pre + step(pre, state[0], event[0], successor[0])[1]
            else:
                post = pre
            effect = read(post, probe)[:, -1] - read(pre, probe)[:, -1]
            change = (end - initial - agent.matrix.weight).square().mean().sqrt()
        with timer.span("update"):
            lr = args.learning_rate * (1 - iteration / iterations)
            optimizer.param_groups[0]["lr"] = lr
            count = initial.shape[0]
            for _ in range(args.update_epochs):
                for idx in device_minibatches(count, count, device, order):
                    outputs, _ = agent.replay(initial[idx], state[:, idx], event[:, idx], successor[:, idx],
                                              step, args.writes, args.detach_delta)
                    loss, metrics = loss_fn(outputs, native[:, idx], logp[:, idx], adv[:, idx], target[:, idx], args.clip_coef)
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    norm = nn.utils.clip_grad_norm_(agent.parameters(), args.max_grad_norm)
                    rule_grad = agent.matrix.weight.grad[-D-1:].norm()
                    optimizer.step()
        logged = gather_metrics({
            "losses/policy_loss": metrics[0], "losses/value_loss": metrics[1], "losses/approx_kl": metrics[2],
            "losses/explained_variance": explained_variance(values, returns),
            "writes/value_difference": effect.mean(), "writes/value_difference_rms": effect.square().mean().sqrt(),
            "writes/window_change_rms": change, "writes/replay_error": parity, "writes/rule_grad": rule_grad,
            "grad/preclip_norm": norm,
        })
        if not all(np.isfinite(v) for v in logged.values()) or logged["writes/replay_error"] > 0.001:
            raise FloatingPointError(f"nonfinite loss or divergent host and device recurrence: {logged}")
        for name, value in logged.items():
            writer.add_scalar(name, value, total)
        for name, times in timer.summary().items():
            writer.add_scalar(f"timing/{name}_s", times["total_s"], total)
        timer.reset()
        sps = int(total / (time.perf_counter() - start))
        writer.add_scalar("charts/SPS", sps, total)
        print(f"step={total} sps={sps} grad={logged['writes/rule_grad']:.4g} kl={logged['losses/approx_kl']:.5g}")
    if args.save_model:
        torch.save({"model": agent.state_dict(), "offset": torch.from_numpy(host.offset),
                    "obs_norm": {name: torch.from_numpy(getattr(obs_norm, name)) for name in ("means", "variances", "counts")},
                    "args": vars(args), "global_step": total}, root / f"{args.exp_name}.cleanrl_model")


def main():
    args = tyro.cli(Args)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required")
    configure_runtime(matmul_precision="highest", allow_tf32=False)
    torch.manual_seed(args.seed)
    name = f"{args.env_id}__{args.exp_name}__{args.seed}__{int(time.time())}"
    root = Path("runs") / name
    with ExitStack() as resources:
        writer = resources.enter_context(SummaryWriter(str(root)))
        writer.add_text("hyperparameters", str(vars(args)))
        env = make_mujoco_vector_env(args.env_id, args.num_envs, num_threads=args.env_threads, run_name=name)
        resources.callback(env.close)
        train(args, env, writer, root, resources)


if __name__ == "__main__":
    main()

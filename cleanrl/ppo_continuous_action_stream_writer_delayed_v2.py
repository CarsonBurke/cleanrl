# Streaming writer v2. Each step advances a rolling 32-transition window.
# Train once on the oldest action using delayed GAE and a clipped policy ratio.
# The predictor gets fresh evidence immediately. No rollout batch or BPTT.
import random
import time
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import tyro
from torch.utils.tensorboard import SummaryWriter

from cleanrl.ppo_continuous_action_mediated_writer_v1 import Agent
from cleanrl.shared.graph_step import ReplayWindow, capture_steps
from cleanrl.shared.mujoco_env import make_mujoco_vector_env, make_rollout_step
from cleanrl.shared.rollout_graph import RolloutStepGraph
from cleanrl.shared.runtime import configure_runtime
from cleanrl.shared.sampling import sample_beta_actions
from cleanrl.shared.staggered_envs import compute_phase_offsets, episode_horizon, run_phase_warmup
from cleanrl.shared.stream_writer import StreamWriter
from cleanrl.shared.timing import PhaseTimer
from cleanrl.shared.vector_norm import VectorObsNorm, VectorRewardNorm


@dataclass
class Args:
    exp_name: str = Path(__file__).stem
    seed: int = 1
    env_id: str = "HalfCheetah-v4"
    total_timesteps: int = 8_000_000
    num_envs: int = 256
    env_threads: int = 8
    gamma: float = 0.99
    learn_rule: bool = True
    log_interval: int = 128
    """vector steps between scalar logs"""
    save_model: bool = False


METRICS = ("td_rms", "value", "entropy", "rule_norm", "movement", "action_credit", "delayed_credit", "prediction_loss", "updates")


def delayed_advantage(deltas, done, discount):
    # done[t] suppresses all later errors for this lane, including on timeout.
    total = deltas[-1]
    for i in range(len(deltas) - 2, -1, -1):
        total = deltas[i] + discount * torch.where(done[i], 0., total)
    return total


class DelayedWriter(StreamWriter):
    horizon = 32

    def __init__(self, agent, args, device):
        super().__init__(agent, args, device)
        self.width = agent.critic.first[0].gate.in_features
        self.buffer = self.rule.new_zeros(self.horizon, args.num_envs, self.width + agent.action_dim + 4)
        self.positions = torch.arange(self.horizon, device=device)
        self.cursor = torch.zeros(1, dtype=torch.long, device=device)

    def capture_tensors(self):
        return (*super().capture_tensors(), self.buffer, self.cursor)

    @torch.enable_grad()
    def step(self, obs, native_action, reward, next_obs, terminated, truncated):
        with torch.no_grad():
            a, b, v = self.agent.get_policy_and_value(obs)
            logp = self.agent.action_logprob(a, b, native_action)
            bootstrap = self.agent.get_value(next_obs).flatten()
            delta = reward + self.gamma * (~terminated) * bootstrap - v.flatten()
            row = torch.cat((obs, native_action, torch.stack((
                logp, v.flatten(), delta, terminated | truncated), 1)), 1)
            self.buffer.index_copy_(0, self.cursor, row.unsqueeze(0))
            self.cursor.add_(1).remainder_(self.horizon)
            order = (self.positions + self.cursor) % self.horizon
            sequence = self.buffer.index_select(0, order)
            advantage = delayed_advantage(sequence[:, :, -2], sequence[:, :, -1].bool(), self.gamma * .95)
            old = sequence[0]
            state = old[:, :self.width]
            action = old[:, self.width:-4]
            target = old[:, -3] + advantage
            normalized = (advantage - advantage.mean()) / (advantage.std(unbiased=False) + 1e-6)
            ready = (self.count >= self.horizon - 1).float()
        alpha, beta, estimate = self.agent.get_policy_and_value(state)
        current = self.agent.action_logprob(alpha, beta, action.clamp(1e-6, 1 - 1e-6))
        ratio = (current - old[:, -4]).clamp(-12, 12).exp()
        actor_loss = -torch.minimum(ratio * normalized, ratio.clamp(.8, 1.2) * normalized).mean()
        value_loss = F.smooth_l1_loss(estimate.flatten(), target)
        critic = self.agent.critic
        h = F.normalize(critic._stage(critic.first, obs), dim=-1)
        branch = F.normalize(critic._stage(critic.second, 8 * h), dim=-1)
        h = 8 * F.normalize(h + branch, dim=-1)
        prediction = self.predictor(torch.cat((h, 2 * native_action - 1), 1))
        observed = torch.cat((next_obs - obs, reward[:, None]), 1)
        auxiliary = F.smooth_l1_loss(prediction, observed)
        loss = ready * (actor_loss + value_loss) + .1 * auxiliary
        grads = torch.autograd.grad(loss, self.params)
        with torch.no_grad():
            flat = torch.cat([g.flatten() for g in grads])
            for part in (flat[:self.n_actor], flat[self.n_actor:]):
                part.mul_((.5 / (part.norm() + 1e-6)).clamp_max(1.))
            movement, latest, delayed = self._write(flat)
            self.prediction_loss.copy_(auxiliary)
            self.metrics.copy_(torch.stack((delta.square().mean().sqrt(), v.mean(), -logp.mean(),
                                            self.rule.norm(), movement, latest, delayed, self.count)))


def make_policy(agent, num_envs, obs_shape, device):
    def sample(obs):
        alpha, beta = (F.softplus(agent.actor(obs)) + 1).chunk(2, dim=-1)
        native, action = sample_beta_actions(alpha, beta, agent.action_low, agent.action_high)
        return {"action": action, "native": native}

    # One reusable slot keeps the exact observation and native action on the GPU.
    graph = RolloutStepGraph(sample, 1, num_envs, obs_shape, device)
    # Check backend graph RNG advancement without consuming experiment draws.
    rng = torch.cuda.get_rng_state(device)
    probe = np.zeros((num_envs,) + obs_shape, dtype=np.float32)
    first = graph.step(probe).copy()
    second = graph.step(probe)
    if not np.isfinite(first).all() or np.array_equal(first, second):
        raise RuntimeError("invalid or repeated Beta draws across graph replays")
    native = graph.outputs["native"][0]
    if not ((native > 0) & (native < 1)).all():
        raise RuntimeError("invalid native action")
    torch.testing.assert_close(torch.as_tensor(second, device=device), agent.action_low + agent.action_scale * native)
    torch.cuda.set_rng_state(rng, device)
    return graph


class OnlineUpdate:
    """One pinned upload and one captured update per real vector step."""

    def __init__(self, agent, direct, policy):
        self.obs = policy.observations[0]
        self.native = policy.outputs["native"][0]
        n, width = self.obs.shape
        self.pinned = torch.zeros(n * (width + 3), pin_memory=True)
        self.gpu = torch.empty_like(self.pinned, device=self.obs.device)
        self.next_obs = self.pinned[:n * width].view(n, width).numpy()
        self.reward, self.terminated, self.truncated = self.pinned[n * width:].view(3, n).numpy()
        self.direct = direct
        self.window = ReplayWindow()
        self.graph, = capture_steps(
            [self._step], optimizers=[], state_tensors=[*agent.parameters(), *direct.capture_tensors()]
        )

    @torch.enable_grad()
    def _step(self):
        self.gpu.copy_(self.pinned, non_blocking=True)
        next_obs = self.gpu[:self.obs.numel()].view_as(self.obs)
        reward, terminated, truncated = self.gpu[self.obs.numel():].view(3, -1).unbind()
        self.direct.step(self.obs, self.native, reward, next_obs, terminated.bool(), truncated.bool())

    def __call__(self, reward, next_obs, terminated, truncated):
        # The next policy's blocking action download completes this upload
        # before the host can touch the pinned storage again.
        np.copyto(self.next_obs, next_obs)
        np.copyto(self.reward, reward)
        np.copyto(self.terminated, terminated)
        np.copyto(self.truncated, truncated)
        self.window.replay(self.graph)


def train(args, envs, writer):
    device = torch.device("cuda")
    obs_shape = envs.single_observation_space.shape
    agent = Agent(envs).to(device)
    agent.normalize_matrices()
    direct = DelayedWriter(agent, args, device)
    policy = make_policy(agent, args.num_envs, obs_shape, device)
    obs_norm = VectorObsNorm(args.num_envs, obs_shape)
    rew_norm = VectorRewardNorm(args.num_envs, args.gamma)
    horizon = episode_horizon(args.env_id)
    steps = args.total_timesteps // args.num_envs - horizon
    if steps <= 0:
        raise ValueError("Budget must cover warmup and at least one online update")
    phases = compute_phase_offsets(args.num_envs, horizon, args.seed)
    writer.add_text("initial_phase_offsets", ",".join(map(str, phases)))
    start = time.perf_counter()
    warm = run_phase_warmup(
        envs, obs_norm=obs_norm, rew_norm=rew_norm, act_fn=policy.step,
        horizon=horizon, phase_offsets=phases, seed=args.seed,
    )
    obs, global_step, suppress = warm.next_obs, warm.transitions, warm.suppress_mask
    writer.add_scalar("timing/warmup_s", time.perf_counter() - start, global_step)
    update = OnlineUpdate(agent, direct, policy)
    advance = make_rollout_step(envs)
    timer = PhaseTimer()
    interval_start, interval_step = time.perf_counter(), global_step
    for i in range(1, steps + 1):
        with timer.span("rollout"):
            action = policy.step(obs)
        if not np.isfinite(action).all():
            raise FloatingPointError("policy produced nonfinite actions")
        with timer.span("env", use_cuda=False):
            raw, raw_reward, terms, truncs, infos = advance(action)
        with timer.span("normalize", use_cuda=False):
            reward = rew_norm.normalize(raw_reward, terms)
            obs, transition = obs_norm.normalize_step(raw, terms, truncs, infos)
        with timer.span("update"):
            update(reward, transition, terms, truncs)
        global_step += args.num_envs
        for lane, info in enumerate(infos.get("final_info", ())):
            if info and "episode" in info:
                if suppress[lane]:
                    suppress[lane] = False
                    continue
                ret = float(info["episode"]["r"])
                writer.add_scalar("charts/episodic_return", ret, global_step)
                writer.add_scalar("charts/episodic_length", float(info["episode"]["l"]), global_step)
                print(f"global_step={global_step}, episodic_return={ret}")

        if i % args.log_interval and i != steps:
            continue
        metrics = torch.cat((direct.metrics[:-1], direct.prediction_loss.view(1), direct.metrics[-1:])).cpu().numpy()
        if not np.isfinite(metrics).all():
            raise FloatingPointError(f"nonfinite writer metrics at {global_step}: {metrics}")
        for key, value in zip(METRICS, metrics, strict=True):
            writer.add_scalar(f"stream/{key}", value, global_step)
        for phase, stats in timer.summary().items():
            writer.add_scalar(f"timing/{phase}_s", stats["total_s"], global_step)
        timer.reset()
        now = time.perf_counter()
        writer.add_scalar("charts/SPS", int(global_step / (now - start)), global_step)
        sps = (global_step - interval_step) / (now - interval_start)
        writer.add_scalar("charts/interval_SPS", sps, global_step)
        print(f"global_step={global_step}, interval_SPS={sps:.0f}, td_rms={metrics[0]:.5f}, updates={metrics[-1]:.0f}")
        interval_start, interval_step = now, global_step

    if args.save_model:
        torch.save({
            "model": agent.state_dict(), "writer": direct.state_dict(),
            "obs_norm": {k: torch.from_numpy(getattr(obs_norm, k)) for k in ("means", "variances", "counts")},
            "global_step": global_step, "args": vars(args),
        }, Path(writer.log_dir) / f"{args.exp_name}.cleanrl_model")


def main():
    args = tyro.cli(Args)
    if min(args.log_interval, args.num_envs, args.env_threads) <= 0:
        raise ValueError("Logging interval, vector size and physics thread count must be positive")
    configure_runtime(matmul_precision="highest", allow_tf32=False)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    run = f"{args.env_id}__{args.exp_name}__{args.seed}__{int(time.time())}"
    with SummaryWriter(f"runs/{run}") as writer, closing(
        make_mujoco_vector_env(args.env_id, args.num_envs, num_threads=args.env_threads, run_name=run)
    ) as envs:
        writer.add_text("hyperparameters", "|param|value|\n|-|-|\n" + "\n".join(f"|{k}|{v}|" for k, v in vars(args).items()))
        train(args, envs, writer)


if __name__ == "__main__":
    main()

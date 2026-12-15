# Streaming mediated v2. Act immediately on each observed behavior gradient.
# Replace the provisional change with verified terminal credit at the boundary.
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
from cleanrl.shared.ppo_loop import gather_metrics
from cleanrl.shared.rollout_graph import RolloutStepGraph
from cleanrl.shared.runtime import configure_runtime
from cleanrl.shared.sampling import sample_beta_actions
from cleanrl.shared.staggered_envs import compute_phase_offsets, episode_horizon, run_phase_warmup
from cleanrl.shared.stream_mediated import StreamCredit, StreamMediated
from cleanrl.shared.timing import PhaseTimer
from cleanrl.shared.vector_norm import VectorObsNorm, VectorRewardNorm


@dataclass
class Args:
    exp_name: str = Path(__file__).stem
    seed: int = 1
    env_id: str = "HalfCheetah-v4"
    total_timesteps: int = 8_000_000
    num_envs: int = 128
    env_threads: int = 8
    gamma: float = 0.99
    learning_rate: float = 0.00035
    lifetime_steps: int = 8192
    """vector steps per writer update, with a shorter final block"""
    verify_steps: int = 1024
    """last vector steps in each block used for verification"""
    use_control: bool = True
    learn_rule: bool = True
    log_interval: int = 128
    """vector steps between scalar logs"""
    save_model: bool = False


METRICS = ("loss", "replay_error", "updates", "path_norm", "score_norm", "raw_mean")


class ProvisionalCredit(StreamCredit):
    """Change the next rule using observed behavior, never the write score."""

    def __init__(self, center, step_size):
        super().__init__(len(center), center.device)
        self.center = center
        self.step_size = step_size
        self.start = center.clone()
        self.response = torch.zeros_like(center)
        self.energy = torch.zeros_like(center)
        self.changes = center.new_zeros(())

    def tensors(self):
        return (*super().tensors(), self.response, self.energy, self.changes)

    @torch.no_grad()
    def reset(self):
        self.start.copy_(self.center)
        super().reset()

    @torch.no_grad()
    def add(self, score, path, before, immediate, slope):
        super().add(score, path, before, immediate, slope)
        # Conditional on realized writes the shift has no explicit dependence
        # on the block-start center. The location derivative stays identity.
        signal = slope * path
        self.response.add_(signal)
        self.energy.addcmul_(signal, signal)
        shift = self.step_size * torch.tanh(self.response / (self.energy.sqrt() + 1e-7))
        updated = self.start + shift
        self.changes.add_((updated != self.center).any())
        self.center.copy_(updated)


class OnlineWriter(StreamMediated):
    def __init__(self, agent, args, device):
        super().__init__(agent, args, device)
        self.credit = ProvisionalCredit(self.rule, self.outer.param_groups[0]["lr"] if self.learn else 0.)

    def capture_tensors(self):
        return (*super().capture_tensors(), self.rule)

    @torch.no_grad()
    def finish_block(self):
        offset = (self.rule - self.credit.start).norm()
        # Replace the provisional change instead of applying both.
        self.rule.copy_(self.credit.start)
        metrics = super().finish_block()
        metrics["stream/provisional_norm"] = offset
        metrics["stream/online_changes"] = self.credit.changes.clone()
        return metrics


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

    def __init__(self, agent, direct, policy, *, example=None):
        self.obs = policy.observations[0]
        self.native = policy.outputs["native"][0]
        n, width = self.obs.shape
        self.pinned = torch.zeros(n * (width + 4), pin_memory=True)
        self.gpu = torch.empty_like(self.pinned, device=self.obs.device)
        self.next_obs = self.pinned[:n * width].view(n, width).numpy()
        fields = self.pinned[n * width:].view(4, n).numpy()
        self.reward, self.terminated, self.truncated, self.raw_reward = fields
        if example is not None:
            self.stage(*example)
        self.direct = direct
        self.window = ReplayWindow()
        self.graph, = capture_steps(
            [self._step], optimizers=[], state_tensors=[*agent.parameters(), *direct.capture_tensors()]
        )

    @torch.enable_grad()
    def _step(self):
        self.gpu.copy_(self.pinned, non_blocking=True)
        next_obs = self.gpu[:self.obs.numel()].view_as(self.obs)
        reward, terminated, truncated, raw_reward = self.gpu[self.obs.numel():].view(4, -1).unbind()
        self.direct.step(self.obs, self.native, reward, next_obs, terminated.bool(), truncated.bool(), raw_reward)

    def stage(self, reward, next_obs, terminated, truncated, raw_reward):
        # The next policy's blocking action download completes this upload
        # before the host can touch the pinned storage again.
        np.copyto(self.next_obs, next_obs)
        np.copyto(self.reward, reward)
        np.copyto(self.terminated, terminated)
        np.copyto(self.truncated, truncated)
        np.copyto(self.raw_reward, raw_reward)

    def __call__(self, reward, next_obs, terminated, truncated, raw_reward):
        self.stage(reward, next_obs, terminated, truncated, raw_reward)
        self.window.replay(self.graph)


def train(args, envs, writer):
    device = torch.device("cuda")
    obs_shape = envs.single_observation_space.shape
    agent = Agent(envs).to(device)
    agent.normalize_matrices()
    direct = OnlineWriter(agent, args, device)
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
    update = None
    interval_reward = 0.0
    block_end = 0
    advance = make_rollout_step(envs)
    timer = PhaseTimer()
    interval_start, interval_step = time.perf_counter(), global_step
    for i in range(1, steps + 1):
        if i > block_end:
            length = min(args.lifetime_steps, steps - i + 1)
            block_end += length
            verify_length = min(length, args.verify_steps)
            verify_reward = 0.0
            direct.start_block(length)
        with timer.span("rollout"):
            action = policy.step(obs)
        if not np.isfinite(action).all():
            raise FloatingPointError("policy produced nonfinite actions")
        with timer.span("env", use_cuda=False):
            raw, raw_reward, terms, truncs, infos = advance(action)
        with timer.span("normalize", use_cuda=False):
            reward = rew_norm.normalize(raw_reward, terms)
            obs, transition = obs_norm.normalize_step(raw, terms, truncs, infos)
        fields = (reward, transition, terms, truncs, raw_reward)
        if update is None:
            # Warm capture on a real transition. capture_steps restores parameters,
            # writer state and RNG before the single replay that consumes it.
            update = OnlineUpdate(agent, direct, policy, example=fields)
        with timer.span("update"):
            update(*fields)
        global_step += args.num_envs
        raw_sum = float(raw_reward.sum(dtype=np.float64))
        interval_reward += raw_sum
        if i > block_end - verify_length:
            verify_reward += raw_sum
        if i == block_end:
            with timer.span("verify"):
                credit = direct.finish_block()
            writer.add_scalar("charts/verification_reward", verify_reward / (verify_length * args.num_envs), global_step)
            if credit:
                for key, value in gather_metrics(credit).items():
                    writer.add_scalar(key, value, global_step)
        for lane, info in enumerate(infos.get("final_info", ())):
            if info and "episode" in info:
                if suppress[lane]:
                    suppress[lane] = False
                    continue
                ret = float(info["episode"]["r"])
                writer.add_scalar("charts/episodic_return", ret, global_step)
                writer.add_scalar("charts/episodic_length", float(info["episode"]["l"]), global_step)
                print(f"global_step={global_step}, episodic_return={ret}")

        if i % args.log_interval and i != block_end:
            continue
        metrics = direct.metrics.detach().cpu().numpy()
        if not np.isfinite(metrics).all():
            raise FloatingPointError(f"nonfinite writer metrics at {global_step}: {metrics}")
        for key, value in zip(METRICS, metrics, strict=True):
            writer.add_scalar(f"stream/{key}", value, global_step)
        writer.add_scalar("charts/raw_reward", interval_reward / (global_step - interval_step), global_step)
        interval_reward = 0.0
        for phase, stats in timer.summary().items():
            writer.add_scalar(f"timing/{phase}_s", stats["total_s"], global_step)
        timer.reset()
        now = time.perf_counter()
        writer.add_scalar("charts/SPS", int(global_step / (now - start)), global_step)
        sps = (global_step - interval_step) / (now - interval_start)
        writer.add_scalar("charts/interval_SPS", sps, global_step)
        print(f"global_step={global_step}, interval_SPS={sps:.0f}, loss={metrics[0]:.5f}, updates={metrics[2]:.0f}")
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
    if not 1 <= args.verify_steps <= args.lifetime_steps:
        raise ValueError("Verification length must be positive and fit within a block")
    if not np.isfinite(args.learning_rate) or args.learning_rate <= 0:
        raise ValueError("Learning rate must be positive")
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

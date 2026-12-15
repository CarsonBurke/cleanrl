# Weight Bellman v5. Fit the scalar critic with optional derivative supervision.
# Save live post-update states for paired physics forks without replaying training.
import random
import time
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import tyro
from torch.utils.tensorboard import SummaryWriter

from cleanrl.shared.graph_step import ReplayWindow, capture_steps
from cleanrl.shared.mujoco_env import make_mujoco_vector_env, make_rollout_step
from cleanrl.shared.rollout_graph import RolloutStepGraph
from cleanrl.shared.runtime import configure_runtime
from cleanrl.shared.staggered_envs import compute_phase_offsets, episode_horizon, run_phase_warmup
from cleanrl.shared.timing import PhaseTimer
from cleanrl.shared.vector_norm import VectorObsNorm, VectorRewardNorm
from cleanrl.shared.weight_bellman_v5 import ScalarWeightBellman
from scripts.audit_sepclip_physics import integration_state


AUDIT_UPDATES = (512, 1536, 3072)
AUDIT_LANES = 96
AUDIT_HORIZON = 512


@dataclass
class Args:
    exp_name: str = Path(__file__).stem
    seed: int = 1
    env_id: str = "HalfCheetah-v4"
    total_timesteps: int = 8_000_000
    num_envs: int = 256
    env_threads: int = 8
    gamma: float = 0.99
    derivative_weight: float = 1.0
    batch_size: int = 512
    capacity: int = 131072
    exploration: float = 0.15
    radius: float = .003
    calibration_steps: int = 256
    writer_lr: float = 0.0001
    critic_lr: float = 0.0003
    retention: float = 0.94
    tau: float = 0.01
    log_interval: int = 128
    """vector steps between scalar logs"""
    save_model: bool = True


def make_policy(learner, num_envs, obs_shape, device):
    def sample(obs):
        action = learner.act(obs)
        return {"action": action, "executed": action}

    return RolloutStepGraph(sample, 1, num_envs, obs_shape, device)


class OnlineUpdate:
    """One pinned upload and one captured update per real vector step."""

    def __init__(self, learner, policy, example):
        self.obs = policy.observations[0]
        self.action = policy.outputs["executed"][0]
        n, width = self.obs.shape
        self.pinned = torch.zeros(n * (width + 3), pin_memory=True)
        self.gpu = torch.empty_like(self.pinned, device=self.obs.device)
        self.next_obs = self.pinned[:n * width].view(n, width).numpy()
        self.reward, self.terminated, self.truncated = self.pinned[n * width:].view(3, n).numpy()
        self.stage(*example)
        self.learner = learner
        self.window = ReplayWindow()
        self.graph, = capture_steps(
            [self._step], optimizers=learner.optimizers, state_tensors=learner.capture_tensors()
        )

    @torch.enable_grad()
    def _step(self):
        self.gpu.copy_(self.pinned, non_blocking=True)
        next_obs = self.gpu[:self.obs.numel()].view_as(self.obs)
        reward, terminated, truncated = self.gpu[self.obs.numel():].view(3, -1).unbind()
        self.learner.step(self.obs, self.action, reward, next_obs, terminated.bool(), truncated.bool())

    def stage(self, reward, next_obs, terminated, truncated):
        # The next policy's blocking action download completes this upload
        # before the host can touch the pinned storage again.
        np.copyto(self.next_obs, next_obs)
        np.copyto(self.reward, reward)
        np.copyto(self.terminated, terminated)
        np.copyto(self.truncated, truncated)

    def __call__(self, reward, next_obs, terminated, truncated):
        self.stage(reward, next_obs, terminated, truncated)
        self.window.replay(self.graph)


@torch.no_grad()
def save_audit_state(path, learner, envs, obs, obs_norm, rew_norm, step):
    """Match scripts/weight_belief/audit_hc.py's lane selection and state schema."""
    # Select by episode age alone so all forks can run without an autoreset.
    valid = np.flatnonzero(envs._episode_lengths + AUDIT_HORIZON < 1000)
    if len(valid) < AUDIT_LANES:
        raise ValueError(f"Need {AUDIT_LANES} timeout-free lanes for paired physics, got {len(valid)}")
    rows = valid[np.linspace(0, len(valid) - 1, AUDIT_LANES, dtype=int)]
    state = {
        "args": vars(learner.args).copy(),
        "w": learner.w[rows].cpu(),
        "obs": obs[rows].copy(),
        "physics": np.stack([integration_state(envs._bases[j]) for j in rows]),
        "target": learner.target.state_dict(),
        "target_writer": learner.target_writer.state_dict(),
        "step": step,
        "rows": rows,
        "age": envs._episode_lengths[rows].copy(),
    }
    for key, norm in (("obs_norm", obs_norm), ("rew_norm", rew_norm)):
        state[key] = {
            name: getattr(norm, name)[rows].copy()
            for name in ("means", "variances", "counts", "returns") if hasattr(norm, name)
        }
    torch.save(state, path)


def train(args, envs, writer):
    device = torch.device("cuda")
    obs_shape = envs.single_observation_space.shape
    learner = ScalarWeightBellman(obs_shape[0], envs.single_action_space.shape[0], args, device)
    policy = make_policy(learner, args.num_envs, obs_shape, device)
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
    learner.reset()
    update = None
    interval_reward = 0.0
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
        fields = (reward, transition, terms, truncs)
        if update is None:
            # Capture on the first actual transition. Warmup changes neither
            # training state nor the generator seen by the first real replay.
            update = OnlineUpdate(learner, policy, fields)
        with timer.span("update"):
            update(*fields)
        interval_reward += float(raw_reward.sum(dtype=np.float64))
        global_step += args.num_envs
        if args.env_id == "HalfCheetah-v4" and i in AUDIT_UPDATES and np.count_nonzero(
            envs._episode_lengths + AUDIT_HORIZON < horizon
        ) >= AUDIT_LANES:
            save_audit_state(
                Path(writer.log_dir) / f"state_{i}.pt", learner, envs, obs, obs_norm, rew_norm, global_step
            )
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
        metrics = learner.metrics.detach().cpu().numpy()
        if not np.isfinite(metrics).all():
            raise FloatingPointError(f"nonfinite learner metrics at {global_step}: {metrics}")
        for key, value in zip(learner.metric_names, metrics, strict=True):
            writer.add_scalar(key, value, global_step)
        writer.add_scalar("charts/raw_reward", interval_reward / (global_step - interval_step), global_step)
        writer.add_scalar("charts/updates", i, global_step)
        interval_reward = 0.0
        for phase, stats in timer.summary().items():
            writer.add_scalar(f"timing/{phase}_s", stats["total_s"], global_step)
        timer.reset()
        now = time.perf_counter()
        writer.add_scalar("charts/SPS", int(global_step / (now - start)), global_step)
        sps = (global_step - interval_step) / (now - interval_start)
        writer.add_scalar("charts/interval_SPS", sps, global_step)
        print(f"global_step={global_step}, interval_SPS={sps:.0f}, updates={i}")
        interval_start, interval_step = now, global_step

    if args.save_model:
        torch.save({
            "learner": learner.state_dict(),
            "obs_norm": {k: torch.from_numpy(getattr(obs_norm, k)) for k in ("means", "variances", "counts")},
            "global_step": global_step, "args": vars(args),
        }, Path(writer.log_dir) / f"{args.exp_name}.cleanrl_model")


def main():
    args = tyro.cli(Args)
    if min(args.log_interval, args.num_envs, args.env_threads) <= 0:
        raise ValueError("Logging interval, vector size and physics thread count must be positive")
    if min(args.batch_size, args.capacity) <= 0 or args.capacity < args.num_envs:
        raise ValueError("Positive batch size and replay space for at least one vector step required")
    if not np.isfinite(args.exploration) or args.exploration <= 0:
        raise ValueError("Warmup requires positive exploration")
    if not np.isfinite(args.derivative_weight) or args.derivative_weight < 0:
        raise ValueError("Derivative weight must be finite and nonnegative")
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

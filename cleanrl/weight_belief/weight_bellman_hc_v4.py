# Weight Bellman v4. Six scalar Beta policies on the action box.
# Replay and live actions use the same distribution. Differentiate through
# the sampled action only, and add the fixed-action continuation slope.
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
from cleanrl.shared.weight_bellman import WeightBellman, features
from torch.nn import functional as F


@dataclass
class Args:
    exp_name: str = Path(__file__).stem
    seed: int = 1
    env_id: str = "HalfCheetah-v4"
    total_timesteps: int = 8_000_000
    num_envs: int = 256
    env_threads: int = 8
    gamma: float = 0.99
    recursive: bool = True
    decay: float = .1
    batch_size: int = 512
    capacity: int = 131072
    concentration_bias: float = 2.0
    writer_lr: float = 0.0003
    critic_lr: float = 0.0003
    retention: float = 0.94
    tau: float = 0.01
    log_interval: int = 128
    """vector steps between scalar logs"""
    save_model: bool = True


def beta_policy(obs, w, bias):
    logits = 2 * (w * features(obs)[:, None, :]).sum(-1)
    return torch.distributions.Beta(1 + F.softplus(bias + logits),
                                    1 + F.softplus(bias - logits), validate_args=False)


class BetaWeightBellman(WeightBellman):
    def __init__(self, obs_dim, act_dim, args, device):
        super().__init__(obs_dim, act_dim, args, device)
        matrices = [p for p in self.writer.parameters() if p.ndim == 2]
        biases = [p for p in self.writer.parameters() if p.ndim != 2]
        self.opt_w = torch.optim.AdamW(
            [{"params": matrices, "weight_decay": args.decay}, {"params": biases, "weight_decay": 0.}],
            lr=args.writer_lr, fused=True)
        self.optimizers = [self.opt_q, self.opt_w]


    @torch.no_grad()
    def act(self, obs):
        return 2 * beta_policy(obs, self.w, self.args.concentration_bias).sample() - 1

    @torch.enable_grad()
    def _continuation(self, obs, w):
        fixed = w.detach()
        control = fixed.requires_grad_()
        action = 2 * beta_policy(obs, control, self.args.concentration_bias).rsample() - 1
        q1, q2, h = self.target(obs, fixed.detach(), action)
        q = torch.minimum(q1, q2)
        local, = torch.autograd.grad(q.sum(), control)
        return q.detach(), local, h.detach()

    @torch.enable_grad()
    def step(self, obs, action, reward, next_obs, terminated, truncated):
        s, a, r, nxt, done, w = self._experience(obs, action, reward, next_obs, terminated, truncated)
        with torch.no_grad():
            future, retain = self.target_writer(w, s, a, r, nxt)
        q_next, local_next, h_next = self._continuation(nxt, future)
        q_target = r + self.args.gamma * (~done) * q_next
        h_target = self.args.gamma * (~done)[:, None, None] * retain * (local_next + h_next)
        self.opt_q.zero_grad(set_to_none=False)
        q1, q2, h = self.critic(s, w, a)
        q_loss = F.mse_loss(q1, q_target) + F.mse_loss(q2, q_target)
        h_loss = F.mse_loss(h, h_target)
        prediction = self.critic.predict(torch.cat((s, a), 1))
        p_loss = F.smooth_l1_loss(prediction, torch.cat((nxt - s, r[:, None]), 1))
        (q_loss + h_loss + p_loss).backward()
        self.opt_q.step()

        # Train the rule on actual updated weights, not on the slow target
        # writer's proposals. There is no backpropagation through earlier steps.
        self.opt_w.zero_grad(set_to_none=False)
        proposal, rho = self.writer(w, s, a, r, nxt)
        _, local, tail = self._continuation(nxt, proposal)
        credit = local + tail if self.args.recursive else local
        objective = ((proposal * credit).sum((1, 2)) * (~done)).mean() * self.args.gamma
        (-objective).backward()
        torch.nn.utils.clip_grad_norm_(self.writer.parameters(), .5, foreach=True)
        self.opt_w.step()
        with torch.no_grad():
            torch._foreach_lerp_(self.slow, self.live, self.args.tau)
            self.metrics.copy_(torch.stack((
                q_loss, h_loss, p_loss, rho.mean(), self.w.square().mean().sqrt(),
                local.square().mean().sqrt(), tail.square().mean().sqrt(),
                F.cosine_similarity(local.flatten(1), tail.flatten(1), dim=1).mean(),
                (proposal - w).square().mean().sqrt(), q1.mean(), self.count.float(),
            )))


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


def train(args, envs, writer):
    device = torch.device("cuda")
    obs_shape = envs.single_observation_space.shape
    learner = BetaWeightBellman(obs_shape[0], envs.single_action_space.shape[0], args, device)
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
        writer.add_scalar("writer/weight_saturation", (learner.w.abs() > 1.98).float().mean(), global_step)
        writer.add_scalar("writer/action_saturation", (update.action.abs() > .99).float().mean(), global_step)
        writer.add_scalar("writer/matrix_norm", torch.cat([p.detach().flatten() for p in learner.writer.parameters()
                                                          if p.ndim == 2]).norm(), global_step)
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

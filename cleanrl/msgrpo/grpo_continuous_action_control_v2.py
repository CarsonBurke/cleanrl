# Base Modern GRPO Control v2 — Fast + Unnormalized Advantages + Configurable Actor Width.
#
# Addresses the two Stage 1 control confounds identified in cleanrl/msgrpo/FAMILY.md:
# 1. No per-batch advantage std normalization (`--no-norm-adv` default): scales raw rewards
#    with batch-frozen PooledRewardNorm (matching sepclip_control's --no-norm-adv regime),
#    eliminating both the 3x hotter early KL (0.055 vs 0.024) and per-batch noise amplification.
# 2. Configurable `--actor-width` (e.g., 64 vs 128, with sqrt(width) hypersphere scaling):
#    eliminates the 64-wide capacity confound when comparing against recurrent memory variants.
# 3. Built on cleanrl/msgrpo/fast_ops.py (FastMCAdvantageEngine + C11 FastBatchSnapshotObsNorm).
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
import torch.optim as optim
import tyro
from torch.distributions import Beta
from torch.utils.tensorboard import SummaryWriter

from cleanrl.msgrpo.fast_ops import (
    BatchSnapshotRewardNorm,
    FastBatchSnapshotObsNorm,
    FastMCAdvantageEngine,
)
from cleanrl.msgrpo.grpo_continuous_action_control_v1 import (
    compute_clip_bounds,
    grpo_loss,
    layer_init,
    make_training_env,
)
from cleanrl.shared.host_actor import SiTUGLUBranch, init_situglu_branch
from cleanrl.shared.host_graph import make_host_mirror
from cleanrl.shared.ppo_loop import device_minibatches, gather_metrics
from cleanrl.shared.rollout_graph import graph_compile
from cleanrl.shared.rollout_transfer import RolloutTransfer
from cleanrl.shared.runtime import configure_runtime
from cleanrl.shared.sampling import make_beta_sampler
from cleanrl.shared.staggered_envs import episode_horizon
from cleanrl.shared.timing import PhaseTimer


@dataclass
class Args:
    exp_name: str = os.path.basename(__file__)[: -len(".py")]
    seed: int = 1
    torch_deterministic: bool = True
    cuda: bool = True
    capture_video: bool = False
    save_model: bool = False

    env_id: str = "HalfCheetah-v4"
    total_timesteps: int = 8000000
    learning_rate: float = 0.0024
    num_envs: int = 16
    num_steps: int = 1000
    anneal_lr: bool = True
    gamma: float = 0.99
    norm_adv: bool = False
    """default False: use batch-frozen PooledRewardNorm instead of dividing by per-batch adv std"""
    actor_width: int = 128
    """hidden width of ResidualMLP (64 matches sepclip_control; 128 removes width confound)"""
    trajectory_level_adv: bool = False
    num_minibatches: int = 1
    update_epochs: int = 10
    clip_mode: str = "ripo_upper"
    isometric_rms: float = 0.3
    ripo_max_ratio: float = 1.6
    clip_coef: float = 0.2
    clip_coef_upper: float = 0.28
    ent_coef: float = 0.0
    max_grad_norm: float = 0.5
    target_kl: float | None = None

    env_backend: str = "auto"
    env_threads: int = 2
    compile: bool = True
    compile_mode: str = "reduce-overhead"
    non_blocking_transfers: bool = False

    batch_size: int = 0
    minibatch_size: int = 0
    num_iterations: int = 0


class ScalableResidualMLP(nn.Module):
    """ResidualMLP generalized cleanly to width W with sqrt(W) hypersphere scaling."""

    def __init__(self, observation_dim: int, output_dim: int, output_std: float, width: int = 64):
        super().__init__()
        self.width = int(width)
        self.scale = math.sqrt(float(width))

        def stage(in_dim):
            return nn.Sequential(init_situglu_branch(SiTUGLUBranch(in_dim, self.width)))

        self.first = stage(observation_dim)
        self.second = stage(self.width)
        self.head = nn.Sequential(layer_init(nn.Linear(self.width, output_dim), std=output_std))
        self.readout_gain = nn.Parameter(torch.ones(output_dim))

    def forward(self, x: torch.Tensor):
        h = F.normalize(self.first(x), p=2, dim=-1)
        branch = F.normalize(self.second(self.scale * h), p=2, dim=-1)
        return self.readout_gain * self.head(self.scale * F.normalize(h + branch, p=2, dim=-1))


class ScalableResidualHostMirror:
    def __init__(self, actor: ScalableResidualMLP, num_envs: int):
        self.actor = actor
        self.scale = np.float32(actor.scale)
        self.first = make_host_mirror(actor.first, num_envs)
        self.second = make_host_mirror(actor.second, num_envs)
        self.head = make_host_mirror(actor.head, num_envs)
        self.hidden = np.empty((num_envs, actor.width), dtype=np.float32)
        self.branch = np.empty_like(self.hidden)
        self.squared = np.empty_like(self.hidden)
        self.norm = np.empty((num_envs, 1), dtype=np.float32)
        self.readout_gain = np.empty(actor.readout_gain.numel(), dtype=np.float32)
        self.refresh()

    def refresh(self):
        self.first.refresh()
        self.second.refresh()
        self.head.refresh()
        np.copyto(self.readout_gain, self.actor.readout_gain.detach().cpu().numpy())

    def _normalize(self, values):
        np.multiply(values, values, out=self.squared)
        np.sum(self.squared, axis=1, keepdims=True, out=self.norm)
        np.sqrt(self.norm, out=self.norm)
        np.maximum(self.norm, np.float32(1e-12), out=self.norm)
        np.divide(values, self.norm, out=values)

    def __call__(self, observations):
        np.copyto(self.hidden, self.first(observations))
        self._normalize(self.hidden)
        np.multiply(self.hidden, self.scale, out=self.branch)
        np.copyto(self.branch, self.second(self.branch))
        self._normalize(self.branch)
        np.add(self.hidden, self.branch, out=self.hidden)
        self._normalize(self.hidden)
        np.multiply(self.hidden, self.scale, out=self.hidden)
        output = self.head(self.hidden)
        np.multiply(output, self.readout_gain, out=output)
        return output


class ActorOnlyAgentV2(nn.Module):
    def __init__(self, envs, actor_width: int = 128):
        super().__init__()
        space = envs.single_action_space
        low, high = np.asarray(space.low), np.asarray(space.high)
        self.action_shape = tuple(space.shape)
        self.action_dim = int(np.prod(space.shape))
        obs_dim = int(np.prod(envs.single_observation_space.shape))
        self.register_buffer("action_low", torch.as_tensor(low.reshape(-1).copy(), dtype=torch.float32))
        self.register_buffer("action_high", torch.as_tensor(high.reshape(-1).copy(), dtype=torch.float32))
        self.register_buffer("action_scale", self.action_high - self.action_low)
        self.register_buffer("log_action_scale", self.action_scale.log())
        self.actor = ScalableResidualMLP(obs_dim, 2 * self.action_dim, output_std=0.01, width=actor_width)

    @torch.no_grad()
    def normalize_matrices(self):
        for stage in (self.actor.first, self.actor.second):
            branch = stage[0]
            for weight, dim in ((branch.gate.weight, 1), (branch.up.weight, 1), (branch.down.weight, 0)):
                weight.div_(torch.linalg.vector_norm(weight, dim=dim, keepdim=True))
        weight = self.actor.head[0].weight
        weight.div_(torch.linalg.vector_norm(weight, dim=1, keepdim=True))

    def get_policy(self, x):
        alpha, beta = (F.softplus(self.actor(x)) + 1.0).chunk(2, dim=-1)
        return alpha, beta

    def action_logprob(self, alpha, beta, native_action):
        distribution = Beta(alpha, beta, validate_args=False)
        return (distribution.log_prob(native_action) - self.log_action_scale).sum(-1)


def validate_args(args: Args) -> Args:
    args.batch_size = args.num_envs * args.num_steps
    args.minibatch_size = args.batch_size // args.num_minibatches
    if args.minibatch_size == 0 or args.actor_width <= 0 or not args.cuda:
        raise ValueError("invalid arguments")
    if args.env_id == "HalfCheetah-v4" and args.num_steps < episode_horizon(args.env_id):
        raise ValueError("HalfCheetah-v4 full-MC GRPO requires num_steps >= 1000")
    return args


def main():
    args = validate_args(tyro.cli(Args))
    configure_runtime(cudnn_deterministic=args.torch_deterministic,
                      matmul_precision="highest", allow_tf32=False)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda")
    horizon = episode_horizon(args.env_id)
    warmup_transitions = args.num_envs * horizon
    args.num_iterations = (args.total_timesteps - warmup_transitions) // args.batch_size

    run_name = f"{args.env_id}__{args.exp_name}__{args.seed}__{int(time.time())}"
    writer = SummaryWriter(f"runs/{run_name}")
    resources = ExitStack()
    resources.callback(writer.close)
    try:
        writer.add_text("hyperparameters", "|param|value|\n|-|-|\n" +
                        "\n".join(f"|{k}|{v}|" for k, v in vars(args).items()))
        envs = make_training_env(args, run_name)
        resources.callback(envs.close)
        agent = ActorOnlyAgentV2(envs, actor_width=args.actor_width).to(device)
        normalize_matrices = agent.normalize_matrices
        if args.compile:
            normalize_matrices = torch.compile(normalize_matrices, fullgraph=True,
                                               options={"triton.cudagraphs": False})
        normalize_matrices()
        optimizer = optim.Adam(agent.parameters(), lr=args.learning_rate, eps=1e-5, fused=True)
        actor_params = tuple(agent.actor.parameters())

        def rollout_statistics(observations, native):
            alpha, beta = agent.get_policy(observations)
            return alpha, beta, agent.action_logprob(alpha, beta, native)

        def loss_model(observations, native, old_logprobs, lo, hi, adv, valid):
            return grpo_loss(agent, observations, native, old_logprobs, lo, hi, adv, valid, args)

        if args.compile:
            rollout_statistics = graph_compile(rollout_statistics)
            loss_model = torch.compile(loss_model, mode=args.compile_mode, fullgraph=True, dynamic=False)

        obs_shape = envs.single_observation_space.shape
        host_actor = ScalableResidualHostMirror(agent.actor, args.num_envs)
        action_low, action_high = (b.cpu().numpy() for b in (agent.action_low, agent.action_high))
        sampler = np.random.default_rng(args.seed)
        sample_actions = make_beta_sampler(args.num_envs, agent.action_dim, action_low, action_high)

        def act(observations):
            native, action = sample_actions(host_actor(observations), sampler)
            return native, action.reshape((args.num_envs,) + agent.action_shape)

        transfer = RolloutTransfer(
            args.num_steps, args.num_envs, obs_shape, device,
            non_blocking=args.non_blocking_transfers,
            fields={"raw_observations": obs_shape, "native_actions": (agent.action_dim,)},
        )
        resources.callback(transfer.close)
        obs_norm = FastBatchSnapshotObsNorm(args.num_envs, obs_shape, device)
        rew_norm = BatchSnapshotRewardNorm(args.num_envs, args.gamma) if not args.norm_adv else None
        mc_engine = FastMCAdvantageEngine(args.num_steps, args.num_envs, args.gamma, device)
        shuffle_generator = torch.Generator(device=device).manual_seed(args.seed)
        max_updates = args.update_epochs * ((args.batch_size + args.minibatch_size - 1) // args.minibatch_size)
        update_metrics = torch.empty((max_updates, 6), device=device)
        grad_norms = torch.empty(max_updates, device=device)
        timer = PhaseTimer()
        start_time = time.perf_counter()

        raw_obs, _ = envs.reset(seed=args.seed)
        warm_obs = obs_norm.warmup_step(raw_obs)
        for _ in range(horizon):
            _, warm_action = act(warm_obs)
            raw_obs, warm_rew, terms, truncs, infos = envs.step(warm_action)
            if rew_norm is not None:
                rew_norm.warmup_step(warm_rew, terms)
            warm_obs = obs_norm.warmup_step(raw_obs, terms, truncs, infos)
        obs_norm.snapshot()
        if rew_norm is not None:
            rew_norm.snapshot()
        global_step = warmup_transitions
        raw_next_obs, _ = envs.reset(seed=args.seed + 1)
        writer.add_scalar("timing/warmup_s", time.perf_counter() - start_time, global_step)
        interval_start, interval_step = time.perf_counter(), global_step
        fixed_horizon_sync = args.env_id == "HalfCheetah-v4" and args.num_steps == horizon

        for iteration in range(1, args.num_iterations + 1):
            if args.anneal_lr:
                optimizer.param_groups[0]["lr"] = (1.0 - (iteration - 1.0) / args.num_iterations) * args.learning_rate
            host_actor.refresh()
            if not fixed_horizon_sync and iteration > 1:
                raw_next_obs, _ = envs.reset(seed=args.seed + iteration)

            for step in range(args.num_steps):
                with timer.span("rollout", use_cuda=False):
                    raw_step = raw_next_obs
                    obs_step = obs_norm.transform_np(raw_step)
                    native, host_action = act(obs_step)
                with timer.span("env", use_cuda=False):
                    raw_next_obs, raw_reward, terms, truncs, infos = envs.step(host_action)
                with timer.span("normalize_transfer", use_cuda=False):
                    transfer.push(step, raw_reward, terms, truncs, raw_observations=raw_step, native_actions=native)
                global_step += args.num_envs
                for info in infos.get("final_info", ()):
                    if info and "episode" in info:
                        ep_r = float(info["episode"]["r"])
                        print(f"global_step={global_step}, episodic_return={ep_r}")
                        writer.add_scalar("charts/episodic_return", ep_r, global_step)
                        writer.add_scalar("charts/episodic_length", float(info["episode"]["l"]), global_step)

            with timer.span("mc_adv"), torch.no_grad():
                batch = transfer.upload()
                b_obs = obs_norm.transform_torch(batch.fields["raw_observations"].flatten(0, 1))
                b_native = batch.fields["native_actions"].flatten(0, 1)
                b_alpha, b_beta, b_logprobs = rollout_statistics(b_obs, b_native)
                b_lo, b_hi = compute_clip_bounds(b_alpha, b_beta, b_native, args)
                scaled_rew = rew_norm.scale_rewards_torch(batch.rewards) if rew_norm is not None else batch.rewards
                advantages, returns, valid_mask, _, _ = mc_engine.compute(
                    scaled_rew, batch.terminations, batch.truncations,
                    trajectory_level_adv=args.trajectory_level_adv,
                    is_fixed_sync=fixed_horizon_sync,
                    norm_adv=args.norm_adv,
                )
                b_advantages = advantages.flatten().clone()
                b_valid = valid_mask.flatten().clone()
                adv_std_logged = b_advantages.std(unbiased=False)

            updates = 0
            with timer.span("update"):
                for _ in range(args.update_epochs):
                    for indices in device_minibatches(args.batch_size, args.minibatch_size, device, shuffle_generator):
                        if args.compile:
                            torch.compiler.cudagraph_mark_step_begin()
                        loss, metrics = loss_model(
                            b_obs[indices], b_native[indices], b_logprobs[indices],
                            b_lo[indices], b_hi[indices], b_advantages[indices], b_valid[indices],
                        )
                        optimizer.zero_grad(set_to_none=True)
                        loss.backward()
                        grad_norms[updates] = nn.utils.clip_grad_norm_(actor_params, args.max_grad_norm, foreach=True)
                        optimizer.step()
                        normalize_matrices()
                        update_metrics[updates].copy_(metrics)
                        updates += 1

            obs_norm.commit_batch(transfer._host_extra["raw_observations"])
            obs_norm.snapshot()
            if rew_norm is not None:
                rew_norm.commit_batch(transfer._host_fields[0], transfer._host_fields[1])
                rew_norm.snapshot()

            last = update_metrics[updates - 1]
            logged = gather_metrics({
                "losses/policy_loss": last[0],
                "losses/entropy": last[1],
                "losses/old_approx_kl": last[2],
                "losses/approx_kl": last[3],
                "losses/clipfrac": update_metrics[:updates, 4].mean(),
                "losses/upper_clipfrac": update_metrics[:updates, 5].mean(),
                "grad/actor_preclip_norm": grad_norms[:updates].mean(),
                "mc/adv_std": adv_std_logged,
            })
            for name, val in logged.items():
                writer.add_scalar(name, val, global_step)
            now = time.perf_counter()
            writer.add_scalar("charts/SPS", int(global_step / (now - start_time)), global_step)
            writer.add_scalar("charts/interval_SPS", (global_step - interval_step) / (now - interval_start), global_step)
            for phase, timing in timer.summary().items():
                writer.add_scalar(f"timing/{phase}_s", timing["total_s"], global_step)
            timer.reset()
            print(f"SPS: {int(global_step / (time.perf_counter() - start_time))}")
            interval_start, interval_step = time.perf_counter(), global_step

        transfer.close()
        envs.close()
    finally:
        resources.close()


if __name__ == "__main__":
    main()

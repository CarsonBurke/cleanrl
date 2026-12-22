# Shared-start GRPO control for fixed-horizon HalfCheetah.
# Each reset state seeds several independently sampled episodes. Subtract the
# same-age peer return within that group to remove reset-state difficulty.
# Keep g099's reward-to-go, global advantage scale, Beta actor and RIPO loss
# to isolate the change in sampling and baseline. Use 4x4 or 2x8 at 16 envs.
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

from cleanrl.shared.fisher_leverage import beta_fisher_leverage
from cleanrl.shared.host_actor import SiTUGLUBranch, init_situglu_branch
from cleanrl.shared.host_graph import make_host_mirror
from cleanrl.shared.mujoco_env import make_mujoco_vector_env
from cleanrl.shared.ppo_loop import device_minibatches, gather_metrics
from cleanrl.shared.rollout_graph import graph_compile
from cleanrl.shared.rollout_transfer import RolloutTransfer
from cleanrl.shared.runtime import configure_runtime
from cleanrl.shared.sampling import make_beta_sampler, sample_beta_actions
from cleanrl.shared.staggered_envs import episode_horizon
from cleanrl.shared.timing import PhaseTimer
from cleanrl.shared.vector_norm import PooledObsNorm

SAMPLE_EPS = 1e-6
NATIVE_TASKS = frozenset(("HalfCheetah-v4", "Hopper-v4", "Walker2d-v4"))


@dataclass
class Args:
    exp_name: str = os.path.basename(__file__)[: -len(".py")]
    """the name of this experiment"""
    seed: int = 1
    """seed of the experiment"""
    torch_deterministic: bool = True
    """if toggled, `torch.backends.cudnn.deterministic=False`"""
    cuda: bool = True
    """if toggled, cuda will be enabled by default"""
    track: bool = False
    """if toggled, this experiment will be tracked with Weights and Biases"""
    wandb_project_name: str = "cleanRL"
    """the wandb's project name"""
    wandb_entity: str | None = None
    """the entity (team) of wandb's project"""
    capture_video: bool = False
    """whether to capture videos of the agent performances (check out `videos` folder)"""
    save_model: bool = False
    """whether to save model into the `runs/{run_name}` folder"""
    upload_model: bool = False
    """whether to upload the saved model to huggingface"""
    hf_entity: str = ""
    """the user or org name of the model repository from the Hugging Face Hub"""

    # Algorithm specific arguments
    env_id: str = "HalfCheetah-v4"
    """the id of the environment"""
    total_timesteps: int = 8000000
    """total timesteps of the experiments"""
    learning_rate: float = 0.0024
    """the learning rate of the optimizer"""
    num_envs: int = 16
    """total parallel environments, across all reset groups"""
    group_size: int = 4
    """independent episodes sampled from each reset state"""
    num_steps: int = 1000
    """steps per rollout, equal to the HalfCheetah episode horizon"""
    anneal_lr: bool = True
    """Toggle learning rate annealing for policy network"""
    gamma: float = 0.99
    """discount factor for full Monte Carlo returns (1.0 = undiscounted full MC)"""
    trajectory_level_adv: bool = False
    """if True, use flat episode return R_e across all steps instead of causal reward-to-go G_{e,t}"""
    num_minibatches: int = 1
    """the number of mini-batches"""
    update_epochs: int = 10
    """the K epochs to update the policy"""
    clip_mode: str = "ripo_upper"
    """policy clip mode: ripo_upper | ripo_sym | asymclip"""
    isometric_rms: float = 0.3
    """RMS per-sample RIPO log-ratio bound; delta = isometric_rms^2 / (2 * action_dim)"""
    ripo_max_ratio: float = 1.6
    """hard cap on upper RIPO ratio to prevent tail-outlier hijacking under noisy MC"""
    clip_coef: float = 0.2
    """lower policy ratio clipping coefficient (r >= 1 - clip_coef)"""
    clip_coef_upper: float = 0.28
    """upper policy ratio clipping coefficient (used when clip_mode == asymclip)"""
    ent_coef: float = 0.0
    """coefficient of the entropy"""
    max_grad_norm: float = 0.5
    """the maximum norm for actor gradient clipping"""
    target_kl: float | None = None
    """optional target KL divergence early-stop threshold"""

    # Execution controls
    env_backend: str = "auto"
    """native for supported v4 MuJoCo; sync for other continuous environments"""
    env_threads: int = 2
    """maximum physics threads per run"""
    compile: bool = True
    """compile policy statistics and GRPO loss"""
    compile_mode: str = "reduce-overhead"
    """PyTorch compilation mode for fixed-shape paths"""
    non_blocking_transfers: bool = False
    """opt into event-protected asynchronous pinned transfers"""

    # to be filled in runtime
    batch_size: int = 0
    minibatch_size: int = 0
    num_iterations: int = 0


def layer_init(layer, std=np.sqrt(2), bias_const=0.0):
    torch.nn.init.orthogonal_(layer.weight, std)
    if layer.bias is not None:
        torch.nn.init.constant_(layer.bias, bias_const)
    return layer


class BatchSnapshotObsNorm:
    """Batch-frozen snapshot wrapper around PooledObsNorm.

    Keeps one physical observation coordinate frame across all envs for the
    entire rollout and update, then commits all raw observations at batch end
    using exact Chan parallel-moment merging into PooledObsNorm.
    """

    def __init__(self, num_envs, obs_shape, device, epsilon=1e-8, clip=10.0):
        self.pooled = PooledObsNorm(num_envs, obs_shape, epsilon=epsilon, clip=clip)
        self.obs_shape = tuple(obs_shape)
        self.device = torch.device(device)
        self.clip = float(clip)
        self.epsilon = float(epsilon)
        self.snap_mean_np = np.zeros(self.obs_shape, dtype=np.float32)
        self.snap_std_np = np.ones(self.obs_shape, dtype=np.float32)
        self.snap_mean_t = torch.zeros(self.obs_shape, dtype=torch.float32, device=self.device)
        self.snap_std_t = torch.ones(self.obs_shape, dtype=torch.float32, device=self.device)

    def warmup_step(self, raw_obs, terms=None, truncs=None, infos=None):
        """Online PooledObsNorm update used only during initial stochastic warmup."""
        if terms is None:
            return self.pooled.normalize(raw_obs)
        next_obs, _ = self.pooled.normalize_step(raw_obs, terms, truncs, infos)
        return next_obs

    def commit_batch(self, raw_obs_batch):
        """Merge a batch of raw observations (L, *obs_shape) into PooledObsNorm."""
        batch = np.asarray(raw_obs_batch, dtype=np.float64).reshape((-1,) + self.obs_shape)
        k = float(batch.shape[0])
        if k == 0:
            return
        mean = self.pooled.means[0]
        variance = self.pooled.variances[0]
        count = float(self.pooled.counts[0])
        batch_mean = batch.mean(axis=0)
        centered = batch - batch_mean
        batch_m2 = np.square(centered).sum(axis=0)
        delta = batch_mean - mean
        total = count + k
        new_mean = mean + delta * (k / total)
        new_variance = (variance * count + batch_m2 + np.square(delta) * (count * k / total)) / total
        self.pooled.means[...] = new_mean
        self.pooled.variances[...] = new_variance
        self.pooled.counts[...] = total

    def snapshot(self):
        """Freeze current pooled statistics for the upcoming rollout and update."""
        mean = self.pooled.means[0].astype(np.float32, copy=True)
        std = np.sqrt(self.pooled.variances[0] + self.epsilon).astype(np.float32, copy=True)
        self.snap_mean_np[...] = mean
        self.snap_std_np[...] = std
        self.snap_mean_t.copy_(torch.from_numpy(mean))
        self.snap_std_t.copy_(torch.from_numpy(std))

    def transform_np(self, raw_obs):
        out = (np.asarray(raw_obs, dtype=np.float32) - self.snap_mean_np) / self.snap_std_np
        return np.clip(out, -self.clip, self.clip)

    def transform_torch(self, raw_obs_t):
        return torch.clamp((raw_obs_t - self.snap_mean_t) / self.snap_std_t, -self.clip, self.clip)


def compute_grouped_mc_advantages(rewards, gamma, group_size, trajectory_level_adv):
    """Compute full-episode returns and same-age LOO residuals within each reset group."""
    returns = torch.empty_like(rewards)
    returns[-1] = rewards[-1]
    for t in range(rewards.shape[0] - 2, -1, -1):
        returns[t] = rewards[t] + gamma * returns[t + 1]

    time_steps, num_envs = returns.shape
    signal = returns[:1] if trajectory_level_adv else returns
    grouped = signal.reshape(signal.shape[0], num_envs // group_size, group_size)
    loo_baseline = (grouped.sum(dim=-1, keepdim=True) - grouped) / (group_size - 1)
    raw_advantages = grouped - loo_baseline
    advantages = raw_advantages / (raw_advantages.std(unbiased=False) + 1e-8)
    advantages = advantages.reshape(signal.shape).expand(time_steps, num_envs)
    return advantages, returns


class ResidualMLP(nn.Module):
    """Unit residual directions with variance-restored branches and readouts (matches sepclip_control)."""

    def __init__(self, observation_dim, output_dim, output_std):
        super().__init__()

        def stage(in_dim):
            return nn.Sequential(init_situglu_branch(SiTUGLUBranch(in_dim, 64)))

        self.first = stage(observation_dim)
        self.second = stage(64)
        self.head = nn.Sequential(layer_init(nn.Linear(64, output_dim), std=output_std))
        self.readout_gain = nn.Parameter(torch.ones(output_dim))

    def forward(self, x):
        h = F.normalize(self.first(x), p=2, dim=-1)
        branch = F.normalize(self.second(8.0 * h), p=2, dim=-1)
        return self.readout_gain * self.head(8.0 * F.normalize(h + branch, p=2, dim=-1))


class ResidualHostMirror:
    """FP32 host-side mirror of ResidualMLP for zero-GPU-sync rollouts."""

    def __init__(self, actor, num_envs):
        self.first = make_host_mirror(actor.first, num_envs)
        self.second = make_host_mirror(actor.second, num_envs)
        self.head = make_host_mirror(actor.head, num_envs)
        self.hidden = np.empty((num_envs, 64), dtype=np.float32)
        self.branch = np.empty_like(self.hidden)
        self.squared = np.empty_like(self.hidden)
        self.norm = np.empty((num_envs, 1), dtype=np.float32)
        self.actor = actor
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
        np.multiply(self.hidden, np.float32(8.0), out=self.branch)
        np.copyto(self.branch, self.second(self.branch))
        self._normalize(self.branch)
        np.add(self.hidden, self.branch, out=self.hidden)
        self._normalize(self.hidden)
        np.multiply(self.hidden, np.float32(8.0), out=self.hidden)
        output = self.head(self.hidden)
        np.multiply(output, self.readout_gain, out=output)
        return output


class ActorOnlyAgent(nn.Module):
    def __init__(self, envs):
        super().__init__()
        space = envs.single_action_space
        if not isinstance(space, gym.spaces.Box):
            raise TypeError("Beta GRPO requires a Box action space")
        low, high = np.asarray(space.low), np.asarray(space.high)
        if not (np.isfinite(low).all() and np.isfinite(high).all() and np.all(high > low)):
            raise ValueError("Beta GRPO requires finite, strictly ordered action bounds")
        self.action_shape = tuple(space.shape)
        self.action_dim = int(np.prod(space.shape))
        observation_dim = int(np.prod(envs.single_observation_space.shape))
        self.register_buffer("action_low", torch.as_tensor(low.reshape(-1).copy(), dtype=torch.float32))
        self.register_buffer("action_high", torch.as_tensor(high.reshape(-1).copy(), dtype=torch.float32))
        self.register_buffer("action_scale", self.action_high - self.action_low)
        self.register_buffer("log_action_scale", self.action_scale.log())
        self.actor = ResidualMLP(observation_dim, 2 * self.action_dim, output_std=0.01)

    @torch.no_grad()
    def normalize_matrices(self):
        for stage in (self.actor.first, self.actor.second):
            branch = stage[0]
            for weight, dim in ((branch.gate.weight, 1),
                                (branch.up.weight, 1),
                                (branch.down.weight, 0)):
                weight.div_(torch.linalg.vector_norm(weight, dim=dim, keepdim=True))
        weight = self.actor.head[0].weight
        weight.div_(torch.linalg.vector_norm(weight, dim=1, keepdim=True))

    def get_policy(self, x):
        alpha, beta = (F.softplus(self.actor(x)) + 1.0).chunk(2, dim=-1)
        return alpha, beta

    def action_logprob(self, alpha, beta, native_action):
        distribution = Beta(alpha, beta, validate_args=False)
        return (distribution.log_prob(native_action) - self.log_action_scale).sum(-1)

    def get_action_and_logprob(self, x, action=None):
        alpha, beta = self.get_policy(x)
        if action is None:
            native, physical = sample_beta_actions(alpha, beta, self.action_low, self.action_high)
            action = physical.reshape((x.shape[0],) + self.action_shape)
        else:
            native = ((action.reshape(x.shape[0], -1) - self.action_low) / self.action_scale).clamp(
                SAMPLE_EPS, 1.0 - SAMPLE_EPS
            )
        distribution = Beta(alpha, beta, validate_args=False)
        logprob = (distribution.log_prob(native) - self.log_action_scale).sum(-1)
        entropy = (distribution.entropy() + self.log_action_scale).sum(-1)
        return action, logprob, entropy


def grpo_loss(
    agent,
    observations,
    native_actions,
    old_logprobs,
    log_r_lower,
    log_r_upper,
    advantages,
    valid_mask,
    args,
):
    """Critic-free GRPO loss with per-sample lower/upper log-ratio bounds (RIPO or asymclip)."""
    alpha, beta = agent.get_policy(observations)
    distribution = Beta(alpha, beta, validate_args=False)
    newlogprob = (distribution.log_prob(native_actions) - agent.log_action_scale).sum(-1)
    entropy = (distribution.entropy() + agent.log_action_scale).sum(-1)
    logratio = newlogprob - old_logprobs
    ratio = logratio.exp()
    clipped_ratio = torch.clamp(logratio, log_r_lower, log_r_upper).exp()

    pg_loss1 = -advantages * ratio
    pg_loss2 = -advantages * clipped_ratio
    per_sample_pg = torch.max(pg_loss1, pg_loss2)

    denom = valid_mask.sum().clamp(min=1.0)
    pg_loss = (per_sample_pg * valid_mask).sum() / denom
    entropy_loss = (entropy * valid_mask).sum() / denom
    loss = pg_loss - args.ent_coef * entropy_loss

    with torch.no_grad():
        old_approx_kl = ((-logratio) * valid_mask).sum() / denom
        approx_kl = (((ratio - 1.0) - logratio) * valid_mask).sum() / denom
        clipped = ((logratio < log_r_lower) | (logratio > log_r_upper)).float()
        clipfrac = (clipped * valid_mask).sum() / denom
        upper_clipfrac = ((logratio > log_r_upper).float() * valid_mask).sum() / denom
    metrics = torch.stack((pg_loss.detach(), entropy_loss.detach(), old_approx_kl, approx_kl, clipfrac, upper_clipfrac))
    return loss, metrics


def compute_clip_bounds(alpha, beta, native_actions, args):
    """Compute per-sample (log_r_lower, log_r_upper) at the behaviour policy."""
    if args.clip_mode == "asymclip":
        lo = torch.full((alpha.shape[0],), math.log(1.0 - args.clip_coef), dtype=torch.float32, device=alpha.device)
        hi = torch.full((alpha.shape[0],), math.log(1.0 + args.clip_coef_upper), dtype=torch.float32, device=alpha.device)
        return lo, hi
    leverage = beta_fisher_leverage(alpha, beta, native_actions)
    delta = (args.isometric_rms ** 2) / (2.0 * alpha.shape[-1])
    iso_width = torch.sqrt(delta * leverage).float()
    max_log_r = math.log(args.ripo_max_ratio)
    hi = iso_width.clamp(max=max_log_r)
    if args.clip_mode == "ripo_upper":
        lo = torch.full_like(hi, math.log(1.0 - args.clip_coef))
    elif args.clip_mode == "ripo_sym":
        lo = -iso_width.clamp(max=max_log_r)
    else:
        raise ValueError(f"unknown clip_mode: {args.clip_mode}")
    return lo, hi


def validate_args(args):
    if min(args.num_envs, args.num_steps, args.num_minibatches, args.update_epochs) <= 0:
        raise ValueError("environment, rollout, minibatch and epoch counts must be positive")
    if args.env_backend not in {"auto", "native", "threaded", "sync"} or args.env_threads <= 0:
        raise ValueError("invalid environment backend or thread count")
    if args.clip_mode not in {"ripo_upper", "ripo_sym", "asymclip"}:
        raise ValueError("clip_mode must be ripo_upper, ripo_sym, or asymclip")
    if not (0.0 < args.gamma <= 1.0):
        raise ValueError("gamma must be in (0, 1]")
    if args.isometric_rms <= 0 or args.ripo_max_ratio <= 1.0:
        raise ValueError("isometric_rms must be > 0 and ripo_max_ratio > 1.0")
    args.batch_size = args.num_envs * args.num_steps
    args.minibatch_size = args.batch_size // args.num_minibatches
    if args.minibatch_size == 0:
        raise ValueError("num_minibatches cannot exceed batch_size")
    if not args.cuda:
        raise ValueError("this GRPO trainer requires CUDA")
    if args.env_id != "HalfCheetah-v4" or args.num_steps != episode_horizon(args.env_id):
        raise ValueError("shared-start GRPO requires HalfCheetah-v4 with one episode per rollout")
    if args.group_size < 2 or args.num_envs % args.group_size:
        raise ValueError("group_size must be at least 2 and divide num_envs")
    if args.batch_size % args.num_minibatches:
        raise ValueError("num_minibatches must divide the rollout batch size")
    return args


def make_training_env(args, run_name):
    backend = args.env_backend
    if backend == "auto":
        backend = "native" if args.env_id in NATIVE_TASKS and gym.__version__ == "0.29.1" else "sync"
    return make_mujoco_vector_env(
        args.env_id, args.num_envs, backend=backend,
        num_threads=min(args.env_threads, args.num_envs),
        capture_video=args.capture_video, run_name=run_name,
    )


def main():
    args = validate_args(tyro.cli(Args))
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    configure_runtime(cudnn_deterministic=args.torch_deterministic,
                      matmul_precision="highest", allow_tf32=False)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda")
    horizon = episode_horizon(args.env_id)
    warmup_transitions = args.num_envs * horizon
    args.num_iterations = (args.total_timesteps - warmup_transitions) // args.batch_size
    if args.num_iterations <= 0:
        raise ValueError("total_timesteps must cover obs warmup and at least one rollout")

    run_name = f"{args.env_id}__{args.exp_name}__{args.seed}__{int(time.time())}"
    if args.track:
        import wandb
        wandb.init(project=args.wandb_project_name, entity=args.wandb_entity,
                   sync_tensorboard=True, config=vars(args), name=run_name,
                   monitor_gym=True, save_code=True)
    writer = SummaryWriter(f"runs/{run_name}")
    resources = ExitStack()
    resources.callback(writer.close)
    try:
        writer.add_text("hyperparameters", "|param|value|\n|-|-|\n" +
                        "\n".join(f"|{key}|{value}|" for key, value in vars(args).items()))
        writer.add_text("algorithm",
                        f"Shared-start GRPO ({args.num_envs // args.group_size} x {args.group_size}, "
                        f"MC gamma={args.gamma}, clip={args.clip_mode}, r_max={args.ripo_max_ratio})")
        envs = make_training_env(args, run_name)
        resources.callback(envs.close)
        agent = ActorOnlyAgent(envs).to(device)
        normalize_matrices = agent.normalize_matrices
        if args.compile:
            normalize_matrices = torch.compile(normalize_matrices, fullgraph=True,
                                               options={"triton.cudagraphs": False})
        normalize_matrices()
        optimizer = optim.Adam(agent.parameters(), lr=args.learning_rate, eps=1e-5, fused=True)
        actor_parameters = tuple(agent.actor.parameters())

        def rollout_statistics(observations, native):
            alpha, beta = agent.get_policy(observations)
            return alpha, beta, agent.action_logprob(alpha, beta, native)

        def loss_model(observations, native, old_logprobs, log_r_lower, log_r_upper, advantages, valid_mask):
            return grpo_loss(agent, observations, native, old_logprobs, log_r_lower, log_r_upper, advantages, valid_mask, args)

        if args.compile:
            rollout_statistics = graph_compile(rollout_statistics)
            loss_model = torch.compile(loss_model, mode=args.compile_mode, fullgraph=True, dynamic=False)

        obs_shape = envs.single_observation_space.shape
        host_actor = ResidualHostMirror(agent.actor, args.num_envs)
        action_low, action_high = (buffer.cpu().numpy() for buffer in (agent.action_low, agent.action_high))
        sampler = np.random.default_rng(args.seed)
        sample_actions = make_beta_sampler(args.num_envs, agent.action_dim, action_low, action_high)

        def act(observations):
            native, action = sample_actions(host_actor(observations), sampler)
            if not np.isfinite(action).all():
                raise FloatingPointError("policy produced nonfinite actions")
            return native, action.reshape((args.num_envs,) + agent.action_shape)

        transfer = RolloutTransfer(
            args.num_steps, args.num_envs, obs_shape, device,
            non_blocking=args.non_blocking_transfers,
            fields={"raw_observations": obs_shape, "native_actions": (agent.action_dim,)},
        )
        resources.callback(transfer.close)
        obs_norm = BatchSnapshotObsNorm(args.num_envs, obs_shape, device)
        shuffle_generator = torch.Generator(device=device).manual_seed(args.seed)
        max_updates = args.update_epochs * ((args.batch_size + args.minibatch_size - 1) // args.minibatch_size)
        update_metrics = torch.empty((max_updates, 6), device=device)
        grad_norms = torch.empty(max_updates, device=device)
        timer = PhaseTimer()
        start_time = time.perf_counter()

        # Keep the control's independent stochastic warmup for observation normalization.
        raw_obs, _ = envs.reset(seed=args.seed)
        warm_obs = obs_norm.warmup_step(raw_obs)
        for _ in range(horizon):
            _, warm_action = act(warm_obs)
            raw_obs, _, terms, truncs, infos = envs.step(warm_action)
            warm_obs = obs_norm.warmup_step(raw_obs, terms, truncs, infos)
        obs_norm.snapshot()
        global_step = warmup_transitions
        writer.add_scalar("timing/warmup_s", time.perf_counter() - start_time, global_step)
        interval_start, interval_step = time.perf_counter(), global_step

        num_groups = args.num_envs // args.group_size

        for iteration in range(1, args.num_iterations + 1):
            if args.anneal_lr:
                optimizer.param_groups[0]["lr"] = (1.0 - (iteration - 1.0) / args.num_iterations) * args.learning_rate
            host_actor.refresh()
            # Repeat reset seeds within groups. The policy sampler still draws
            # each environment's actions independently. Leave disjoint seed
            # ranges per iteration so both layouts share their first two starts.
            first_seed = args.seed + iteration * args.num_envs
            seeds = np.repeat(np.arange(first_seed, first_seed + num_groups), args.group_size).tolist()
            with timer.span("env", use_cuda=False):
                raw_next_obs, _ = envs.reset(seed=seeds)
            if iteration == 1:
                grouped_obs = raw_next_obs.reshape(num_groups, args.group_size, *obs_shape)
                if not np.all(grouped_obs == grouped_obs[:, :1]):
                    raise RuntimeError("reset did not produce identical observations within each group")
            completed_episodes = 0

            for step in range(args.num_steps):
                with timer.span("rollout", use_cuda=False):
                    raw_step = raw_next_obs
                    obs_step = obs_norm.transform_np(raw_step)
                    native, host_action = act(obs_step)
                with timer.span("env", use_cuda=False):
                    raw_next_obs, raw_reward, terms, truncs, infos = envs.step(host_action)
                with timer.span("normalize_transfer", use_cuda=False):
                    transfer.push(
                        step, raw_reward, terms, truncs,
                        raw_observations=raw_step, native_actions=native,
                    )
                global_step += args.num_envs
                for info in infos.get("final_info", ()):
                    if info and "episode" in info:
                        if step != horizon - 1:
                            raise RuntimeError("episode ended before the shared rollout horizon")
                        completed_episodes += 1
                        episode_return = float(info["episode"]["r"])
                        print(f"global_step={global_step}, episodic_return={episode_return}")
                        writer.add_scalar("charts/episodic_return", episode_return, global_step)
                        writer.add_scalar("charts/episodic_length", float(info["episode"]["l"]), global_step)

            if completed_episodes != args.num_envs:
                raise RuntimeError("expected a complete episode for every group member")

            with timer.span("mc_adv"), torch.no_grad():
                batch = transfer.upload()
                raw_obs_tn = batch.fields["raw_observations"]
                b_obs = obs_norm.transform_torch(raw_obs_tn.flatten(0, 1))
                b_native = batch.fields["native_actions"].flatten(0, 1)
                b_alpha, b_beta, b_logprobs = rollout_statistics(b_obs, b_native)
                b_log_r_lower, b_log_r_upper = compute_clip_bounds(b_alpha, b_beta, b_native, args)
                advantages, returns = compute_grouped_mc_advantages(
                    batch.rewards, args.gamma, args.group_size, args.trajectory_level_adv,
                )
                valid_mask = torch.ones_like(returns)
                b_advantages = advantages.flatten().clone()
                b_valid = valid_mask.flatten().clone()
                valid_count = valid_mask.sum().clamp(min=1.0)
                valid_frac = b_valid.mean()
                ret_mean = (returns * valid_mask).sum() / valid_count
                ret_var = (((returns - ret_mean) ** 2) * valid_mask).sum() / valid_count
                ret_std = torch.sqrt(ret_var.clamp(min=0.0))
                grouped_returns = returns.reshape(args.num_steps, num_groups, args.group_size)
                age_variance = returns.var(dim=1, unbiased=False)
                between_group_variance = grouped_returns.mean(dim=-1).var(dim=1, unbiased=False)
                # Descriptive variance decomposition across the sampled branches.
                # Finite groups can account for some variance even under random grouping.
                between_group_fraction = between_group_variance.sum() / age_variance.sum().clamp_min(1e-8)
                reset_between_group_fraction = between_group_variance[0] / age_variance[0].clamp_min(1e-8)
                upper_width_mean = b_log_r_upper.mean()

            updates = 0
            with timer.span("update"):
                for _epoch in range(args.update_epochs):
                    for indices in device_minibatches(args.batch_size, args.minibatch_size, device, shuffle_generator):
                        if args.compile:
                            torch.compiler.cudagraph_mark_step_begin()
                        loss, metrics = loss_model(
                            b_obs[indices], b_native[indices], b_logprobs[indices],
                            b_log_r_lower[indices], b_log_r_upper[indices],
                            b_advantages[indices], b_valid[indices],
                        )
                        optimizer.zero_grad(set_to_none=True)
                        loss.backward()
                        grad_norms[updates] = nn.utils.clip_grad_norm_(actor_parameters, args.max_grad_norm, foreach=True)
                        optimizer.step()
                        normalize_matrices()
                        update_metrics[updates].copy_(metrics)
                        updates += 1
                    if args.target_kl is not None and update_metrics[updates - 1, 3] > args.target_kl:
                        break

            # Commit batch raw observations to PooledObsNorm and snapshot for next batch.
            obs_norm.commit_batch(transfer._host_extra["raw_observations"])
            obs_norm.snapshot()

            last = update_metrics[updates - 1]
            logged = gather_metrics({
                "losses/policy_loss": last[0],
                "losses/entropy": last[1],
                "losses/old_approx_kl": last[2],
                "losses/approx_kl": last[3],
                "losses/clipfrac": update_metrics[:updates, 4].mean(),
                "losses/upper_clipfrac": update_metrics[:updates, 5].mean(),
                "grad/actor_preclip_norm": grad_norms[:updates].mean(),
                "mc/valid_frac": valid_frac,
                "mc/return_mean": ret_mean,
                "mc/return_std": ret_std,
                "mc/between_group_return_variance_fraction": between_group_fraction,
                "mc/reset_between_group_return_variance_fraction": reset_between_group_fraction,
                "ripo/upper_log_width_mean": upper_width_mean,
            })
            if any(not np.isfinite(value) for value in logged.values()):
                raise FloatingPointError("nonfinite GRPO learner metrics")
            for name, value in logged.items():
                writer.add_scalar(name, value, global_step)
            now = time.perf_counter()
            writer.add_scalar("charts/learning_rate", optimizer.param_groups[0]["lr"], global_step)
            writer.add_scalar("charts/SPS", int(global_step / (now - start_time)), global_step)
            writer.add_scalar("charts/interval_SPS", (global_step - interval_step) / (now - interval_start), global_step)
            for phase, timing in timer.summary().items():
                writer.add_scalar(f"timing/{phase}_s", timing["total_s"], global_step)
            timer.reset()
            print(f"SPS: {int(global_step / (time.perf_counter() - start_time))}")
            interval_start, interval_step = time.perf_counter(), global_step

        transfer.close()
        envs.close()
        if args.save_model:
            model_path = f"runs/{run_name}/{args.exp_name}.cleanrl_model"
            torch.save(agent.state_dict(), model_path)
            print(f"model saved to {model_path}")
    finally:
        resources.close()


if __name__ == "__main__":
    main()

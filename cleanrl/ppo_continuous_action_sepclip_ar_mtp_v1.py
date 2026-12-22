# AR-MTP v1: autoregressive joint generation over a recurrent latent stream.
# The sepclip control draws each joint's Beta noise independently. Here joints
# are tokens: joint i is drawn after joints < i, its base Beta (the control head
# on the trunk latent) shifted in mode and precision by a readout of a latent
# stream that, MTP-style (DeepSeek-V3), joins the previous hidden state with
# each emitted token, here the earlier joint's innovation psi under its own
# conditional (shared/ar_mtp_chain.py). gain = 0 at init: exactly the control.
# Differs from beta_chain_v3 (linear in psi, early lead and late deficit) in:
#   - nonlinear, state x noise-history coupling through the recurrent stream;
#   - optional per-joint ratios (each conditional its own trust region), so one
#     joint's coupling change does not spend the others' clip budget;
#   - optional value-chain baselines delta_i(s, a_<i) regressed on the advantage:
#     A - delta_i is unbiased for joint i and removes the earlier joints' share,
#     the dominant noise in the second-order A psi_i psi_j signal on the coupling.
# Hypothesis: noise-aware coupling keeps the AR early lead; per-joint ratios and
# baselines stop it from fitting spurious correlations late.
import os
import random
import time
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import tyro
from torch.utils.tensorboard import SummaryWriter

from cleanrl.shared.ar_mtp_chain import ARMTPChain, ARMTPSampler, ValueChain
from cleanrl.shared.host_actor import SiTUGLUBranch, init_situglu_branch
from cleanrl.shared.host_graph import make_host_mirror
from cleanrl.shared.mujoco_env import make_mujoco_vector_env
from cleanrl.shared.ppo_loop import (
    TruncationBootstrapCache, device_minibatches, explained_variance,
    gather_metrics, get_gae_fn,
)
from cleanrl.shared.rollout_graph import graph_compile
from cleanrl.shared.rollout_transfer import RolloutTransfer
from cleanrl.shared.runtime import configure_runtime
from cleanrl.shared.staggered_envs import (
    compute_phase_offsets, episode_horizon, run_phase_warmup,
)
from cleanrl.shared.timing import PhaseTimer
from cleanrl.shared.vector_norm import VectorObsNorm, VectorRewardNorm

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
    """save final weights"""

    # Algorithm specific arguments
    env_id: str = "HalfCheetah-v4"
    """the id of the environment"""
    total_timesteps: int = 8000000
    """total timesteps of the experiments"""
    learning_rate: float = 0.0024
    """critic learning rate and base rate for the actor multiplier"""
    actor_lr_scale: float = 1.0
    """actor Adam learning rate as a fraction of the critic learning rate"""
    num_envs: int = 16
    """the number of parallel game environments"""
    num_steps: int = 1024
    """the number of steps to run in each environment per policy rollout"""
    anneal_lr: bool = True
    """Toggle learning rate annealing for policy and value networks"""
    gamma: float = 0.99
    """the discount factor gamma"""
    gae_lambda: float = 0.95
    """the lambda for the general advantage estimation"""
    num_minibatches: int = 1
    """the number of mini-batches"""
    update_epochs: int = 10
    """the K epochs to update the policy"""
    norm_adv: bool = False
    """Toggles advantages normalization"""
    clip_coef: float = 0.2
    """lower policy ratio clipping coefficient, also the value clipping radius"""
    clip_coef_upper: float = 0.2
    """upper policy ratio clipping coefficient"""
    clip_vloss: bool = False
    """Toggles whether or not to use a clipped loss for the value function, as per the paper."""
    ent_coef: float = 0.0
    """coefficient of the entropy"""
    vf_coef: float = 0.5
    """coefficient of the value function"""
    max_grad_norm: float = 0.5
    """the maximum norm for the gradient clipping"""
    target_kl: float | None = None
    """the target KL divergence threshold"""

    # AR-MTP chain
    chain_width: int = 64
    """hidden width of the token-stream GLU"""
    coupling: bool = True
    """train the chain's readout gain; off freezes it at zero (the factorized control)"""
    per_joint_ratio: bool = True
    """clip each joint's conditional ratio separately (sum of per-joint surrogates)"""
    chain_baseline: bool = True
    """per-joint baselines delta_i(s, a_<i) from a critic-side value chain (needs per_joint_ratio)"""

    # Execution controls, independent of PPO's batch and optimizer settings.
    env_backend: str = "auto"
    """native for supported v4 MuJoCo; sync for other continuous environments"""
    env_threads: int = 2
    """maximum physics threads per run"""
    compile: bool = True
    """compile deterministic policy statistics, PPO loss and GAE"""
    compile_mode: str = "reduce-overhead"
    """PyTorch compilation mode for fixed-shape paths"""
    non_blocking_transfers: bool = False
    """opt into event-protected asynchronous pinned transfers"""
    staggered_starts: bool = True
    """stagger parallel environments; warmup counts toward total_timesteps"""

    # to be filled in runtime
    batch_size: int = 0
    """the batch size (computed in runtime)"""
    minibatch_size: int = 0
    """the mini-batch size (computed in runtime)"""
    num_iterations: int = 0
    """the number of iterations (computed in runtime)"""


def layer_init(layer, std=np.sqrt(2), bias_const=0.0):
    torch.nn.init.orthogonal_(layer.weight, std)
    torch.nn.init.constant_(layer.bias, bias_const)
    return layer


class ResidualMLP(nn.Module):
    """The control's spherical residual SiTU-GLU stream; ``features`` is its unit latent."""

    def __init__(self, observation_dim, output_dim, output_std):
        super().__init__()

        def stage(in_dim):
            return nn.Sequential(init_situglu_branch(SiTUGLUBranch(in_dim, 64)))

        self.first = stage(observation_dim)
        self.second = stage(64)
        self.head = nn.Sequential(layer_init(nn.Linear(64, output_dim), std=output_std))
        self.readout_gain = nn.Parameter(torch.ones(output_dim))

    def features(self, x):
        h = nn.functional.normalize(self.first(x), p=2, dim=-1)
        branch = nn.functional.normalize(self.second(8.0 * h), p=2, dim=-1)
        return nn.functional.normalize(h + branch, p=2, dim=-1)

    def readout(self, latent):
        return self.readout_gain * self.head(8.0 * latent)

    def forward(self, x):
        return self.readout(self.features(x))


class ResidualHostMirror:
    """FP32 host mirror of ``ResidualMLP``; returns permanent ``(latent, output)`` buffers."""

    def __init__(self, actor, num_envs):
        self.first = make_host_mirror(actor.first, num_envs)
        self.second = make_host_mirror(actor.second, num_envs)
        self.head = make_host_mirror(actor.head, num_envs)
        self.latent = np.empty((num_envs, 64), dtype=np.float32)
        self.branch = np.empty_like(self.latent)
        self.scaled = np.empty_like(self.latent)
        self.squared = np.empty_like(self.latent)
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
        np.copyto(self.latent, self.first(observations))
        self._normalize(self.latent)
        np.multiply(self.latent, np.float32(8.0), out=self.branch)
        np.copyto(self.branch, self.second(self.branch))
        self._normalize(self.branch)
        np.add(self.latent, self.branch, out=self.latent)
        self._normalize(self.latent)
        np.multiply(self.latent, np.float32(8.0), out=self.scaled)
        output = self.head(self.scaled)
        np.multiply(output, self.readout_gain, out=output)
        return self.latent, output


class Agent(nn.Module):
    def __init__(self, envs, args):
        super().__init__()
        space = envs.single_action_space
        if not isinstance(space, gym.spaces.Box):
            raise TypeError("the AR-MTP policy requires a Box action space")
        low, high = np.asarray(space.low), np.asarray(space.high)
        if not (np.isfinite(low).all() and np.isfinite(high).all() and np.all(high > low)):
            raise ValueError("the AR-MTP policy requires finite, strictly ordered action bounds")
        self.action_shape = tuple(space.shape)
        self.action_dim = d = int(np.prod(space.shape))
        observation_dim = int(np.prod(envs.single_observation_space.shape))
        self.register_buffer("action_low", torch.as_tensor(low.reshape(-1).copy(), dtype=torch.float32))
        self.register_buffer("action_high", torch.as_tensor(high.reshape(-1).copy(), dtype=torch.float32))
        self.register_buffer("log_action_scale", torch.as_tensor(np.log(high - low).reshape(-1), dtype=torch.float32))
        # Control draw order: critic, then actor with its 2d Beta rows; chains after.
        self.critic = ResidualMLP(observation_dim, 1, output_std=1.0)
        self.actor = ResidualMLP(observation_dim, 2 * d, output_std=0.01)
        self.chain = ARMTPChain(d, 64, args.chain_width)
        self.value_chain = ValueChain(d, 64, args.chain_width) if args.chain_baseline else None
        self.chain.gain.requires_grad_(args.coupling)

    @torch.no_grad()
    def normalize_matrices(self):
        """Control's input rows, down columns and head rows; biases and chains stay free."""
        for trunk in (self.actor, self.critic):
            for stage in (trunk.first, trunk.second):
                branch = stage[0]
                for weight, dim in ((branch.gate.weight, 1), (branch.up.weight, 1), (branch.down.weight, 0)):
                    weight.div_(torch.linalg.vector_norm(weight, dim=dim, keepdim=True))
            weight = trunk.head[0].weight
            weight.div_(torch.linalg.vector_norm(weight, dim=1, keepdim=True))

    def actor_parameters(self):
        return (*self.actor.parameters(), *self.chain.parameters())

    def critic_parameters(self):
        chain = tuple(self.value_chain.parameters()) if self.value_chain is not None else ()
        return (*self.critic.parameters(), *chain)

    def get_value(self, x):
        return self.critic(x)

    def log_probs(self, observations, native):
        """(B, d) per-joint conditional log-densities and (B,) entropy estimate, physical units."""
        latent = self.actor.features(observations)
        log_prob, entropy = self.chain.log_probs(latent, self.actor.readout(latent), native)
        return log_prob - self.log_action_scale, entropy + self.log_action_scale.sum()

    def values(self, observations, native):
        """``V(s)`` (B,) and per-joint baselines (B, d): 0 for joint 0, ``delta_i(s, a_<i)`` after."""
        latent = self.critic.features(observations)
        value = self.critic.readout(latent).flatten()
        if self.value_chain is None:
            return value, None
        deltas = self.value_chain(latent, native)
        return value, torch.cat((deltas.new_zeros(deltas.shape[0], 1), deltas), -1)


def ppo_loss(agent, observations, native, old_logprobs, advantages, returns, old_values, args):
    """Clipped surrogate: one joint ratio, or one per joint conditional with per-joint advantages.

    ``advantages`` is (B,) for the joint ratio or (B, d) per joint; ``returns - old_values``
    (the GAE advantage) is the regression target of the value chain.
    """
    newlogprob, entropy = agent.log_probs(observations, native)
    newvalue, baselines = agent.values(observations, native)
    if args.per_joint_ratio:
        logratio = newlogprob - old_logprobs
        if advantages.dim() == 1:
            advantages = advantages.unsqueeze(-1).expand_as(logratio)
    else:
        logratio = (newlogprob - old_logprobs).sum(-1, keepdim=True)
        advantages = advantages.unsqueeze(-1)
    ratio = logratio.exp()
    with torch.no_grad():
        old_approx_kl = (-logratio).sum(-1).mean()
        approx_kl = ((ratio - 1) - logratio).sum(-1).mean()
        clipfrac = ((ratio < 1 - args.clip_coef) | (ratio > 1 + args.clip_coef_upper)).float().mean()
    if args.norm_adv:
        advantages = (advantages - advantages.mean(0)) / (advantages.std(0) + 1e-8)
    pg_loss1 = -advantages * ratio
    pg_loss2 = -advantages * torch.clamp(ratio, 1 - args.clip_coef, 1 + args.clip_coef_upper)
    pg_loss = torch.max(pg_loss1, pg_loss2).sum(-1).mean()
    if args.clip_vloss:
        v_loss_unclipped = (newvalue - returns) ** 2
        v_clipped = old_values + torch.clamp(newvalue - old_values, -args.clip_coef, args.clip_coef)
        v_loss = 0.5 * torch.max(v_loss_unclipped, (v_clipped - returns) ** 2).mean()
    else:
        v_loss = 0.5 * ((newvalue - returns) ** 2).mean()
    if baselines is not None:
        target = (returns - old_values).unsqueeze(-1)
        v_loss = v_loss + 0.5 * (baselines[:, 1:] - target).square().mean()
    entropy_loss = entropy.mean()
    loss = pg_loss - args.ent_coef * entropy_loss + v_loss * args.vf_coef
    metrics = torch.stack((pg_loss.detach(), v_loss.detach(), entropy_loss.detach(),
                           old_approx_kl, approx_kl, clipfrac))
    return loss, metrics


def validate_args(args):
    if not np.isfinite(args.actor_lr_scale) or args.actor_lr_scale <= 0:
        raise ValueError("actor_lr_scale must be finite and positive")
    if min(args.num_envs, args.num_steps, args.num_minibatches, args.update_epochs) <= 0:
        raise ValueError("environment, rollout, minibatch and epoch counts must be positive")
    if args.env_backend not in {"auto", "native", "threaded", "sync"} or args.env_threads <= 0:
        raise ValueError("invalid environment backend or thread count")
    args.batch_size = args.num_envs * args.num_steps
    args.minibatch_size = args.batch_size // args.num_minibatches
    if args.minibatch_size == 0:
        raise ValueError("num_minibatches cannot exceed batch_size")
    if args.norm_adv and (args.minibatch_size < 2 or args.batch_size % args.minibatch_size == 1):
        raise ValueError("advantage normalization requires at least two samples per minibatch")
    if args.chain_baseline and not args.per_joint_ratio:
        raise ValueError("chain_baseline gives per-joint advantages and needs per_joint_ratio")
    if not args.cuda:
        raise ValueError("the shared PPO trainer requires CUDA")
    return args


def make_optimizer(agent, args):
    """Disjoint groups preserve parameter order; the critic keeps its base LR."""
    return optim.Adam([
        {"params": agent.critic_parameters(), "lr": args.learning_rate},
        {"params": agent.actor_parameters(), "lr": args.learning_rate * args.actor_lr_scale},
    ], lr=args.learning_rate, eps=1e-5, fused=True)


def set_learning_rates(optimizer, args, fraction):
    optimizer.param_groups[0]["lr"] = args.learning_rate * fraction
    optimizer.param_groups[1]["lr"] = args.learning_rate * fraction * args.actor_lr_scale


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
    horizon = episode_horizon(args.env_id) if args.staggered_starts and args.num_envs > 1 else 0
    args.num_iterations = (args.total_timesteps - horizon * args.num_envs) // args.batch_size
    if args.num_iterations <= 0:
        raise ValueError("total_timesteps must cover phase warmup and a full rollout")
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
        writer.add_text("policy", f"AR-MTP chain: control Beta base, chain_width={args.chain_width}, "
                        f"per_joint_ratio={args.per_joint_ratio}, chain_baseline={args.chain_baseline}")
        writer.add_text("reference", "DeepSeek-AI (2024) arXiv:2412.19437 MTP modules; "
                        "Wu et al. (2018) arXiv:1803.07246 action-dependent factorized baselines")
        envs = make_training_env(args, run_name)
        resources.callback(envs.close)
        agent = Agent(envs, args).to(device)
        source = Path(__file__).read_text()
        writer.add_text("source", source)
        writer.add_scalar("architecture/actor_parameters", sum(p.numel() for p in agent.actor_parameters()), 0)
        writer.add_scalar("architecture/critic_parameters", sum(p.numel() for p in agent.critic_parameters()), 0)
        normalize_matrices = agent.normalize_matrices
        if args.compile:
            normalize_matrices = torch.compile(normalize_matrices, fullgraph=True,
                                               options={"triton.cudagraphs": False})
        normalize_matrices()
        optimizer = make_optimizer(agent, args)
        actor_parameters, critic_parameters = agent.actor_parameters(), agent.critic_parameters()
        value_model = agent.get_value
        d = agent.action_dim

        def rollout_statistics(observations, native):
            """Old per-joint log-probabilities, values and baselines for a whole rollout in one forward."""
            log_prob, _ = agent.log_probs(observations, native)
            value, baselines = agent.values(observations, native)
            if baselines is None:
                return value, log_prob
            return value, log_prob, baselines

        def loss_model(observations, native, old_logprobs, advantages, returns, old_values):
            return ppo_loss(agent, observations, native, old_logprobs, advantages, returns, old_values, args)

        if args.compile:
            rollout_statistics = graph_compile(rollout_statistics)
            # Batched final-observation counts vary; avoid fixed-shape graph recaptures.
            value_model = torch.compile(value_model, fullgraph=True, dynamic=True,
                                        options={"triton.cudagraphs": False})
            loss_model = torch.compile(loss_model, mode=args.compile_mode, fullgraph=True, dynamic=False)
        gae_fn = get_gae_fn(compiled=args.compile, mode=args.compile_mode)
        obs_shape = envs.single_observation_space.shape
        # The rollout never touches the GPU: act from an FP32 host mirror of the
        # actor trunk, run the token stream and draws in C, stage in pinned
        # memory, upload once per rollout. The chain owns its random stream.
        host_actor = ResidualHostMirror(agent.actor, args.num_envs)
        action_low, action_high = (buffer.cpu().numpy() for buffer in (agent.action_low, agent.action_high))
        sample_actions = ARMTPSampler(agent.chain, args.num_envs, action_low, action_high, args.seed)

        def act(observations):
            native, action = sample_actions(*host_actor(observations))
            if not np.isfinite(action).all():
                raise FloatingPointError("policy produced nonfinite actions")
            return native, action.reshape((args.num_envs,) + agent.action_shape)

        transfer = RolloutTransfer(args.num_steps, args.num_envs, obs_shape, device,
                                   non_blocking=args.non_blocking_transfers,
                                   fields={"observations": obs_shape, "native_actions": (d,)})
        resources.callback(transfer.close)
        bootstraps = TruncationBootstrapCache(args.num_steps, args.num_envs, obs_shape)
        obs_norm = VectorObsNorm(args.num_envs, obs_shape)
        rew_norm = VectorRewardNorm(args.num_envs, args.gamma)
        # Shuffling must not consume the policy sampler's random stream.
        shuffle_generator = torch.Generator(device=device).manual_seed(args.seed)
        max_updates = args.update_epochs * ((args.batch_size + args.minibatch_size - 1) // args.minibatch_size)
        update_metrics = torch.empty((max_updates, 6), device=device)
        grad_norms = torch.empty((max_updates, 2), device=device)
        sample_count = min(1024, args.batch_size)
        sample_positions = torch.arange(sample_count, device=device)
        diagnostic_indices = (sample_positions * max(1, args.batch_size // sample_count)
                              + sample_positions % args.num_envs) % args.batch_size
        timer = PhaseTimer()
        start_time = time.perf_counter()
        suppress = np.zeros(args.num_envs, dtype=bool)

        def warmup_action(observations):
            return act(observations)[1]

        if horizon:
            phases = compute_phase_offsets(args.num_envs, horizon, args.seed)
            writer.add_text("initial_phase_offsets", ",".join(map(str, phases)))
            warm = run_phase_warmup(envs, obs_norm=obs_norm, rew_norm=rew_norm,
                                    act_fn=warmup_action, horizon=horizon,
                                    phase_offsets=phases, seed=args.seed)
            next_obs_np, global_step, suppress = warm.next_obs, warm.transitions, warm.suppress_mask
        else:
            raw_obs, _ = envs.reset(seed=args.seed)
            next_obs_np, global_step = obs_norm.normalize(raw_obs), 0
        writer.add_scalar("timing/warmup_s", time.perf_counter() - start_time, global_step)
        interval_start, interval_step = time.perf_counter(), global_step

        for iteration in range(1, args.num_iterations + 1):
            if args.anneal_lr:
                set_learning_rates(optimizer, args, 1.0 - (iteration - 1.0) / args.num_iterations)
            bootstraps.reset()
            host_actor.refresh()
            sample_actions.refresh()
            for step in range(args.num_steps):
                with timer.span("rollout", use_cuda=False):
                    obs_step = next_obs_np
                    native, host_action = act(obs_step)
                with timer.span("env", use_cuda=False):
                    raw_obs, raw_reward, terms, truncs, infos = envs.step(host_action)
                with timer.span("normalize_transfer", use_cuda=False):
                    reward = rew_norm.normalize(raw_reward, terms)
                    next_obs_np, transition_obs = obs_norm.normalize_step(raw_obs, terms, truncs, infos)
                    bootstraps.push_normalized(step, truncs, transition_obs)
                    transfer.push(step, reward, terms, truncs, observations=obs_step, native_actions=native)
                global_step += args.num_envs
                for index, info in enumerate(infos.get("final_info", ())):
                    if info and "episode" in info:
                        if suppress[index]:
                            suppress[index] = False
                            continue
                        episode_return = float(info["episode"]["r"])
                        print(f"global_step={global_step}, episodic_return={episode_return}")
                        writer.add_scalar("charts/episodic_return", episode_return, global_step)
                        writer.add_scalar("charts/episodic_length", float(info["episode"]["l"]), global_step)

            with timer.span("gae"), torch.no_grad():
                batch = transfer.upload()
                b_obs = batch.fields["observations"].flatten(0, 1)
                b_native = batch.fields["native_actions"].flatten(0, 1)
                b_values, b_logprobs, *b_baselines = rollout_statistics(b_obs, b_native)
                values = b_values.view(args.num_steps, args.num_envs)
                next_obs = transfer.observation(next_obs_np)
                tail_value = value_model(next_obs).flatten()
                truncation_values = bootstraps.resolve(value_model, device)
                advantages, returns = gae_fn(
                    batch.rewards, values, batch.terminations, batch.truncations,
                    truncation_values, tail_value, args.gamma, args.gae_lambda,
                )
                b_advantages = advantages.flatten().clone()
                if b_baselines:
                    # Per-joint advantages A - delta_i(s, a_<i); joint 0 keeps A.
                    b_joint_advantages = b_advantages.unsqueeze(-1) - b_baselines[0]
                else:
                    b_joint_advantages = b_advantages
                b_returns = returns.flatten().clone()
            updates = 0
            with timer.span("update"):
                for epoch in range(args.update_epochs):
                    for indices in device_minibatches(args.batch_size, args.minibatch_size, device, shuffle_generator):
                        if args.compile:
                            torch.compiler.cudagraph_mark_step_begin()
                        loss, metrics = loss_model(
                            b_obs[indices], b_native[indices], b_logprobs[indices],
                            b_joint_advantages[indices], b_returns[indices], b_values[indices],
                        )
                        optimizer.zero_grad(set_to_none=True)
                        loss.backward()
                        grad_norms[updates, 0] = nn.utils.clip_grad_norm_(actor_parameters, args.max_grad_norm, foreach=True)
                        grad_norms[updates, 1] = nn.utils.clip_grad_norm_(critic_parameters, args.max_grad_norm, foreach=True)
                        optimizer.step()
                        normalize_matrices()
                        update_metrics[updates].copy_(metrics)
                        updates += 1
                    # Preserve last-minibatch KL, checked after a complete epoch.
                    # This optional control-flow synchronization is intentional.
                    if args.target_kl is not None and update_metrics[updates - 1, 4] > args.target_kl:
                        break

            last = update_metrics[updates - 1]
            with torch.no_grad():
                sample_obs = b_obs[diagnostic_indices]
                sample_latent = agent.actor.features(sample_obs)
                diagnostics = agent.chain.diagnostics(sample_latent, agent.actor.readout(sample_latent),
                                                      b_native[diagnostic_indices])
                if b_baselines:
                    # Fraction of advantage variance the first k joints explain, k = 1 and d - 1.
                    explained = 1 - b_joint_advantages.var(0) / b_advantages.var()
                    diagnostics["chain/baseline_explained_first"] = explained[1]
                    diagnostics["chain/baseline_explained_last"] = explained[-1]
            logged = gather_metrics({
                "losses/policy_loss": last[0], "losses/value_loss": last[1],
                "losses/entropy": last[2], "losses/old_approx_kl": last[3],
                "losses/approx_kl": last[4], "losses/clipfrac": update_metrics[:updates, 5].mean(),
                "losses/explained_variance": explained_variance(b_values, b_returns),
                "grad/actor_preclip_norm": grad_norms[:updates, 0].mean(),
                "grad/critic_preclip_norm": grad_norms[:updates, 1].mean(),
                "grad/actor_clip_fraction": (grad_norms[:updates, 0] > args.max_grad_norm).float().mean(),
                "grad/critic_clip_fraction": (grad_norms[:updates, 1] > args.max_grad_norm).float().mean(),
                **diagnostics,
            })
            if any(not np.isfinite(value) for name, value in logged.items()
                   if name != "losses/explained_variance"):
                raise FloatingPointError("nonfinite PPO learner metrics")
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
            model_path = Path(f"runs/{run_name}/checkpoint.pt")
            torch.save({
                "agent": agent.state_dict(), "args": vars(args), "global_step": global_step,
                "obs_norm": {name: getattr(obs_norm, name).copy() for name in ("means", "variances", "counts")},
                "source": source,
            }, model_path)
            print(f"model saved to {model_path}")
    finally:
        resources.close()


if __name__ == "__main__":
    main()

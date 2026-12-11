# sepclip_epinet_moments_v4: regress signed gain and cost before taking their ratio.
# Averaging clipped per-trajectory optima overweights cases where the cost is tiny.
# Evaluate the v2 rule in shadow on the next rollout under the same policy.
# Hypothesis: Shared epistemic indices distinguish uncertain bootstrap differences from common value offsets.
# Fit a linear-index Epinet and a lagged horizon gate jointly once per rollout.
# Policy only: mix GAE horizons when longer traces reduce bootstrap uncertainty.
# The scalar critic, host sampler and captured PPO minibatches remain unchanged.
import os
import random
import time
from contextlib import ExitStack
from dataclasses import dataclass

import gymnasium as gym
import numpy as np
import torch
import torch.nn.functional as F
import tyro
from torch import nn, optim
from torch.distributions import Beta
from torch.utils.tensorboard import SummaryWriter

from cleanrl.shared.host_actor import SiTUGLUBranch, init_situglu_branch, situ_glu
from cleanrl.shared.mujoco_env import make_mujoco_vector_env, make_rollout_step
from cleanrl.shared.ppo_loop import (
    TruncationBootstrapCache,
    device_minibatches,
    explained_variance,
    gather_metrics,
    get_gae_fn,
)
from cleanrl.shared.rollout_graph import graph_compile
from cleanrl.shared.rollout_transfer import RolloutTransfer
from cleanrl.shared.rollout_update import RolloutUpdate
from cleanrl.shared.runtime import configure_runtime
from cleanrl.shared.sampling import make_beta_sampler, sample_beta_actions
from cleanrl.shared.sepclip_host_v1 import ResidualHostMirror
from cleanrl.shared.splitk_linear import splitk_linear
from cleanrl.shared.staggered_envs import (
    compute_phase_offsets,
    episode_horizon,
    run_phase_warmup,
)
from cleanrl.shared.timing import PhaseTimer
from cleanrl.shared.vector_norm import VectorObsNorm, VectorRewardNorm

SAMPLE_EPS = 1e-6
NATIVE_TASKS = frozenset(("HalfCheetah-v4", "Hopper-v4", "Walker2d-v4"))


@dataclass
class Args:
    exp_name: str = os.path.basename(__file__)[: -len(".py")]
    """the name of this experiment"""
    long_lambda: float = 0.99
    """Second actor trace. The critic always uses gae_lambda."""
    short_lambda: float = 0.95
    """Short actor trace. With 0.95 the actor reuses the critic trace."""
    actor_mix: bool = True
    """Disable to measure Epinet cost with the original PPO learning signal."""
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

    # Algorithm specific arguments
    env_id: str = "HalfCheetah-v4"
    """the id of the environment"""
    total_timesteps: int = 8000000
    """total timesteps of the experiments"""
    learning_rate: float = 0.0024
    """the learning rate of the optimizer"""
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
    norm_adv: bool = True
    """Toggles advantages normalization"""
    clip_coef: float = 0.2
    """lower policy ratio clipping coefficient, also the value clipping radius"""
    clip_coef_upper: float = 0.28
    """upper policy ratio clipping coefficient"""
    clip_vloss: bool = True
    """Toggles whether or not to use a clipped loss for the value function, as per the paper."""
    ent_coef: float = 0.0
    """coefficient of the entropy"""
    vf_coef: float = 0.5
    """coefficient of the value function"""
    max_grad_norm: float = 0.5
    """the maximum norm for the gradient clipping"""
    target_kl: float | None = None
    """the target KL divergence threshold"""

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
    splitk_chunks: int = 64
    """row blocks for split-K weight gradients (0 = BLAS gradients, bit-identical to the control)"""
    capture_update: bool = True
    """replay the whole optimizer step as one CUDA graph (requires --compile)"""

    # to be filled in runtime
    batch_size: int = 0
    """the batch size (computed in runtime)"""
    minibatch_size: int = 0
    """the mini-batch size (computed in runtime)"""
    num_iterations: int = 0
    """the number of iterations (computed in runtime)"""


def layer_init(layer, std=2**0.5, bias_const=0.0):
    torch.nn.init.orthogonal_(layer.weight, std)
    torch.nn.init.constant_(layer.bias, bias_const)
    return layer


class ResidualMLP(nn.Module):
    """Unit residual directions with variance-restored branches and readouts."""

    def __init__(self, observation_dim, output_dim, output_std, splitk_chunks=0):
        super().__init__()
        self.splitk_chunks = int(splitk_chunks)

        def stage(in_dim):
            return nn.Sequential(init_situglu_branch(SiTUGLUBranch(in_dim, 64)))

        self.first = stage(observation_dim)
        self.second = stage(64)
        self.head = nn.Sequential(layer_init(nn.Linear(64, output_dim), std=output_std))
        self.readout_gain = nn.Parameter(torch.ones(output_dim))

    def _linear(self, x, layer):
        if self.splitk_chunks:
            return splitk_linear(x, layer.weight, layer.bias, self.splitk_chunks)
        return layer(x)

    def _stage(self, stage, x):
        branch = stage[0]
        return self._linear(situ_glu(self._linear(x, branch.gate), self._linear(x, branch.up)), branch.down)

    def features(self, x):
        h = F.normalize(self._stage(self.first, x), p=2, dim=-1)
        branch = F.normalize(self._stage(self.second, 8.0 * h), p=2, dim=-1)
        return 8.0 * F.normalize(h + branch, p=2, dim=-1)

    def readout(self, features):
        return self.readout_gain * self._linear(features, self.head[0])

    def forward(self, x):
        return self.readout(self.features(x))


class Epinet(nn.Module):
    """V_z = V + u @ z. A single z ~ N(0,I) indexes a whole value function."""

    rank = 16

    def __init__(self, obs_dim, device, generator):
        super().__init__()
        # Observation prior stays fixed even when PPO relearns its feature map.
        def normal(rows, cols):
            return torch.randn(rows, cols, generator=generator, device=device) / rows**0.5

        self.register_buffer("projection", normal(obs_dim, 128))
        self.register_buffer("prior", normal(64, self.rank) / self.rank**0.5)
        # Refit from scratch on each fresh rollout. The last three columns
        # predict conditional gain, cost and the v2 gate from pre-action features.
        self.register_buffer("weights", torch.zeros(128, self.rank + 3, device=device))

    def forward(self, obs, hidden):
        # Independent bases keep the learned residual from trivially copying the prior.
        fixed, prior_features = F.silu(obs @ self.projection).chunk(2, dim=-1)
        features = torch.cat((fixed, hidden.detach()), dim=-1)
        prior = prior_features @ self.prior
        prediction = features @ self.weights
        return features, prior, prior + prediction[:, :self.rank], prediction[:, self.rank:]

    def fit(self, features, prior, target, gate_target):
        # A ridge penalty relative to the number of rows stabilizes redundant
        # features. Solve all hypotheses and the gate with one factorization.
        rhs = torch.cat((target - prior, gate_target), dim=1)
        gram = features.T @ features
        gram.diagonal().add_(0.01 * features.shape[0])
        solution, info = torch.linalg.solve_ex(gram, features.T @ rhs)
        self.weights.copy_(solution)
        return info


def bootstrap_moments(short, long, advantage_gap):
    """Minimize ||short + w (long-short)||² + w² * gap² over [0,1].

    short/long are return loadings, excluding the common current-state
    baseline. The realized extra trace energy is a conservative proxy for
    added sampling noise, not an independent estimate of trajectory variance.
    """
    difference = short - long
    gain = (short * difference).sum(-1)
    cost = difference.square().sum(-1) + advantage_gap.square()
    return gain, cost


def risk_weight(gain, cost):
    # A negative predicted squared error indicates extrapolation by the linear
    # fit. Use the short horizon when there is no supported curvature.
    return torch.where(cost > 0, (gain / (cost + 1e-8)).clamp(0, 1), 0.0)


def risk_change(weight, gain, cost):
    return (weight * (weight * cost - 2 * gain)).mean()


def vector_gae(gae, rewards, values, terms, truncs, finals, tail, gamma, lam):
    """Treat independent index coordinates as lanes of the shared CUDA GAE."""
    width = values.shape[-1]
    advantages, returns = gae(
        rewards.flatten(1), values.flatten(1), terms.repeat_interleave(width, dim=1),
        truncs.repeat_interleave(width, dim=1), finals.flatten(1), tail.flatten(), gamma, lam,
    )
    return advantages.view_as(values), returns.view_as(values)


@torch.no_grad()
def epistemic_advantages(epinet, gae, args, batch, values, tail, finals, features, prior, gate, generator):
    # Column 0 is the original value prediction. Remaining columns are the
    # coefficients of the same z at every state, including timeout bootstraps.
    terms, truncs = batch.terminations, batch.truncations
    rewards = torch.zeros_like(values)
    rewards[..., 0] = batch.rewards
    inputs = (gae, rewards, values, terms, truncs, finals, tail, args.gamma)
    critic_adv, critic = vector_gae(*inputs, args.gae_lambda)
    short_adv, short = (critic_adv, critic) if args.short_lambda == args.gae_lambda else vector_gae(
        *inputs, args.short_lambda
    )
    long_adv, long = vector_gae(*inputs, args.long_lambda)
    gap = long_adv[..., 0] - short_adv[..., 0]
    gain, cost = bootstrap_moments(short[..., 1:], long[..., 1:], gap)
    hindsight = risk_weight(gain, cost)
    target_gate = torch.stack((gain, cost, hindsight), dim=-1)
    old_gain, old_cost, shadow = gate.view(*gap.shape, 3).unbind(-1)
    shadow = shadow.clamp(0, 1)
    gate = risk_weight(old_gain, old_cost)
    returns = critic[..., 0]
    advantages = short_adv[..., 0]
    if args.actor_mix:
        advantages = advantages + gate.view_as(gap) * gap

    # Wild bootstrap: perturb each TD innovation once, then accumulate the
    # same short trace. Never add artificial noise to the horizon comparison.
    next_v = torch.cat((values[1:, :, 0], tail[None, :, 0]))
    next_v = torch.where(truncs.bool(), finals[..., 0], next_v)
    delta = batch.rewards + args.gamma * (1 - terms) * next_v - values[..., 0]
    noise = torch.randn((*delta.shape, epinet.rank), device=values.device, generator=generator)
    noise.mul_(delta.unsqueeze(-1) / epinet.rank**0.5)
    zeros = torch.zeros_like(noise)
    _, perturbation = vector_gae(gae, noise, zeros, terms, truncs, zeros, zeros[0], args.gamma, args.gae_lambda)
    target = critic[..., 1:] + perturbation
    info = epinet.fit(features, prior, target.flatten(0, 1), target_gate.flatten(0, 1))
    return advantages, returns, {
        "epinet/risk_change": risk_change(gate, gain, cost),
        "epinet/v2_risk_change": risk_change(shadow, gain, cost),
        "epinet/constant_risk_change": risk_change(0.31, gain, cost),
        "epinet/v2_weight": shadow.mean(),
        "epinet/v2_mse_gain_over_constant": (
            (hindsight - 0.31).square() - (hindsight - shadow).square()
        ).mean(),
        "epinet/gain": gain.mean(),
        "epinet/cost": cost.mean(),
        "epinet/invalid_cost": (old_cost <= 0).float().mean(),
        "epinet/solve_info": info.float(),
        "epinet/long_weight": gate.mean(),
        "epinet/long_weight_std": gate.std(unbiased=False),
        "epinet/value_variance": values[..., 1:].square().sum(-1).mean(),
        "epinet/advantage_variance": short_adv[..., 1:].square().sum(-1).mean(),
        "epinet/relative_correction": (
            (advantages - short_adv[..., 0]).square().mean() / (short_adv[..., 0].square().mean() + 1e-8)
        ).sqrt(),
        "epinet/trace_gap_rms": gap.square().mean().sqrt(),
    }


class Agent(nn.Module):
    def __init__(self, envs, splitk_chunks=0):
        super().__init__()
        space = envs.single_action_space
        if not isinstance(space, gym.spaces.Box):
            raise TypeError("Beta PPO requires a Box action space")
        low, high = np.asarray(space.low), np.asarray(space.high)
        if not (np.isfinite(low).all() and np.isfinite(high).all() and np.all(high > low)):
            raise ValueError("Beta PPO requires finite, strictly ordered action bounds")
        self.action_shape = tuple(space.shape)
        self.action_dim = int(np.prod(space.shape))
        observation_dim = int(np.prod(envs.single_observation_space.shape))
        self.register_buffer("action_low", torch.as_tensor(low.reshape(-1).copy(), dtype=torch.float32))
        self.register_buffer("action_high", torch.as_tensor(high.reshape(-1).copy(), dtype=torch.float32))
        self.register_buffer("action_scale", self.action_high - self.action_low)
        if not torch.isfinite(self.action_scale).all() or not (self.action_scale > 0).all():
            raise ValueError("action bounds must have a finite positive FP32 range")
        self.register_buffer("log_action_scale", self.action_scale.log())
        self.critic = ResidualMLP(observation_dim, 1, output_std=1.0, splitk_chunks=splitk_chunks)
        self.actor = ResidualMLP(
            observation_dim, 2 * self.action_dim, output_std=0.01, splitk_chunks=splitk_chunks
        )

    @torch.no_grad()
    def normalize_matrices(self):
        """Match nGPT's matrix axes without changing Adam moments or biases."""
        for trunk in (self.actor, self.critic):
            for stage in (trunk.first, trunk.second):
                branch = stage[0]
                for weight, dim in ((branch.gate.weight, 1), (branch.up.weight, 1), (branch.down.weight, 0)):
                    weight.div_(torch.linalg.vector_norm(weight, dim=dim, keepdim=True))
            weight = trunk.head[0].weight
            weight.div_(torch.linalg.vector_norm(weight, dim=1, keepdim=True))

    def get_value(self, x):
        return self.critic(x)

    def get_policy_and_value(self, x):
        alpha, beta = (F.softplus(self.actor(x)) + 1.0).chunk(2, dim=-1)
        return alpha, beta, self.critic(x)

    def action_logprob(self, alpha, beta, native_action):
        distribution = Beta(alpha, beta, validate_args=False)
        return (distribution.log_prob(native_action) - self.log_action_scale).sum(-1)

    def get_action_and_value(self, x, action=None):
        """Public API uses physical actions; training retains native samples."""
        alpha, beta, value = self.get_policy_and_value(x)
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
        return action, logprob, entropy, value


def ppo_loss(agent, observations, native_actions, old_logprobs, advantages, returns, old_values, args):
    """Pure clipped PPO loss on native Beta samples; no inverse action scaling."""
    alpha, beta, newvalue = agent.get_policy_and_value(observations)
    distribution = Beta(alpha, beta, validate_args=False)
    newlogprob = (distribution.log_prob(native_actions) - agent.log_action_scale).sum(-1)
    entropy = (distribution.entropy() + agent.log_action_scale).sum(-1)
    logratio = newlogprob - old_logprobs
    ratio = logratio.exp()
    with torch.no_grad():
        old_approx_kl = (-logratio).mean()
        approx_kl = ((ratio - 1) - logratio).mean()
        clipfrac = ((ratio < 1 - args.clip_coef) | (ratio > 1 + args.clip_coef_upper)).float().mean()
    if args.norm_adv:
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
    pg_loss1 = -advantages * ratio
    pg_loss2 = -advantages * torch.clamp(ratio, 1 - args.clip_coef, 1 + args.clip_coef_upper)
    pg_loss = torch.max(pg_loss1, pg_loss2).mean()
    newvalue = newvalue.view(-1)
    if args.clip_vloss:
        v_loss_unclipped = (newvalue - returns) ** 2
        v_clipped = old_values + torch.clamp(newvalue - old_values, -args.clip_coef, args.clip_coef)
        v_loss = 0.5 * torch.max(v_loss_unclipped, (v_clipped - returns) ** 2).mean()
    else:
        v_loss = 0.5 * ((newvalue - returns) ** 2).mean()
    entropy_loss = entropy.mean()
    loss = pg_loss - args.ent_coef * entropy_loss + v_loss * args.vf_coef
    metrics = torch.stack(
        (pg_loss.detach(), v_loss.detach(), entropy_loss.detach(), old_approx_kl, approx_kl, clipfrac)
    )
    return loss, metrics


def validate_args(args):
    if not 0 <= args.short_lambda <= args.long_lambda <= 1 or not 0 <= args.gae_lambda <= 1:
        raise ValueError("invalid actor or critic trace parameters")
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
    if not args.cuda:
        raise ValueError("the shared PPO trainer requires CUDA")
    if args.splitk_chunks < 0:
        raise ValueError("splitk_chunks must be non-negative")
    if args.capture_update and not args.compile:
        raise ValueError("--capture-update requires --compile")
    if args.capture_update and args.batch_size % args.num_minibatches:
        raise ValueError("--capture-update requires num_minibatches to divide the batch size")
    return args


def make_training_env(args, run_name):
    backend = args.env_backend
    if backend == "auto":
        backend = "native" if args.env_id in NATIVE_TASKS and gym.__version__ == "0.29.1" else "sync"
    return make_mujoco_vector_env(
        args.env_id,
        args.num_envs,
        backend=backend,
        num_threads=min(args.env_threads, args.num_envs),
        capture_video=args.capture_video,
        run_name=run_name,
    )


def main():
    args = validate_args(tyro.cli(Args))
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    # Inductor otherwise unrolls six lgamma-heavy terms into one giant AMD
    # kernel. Keep the two-component Beta inner sum, reduce actions in lanes.
    torch._inductor.config.unroll_reductions_threshold = 3
    configure_runtime(cudnn_deterministic=args.torch_deterministic, matmul_precision="highest", allow_tf32=False)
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

        wandb.init(
            project=args.wandb_project_name,
            entity=args.wandb_entity,
            sync_tensorboard=True,
            config=vars(args),
            name=run_name,
            monitor_gym=True,
            save_code=True,
        )
    writer = SummaryWriter(f"runs/{run_name}")
    resources = ExitStack()
    resources.callback(writer.close)
    try:
        writer.add_text(
            "hyperparameters",
            "|param|value|\n|-|-|\n" + "\n".join(f"|{key}|{value}|" for key, value in vars(args).items()),
        )
        writer.add_text(
            "policy", "Beta: alpha,beta=1+softplus(head); FP32; native-action storage; host actor mirror"
        )
        writer.add_text(
            "architecture",
            "residual SiTU-GLU; unit-L2 matrices and residual directions; sqrt(width) branch/readout scale; learned output gains; no learned mixing",
        )
        envs = make_training_env(args, run_name)
        resources.callback(envs.close)
        agent = Agent(envs, args.splitk_chunks).to(device)
        normalize_matrices = agent.normalize_matrices
        if args.compile:
            normalize_matrices = torch.compile(
                normalize_matrices, fullgraph=True, options={"triton.cudagraphs": False}
            )
        normalize_matrices()
        optimizer = optim.Adam(agent.parameters(), lr=args.learning_rate, eps=1e-5, fused=True)
        actor_parameters, critic_parameters = tuple(agent.actor.parameters()), tuple(agent.critic.parameters())
        epi_rng = torch.Generator(device=device).manual_seed(args.seed + 1)
        epinet = Epinet(envs.single_observation_space.shape[0], device, epi_rng)

        def critic_statistics(obs):
            hidden = agent.critic.features(obs)
            features, prior, u, gate = epinet(obs, hidden)
            return torch.cat((agent.critic.readout(hidden), u), dim=1), features, prior, gate

        def value_model(obs):
            return critic_statistics(obs)[0]

        def rollout_statistics(observations, native):
            alpha, beta = (F.softplus(agent.actor(observations)) + 1.0).chunk(2, dim=-1)
            return (*critic_statistics(observations), agent.action_logprob(alpha, beta, native))

        def loss_model(**fields):
            return ppo_loss(agent, args=args, **fields)

        captured = None
        if args.compile:
            rollout_statistics = graph_compile(rollout_statistics)
            # Batched final-observation counts vary; avoid fixed-shape graph recaptures.
            value_model = torch.compile(
                value_model, fullgraph=True, dynamic=True, options={"triton.cudagraphs": False}
            )
            if not args.capture_update:
                loss_model = torch.compile(loss_model, mode=args.compile_mode, fullgraph=True, dynamic=False)
        # No CUDA-graph trees anywhere when the update is a manual graph: the
        # captured update and a live graph-tree peer are a known illegal access.
        gae_fn = get_gae_fn(compiled=args.compile, mode="default" if args.capture_update else args.compile_mode)
        obs_shape = envs.single_observation_space.shape
        # The rollout never touches the GPU: act from an FP32 host mirror of the
        # actor, stage everything in pinned memory, upload once per rollout.
        host_actor = ResidualHostMirror(agent.actor, args.num_envs)

        # An altered actor must have a matching rollout implementation.
        # Probe it before collecting a single transition without consuming RNG.
        @torch.no_grad()
        def check_mirror(probe):
            alpha, beta, _ = agent.get_policy_and_value(torch.as_tensor(probe, device=device))
            host_params = F.softplus(torch.as_tensor(host_actor(probe), device=device)) + 1
            torch.testing.assert_close(host_params, torch.cat((alpha, beta), dim=1), rtol=2e-5, atol=2e-6)

        check_mirror(np.random.default_rng(args.seed).normal(size=(args.num_envs, *obs_shape)).astype(np.float32))
        rollout_step = make_rollout_step(envs)
        action_low, action_high = (buffer.cpu().numpy() for buffer in (agent.action_low, agent.action_high))
        sampler = np.random.default_rng(args.seed)
        sample_actions = make_beta_sampler(args.num_envs, agent.action_dim, action_low, action_high)

        def act(observations):
            native, action = sample_actions(host_actor(observations), sampler)
            if not np.isfinite(action).all():
                raise FloatingPointError("policy produced nonfinite actions")
            return native, action.reshape((args.num_envs,) + agent.action_shape)

        transfer = RolloutTransfer(
            args.num_steps,
            args.num_envs,
            obs_shape,
            device,
            non_blocking=args.non_blocking_transfers,
            fields={"observations": obs_shape, "native_actions": (agent.action_dim,)},
        )
        resources.callback(transfer.close)
        bootstraps = TruncationBootstrapCache(args.num_steps, args.num_envs, obs_shape)
        obs_norm = VectorObsNorm(args.num_envs, obs_shape)
        rew_norm = VectorRewardNorm(args.num_envs, args.gamma)
        # Shuffling must not consume the policy sampler's CUDA random stream.
        shuffle_generator = torch.Generator(device=device).manual_seed(args.seed)
        max_updates = args.update_epochs * ((args.batch_size + args.minibatch_size - 1) // args.minibatch_size)
        update_metrics = torch.empty((max_updates, 6), device=device)
        grad_norms = torch.empty((max_updates, 2), device=device)
        timer = PhaseTimer()
        start_time = time.perf_counter()
        suppress = np.zeros(args.num_envs, dtype=bool)

        def warmup_action(observations):
            return act(observations)[1]

        if horizon:
            phases = compute_phase_offsets(args.num_envs, horizon, args.seed)
            writer.add_text("initial_phase_offsets", ",".join(map(str, phases)))
            warm = run_phase_warmup(
                envs,
                obs_norm=obs_norm,
                rew_norm=rew_norm,
                act_fn=warmup_action,
                horizon=horizon,
                phase_offsets=phases,
                seed=args.seed,
            )
            next_obs_np, global_step, suppress = warm.next_obs, warm.transitions, warm.suppress_mask
        else:
            raw_obs, _ = envs.reset(seed=args.seed)
            next_obs_np, global_step = obs_norm.normalize(raw_obs), 0
        writer.add_scalar("timing/warmup_s", time.perf_counter() - start_time, global_step)
        interval_start, interval_step = time.perf_counter(), global_step

        for iteration in range(1, args.num_iterations + 1):
            if args.anneal_lr:
                lr = (1.0 - (iteration - 1.0) / args.num_iterations) * args.learning_rate
                if captured is not None:
                    captured.set_learning_rate(lr)
                else:
                    optimizer.param_groups[0]["lr"] = lr
            bootstraps.reset()
            host_actor.refresh()
            if iteration == 2:
                check_mirror(next_obs_np)
            for step in range(args.num_steps):
                with timer.span("rollout", use_cuda=False):
                    obs_step = next_obs_np
                    native, host_action = act(obs_step)
                with timer.span("env", use_cuda=False):
                    raw_obs, raw_reward, terms, truncs, infos = rollout_step(host_action)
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

            if iteration == 1:
                print("Compiling rollout statistics and GAE")
            with timer.span("gae"), torch.no_grad():
                batch = transfer.upload()
                b_obs = batch.fields["observations"].flatten(0, 1)
                b_native = batch.fields["native_actions"].flatten(0, 1)
                packed, features, prior, gate, b_logprobs = rollout_statistics(b_obs, b_native)
                b_values = packed[:, 0].contiguous()
                values = packed.view(args.num_steps, args.num_envs, -1)
                next_obs = transfer.observation(next_obs_np)
                final_obs, slots = bootstraps.entries(device)
                boundary = value_model(torch.cat((next_obs, final_obs)))
                tail = boundary[:args.num_envs]
                finals = torch.zeros_like(packed)
                finals.index_copy_(0, slots, boundary[args.num_envs:])
                advantages, returns, epi_metrics = epistemic_advantages(
                    epinet, gae_fn, args, batch, values, tail, finals.view_as(values),
                    features, prior, gate, epi_rng,
                )
                b_advantages = advantages.flatten().contiguous()
                b_returns = returns.flatten().contiguous()
            updates = 0
            with timer.span("update"):
                # Add row-aligned inputs here and in ppo_loss. Both update paths
                # consume this dictionary, including any custom auxiliary targets.
                fields = {
                    "observations": b_obs,
                    "native_actions": b_native,
                    "old_logprobs": b_logprobs,
                    "advantages": b_advantages,
                    "returns": b_returns,
                    "old_values": b_values,
                }
                if args.capture_update:
                    if captured is None:
                        print("Compiling and capturing PPO update")
                        captured = RolloutUpdate(
                            loss_model,
                            optimizer,
                            fields,
                            args.minibatch_size,
                            modules=(agent,),
                            clip_groups=(actor_parameters, critic_parameters),
                            max_grad_norm=args.max_grad_norm,
                            post_step=normalize_matrices,
                        )
                    else:
                        captured.stage(**fields)
                for epoch in range(args.update_epochs):
                    for indices in device_minibatches(
                        args.batch_size, args.minibatch_size, device, shuffle_generator
                    ):
                        if captured is not None:
                            metrics, norms = captured(indices)
                            update_metrics[updates].copy_(metrics)
                            grad_norms[updates].copy_(norms)
                            updates += 1
                            continue
                        if args.compile:
                            torch.compiler.cudagraph_mark_step_begin()
                        loss, metrics = loss_model(**{key: value[indices] for key, value in fields.items()})
                        optimizer.zero_grad(set_to_none=True)
                        loss.backward()
                        grad_norms[updates, 0] = nn.utils.clip_grad_norm_(
                            actor_parameters, args.max_grad_norm, foreach=True
                        )
                        grad_norms[updates, 1] = nn.utils.clip_grad_norm_(
                            critic_parameters, args.max_grad_norm, foreach=True
                        )
                        optimizer.step()
                        normalize_matrices()
                        update_metrics[updates].copy_(metrics)
                        updates += 1
                    # Preserve last-minibatch KL, checked after a complete epoch.
                    # This optional control-flow synchronization is intentional.
                    if args.target_kl is not None and update_metrics[updates - 1, 4] > args.target_kl:
                        break

            last = update_metrics[updates - 1]
            logged = gather_metrics(
                {
                    **epi_metrics,
                    "losses/policy_loss": last[0],
                    "losses/value_loss": last[1],
                    "losses/entropy": last[2],
                    "losses/old_approx_kl": last[3],
                    "losses/approx_kl": last[4],
                    "losses/clipfrac": update_metrics[:updates, 5].mean(),
                    "losses/explained_variance": explained_variance(b_values, b_returns),
                    "grad/actor_preclip_norm": grad_norms[:updates, 0].mean(),
                    "grad/critic_preclip_norm": grad_norms[:updates, 1].mean(),
                }
            )
            if logged["epinet/solve_info"] != 0:
                raise FloatingPointError("Epinet ridge solve failed")
            if any(
                not np.isfinite(value) for name, value in logged.items() if name != "losses/explained_variance"
            ):
                raise FloatingPointError("nonfinite PPO learner metrics")
            for name, value in logged.items():
                writer.add_scalar(name, value, global_step)
            now = time.perf_counter()
            writer.add_scalar("charts/learning_rate", lr if args.anneal_lr else args.learning_rate, global_step)
            writer.add_scalar("charts/SPS", int(global_step / (now - start_time)), global_step)
            writer.add_scalar(
                "charts/interval_SPS", (global_step - interval_step) / (now - interval_start), global_step
            )
            for phase, timing in timer.summary().items():
                writer.add_scalar(f"timing/{phase}_s", timing["total_s"], global_step)
            timer.reset()
            print(f"SPS: {int(global_step / (time.perf_counter() - start_time))}")
            interval_start, interval_step = time.perf_counter(), global_step

        transfer.close()
        envs.close()
        if args.save_model:
            model_path = f"runs/{run_name}/{args.exp_name}.cleanrl_model"
            torch.save(
                {
                    "model": agent.state_dict(),
                    "epinet": epinet.state_dict(),
                    "obs_norm": {
                        key: torch.from_numpy(getattr(obs_norm, key)) for key in ("means", "variances", "counts")
                    },
                    "global_step": global_step,
                    "args": vars(args),
                },
                model_path,
            )
            print(f"model saved to {model_path}")
    finally:
        resources.close()


if __name__ == "__main__":
    main()

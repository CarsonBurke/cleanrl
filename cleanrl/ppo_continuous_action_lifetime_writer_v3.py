# Lifetime writer v3. Differentiate through the actual last normalized write
# using fresh PPO and value losses. Lifetime TD eligibility still teaches the
# rule about later consequences, including momentum and its own plasticity.
# Hypothesis: frequent local verification reduces dependence on noisy returns.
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

    lifetime_discount: float = 0.997
    """discount per learning decision, independent of the physics discount"""
    credit_decay: float = 1.0
    """eligibility decay per write, zero for the one-decision ablation"""
    local_feedback: float = 0.01
    """step for the normalized held-out gradient of each group"""
    learn_rule: bool = True
    """disable to keep the stochastic optimizer at initialization"""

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

    def forward(self, x):
        h = F.normalize(self._stage(self.first, x), p=2, dim=-1)
        branch = F.normalize(self._stage(self.second, 8.0 * h), p=2, dim=-1)
        return self.readout_gain * self._linear(8.0 * F.normalize(h + branch, p=2, dim=-1), self.head[0])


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


def lifetime_error(reward, previous_reward, continuation, previous_value, discount):
    # Residual value predicts discounted future improvements in raw reward.
    # Summing discounted differences weights every intermediate reward and
    # puts the remaining mass on the last one. The initial reward is fixed.
    return reward - previous_reward + discount * continuation - previous_value


def advance_trace(trace, score, discount, decay):
    return discount * decay * trace + score


def write_group(before, proposal, first, second, decision):
    """Use Adam as a proposal. Change direction, magnitude and future momentum."""
    delta = proposal - before
    direction = -first / (second.sqrt() + 1e-5)
    perpendicular = direction - delta * (direction @ delta) / (delta @ delta + 1e-12)
    relative = delta.norm() / (direction.norm() + 1e-8)
    update = (1 + decision[0]) * delta + decision[1] * relative * perpendicular
    # Coordinate-wise retention depends on agreement with the executed write.
    agreement = torch.tanh(update * direction / (update.abs().mean() + 1e-8))
    return before + update, first * (1 + decision[2] * agreement)


class LifetimeWriter:
    """One policy/value matrix also writes its own next parameters.

    Four rows of observations describe actor and critic trunks and readouts.
    The first four output columns parameterize Gaussian write decisions. The
    last column predicts remaining improvement, averaged over the groups.
    """
    def __init__(self, agent, args, device):
        self.groups = []
        for model in (agent.actor, agent.critic):
            self.groups.append((*model.first.parameters(), *model.second.parameters()))
            self.groups.append((*model.head.parameters(), model.readout_gain))
        self.axes = {}
        for model in (agent.actor, agent.critic):
            for stage in (model.first, model.second):
                branch = stage[0]
                self.axes.update({branch.gate.weight: 1, branch.up.weight: 1, branch.down.weight: 0})
            self.axes[model.head[0].weight] = 1
        self.feedback = args.local_feedback
        self.pending = None
        self.local_gradient = torch.zeros(13, 4, device=device)
        self.eye = torch.eye(len(self.groups), device=device)
        self.rule = torch.zeros(13, 5, device=device)
        self.trace = torch.zeros_like(self.rule[:, :4])
        self.previous_features = torch.zeros_like(self.rule[:, 4])
        self.previous_value = self.rule.new_zeros(())
        self.previous_reward = None
        self.gamma = args.lifetime_discount
        self.decay = args.credit_decay
        self.learn = args.learn_rule
        self.rng = torch.Generator(device=device).manual_seed(args.seed + 1)
        self.execute = graph_compile(write_group) if args.compile else write_group

    @staticmethod
    def flatten(group):
        return torch.cat([tensor.flatten() for tensor in group])

    @staticmethod
    def assign(group, flat):
        parts = flat.split([p.numel() for p in group])
        torch._foreach_copy_(list(group), [x.view_as(p) for x, p in zip(parts, group)])

    @torch.no_grad()
    def snapshot(self):
        return [self.flatten(group) for group in self.groups]

    def normalized(self, group, flat):
        chunks = flat.split([p.numel() for p in group])
        for p, chunk in zip(group, chunks):
            weight = chunk.view_as(p)
            if p in self.axes:
                weight = weight / torch.linalg.vector_norm(weight, dim=self.axes[p], keepdim=True)
            yield weight

    def verify(self, loss_fn, fields):
        """Join the loss graph to the previous write across in-place execution."""
        if self.pending is None:
            return
        features, latent, written = self.pending
        self.pending = None
        parameters = tuple(p for group in self.groups for p in group)
        loss, _ = loss_fn(**fields)
        upstream = torch.autograd.grad(loss, parameters)
        gradient, = torch.autograd.grad(written, latent, grad_outputs=upstream)
        # Prevent reward scale and changing value residuals from selecting
        # the relative step for the actor versus critic groups.
        self.local_gradient = features.T @ F.normalize(gradient, dim=1)

    def credit(self, reward, continuation):
        if self.previous_reward is None:
            return torch.zeros_like(reward)
        return lifetime_error(reward, self.previous_reward, continuation, self.previous_value, self.gamma)

    @torch.no_grad()
    def reinforce(self, error, plasticity):
        if self.learn:
            change = 0.002 * error * self.trace - self.feedback * self.local_gradient
            self.rule[:, :4].add_(change * plasticity[:, None])
            self.rule[:, 4].add_(0.1 * error * self.previous_features * plasticity)

    @torch.no_grad()
    def step(self, before, optimizer, reward, progress, metrics):
        groups, local = [], []
        for group, old in zip(self.groups, before):
            moments = [optimizer.state[p]["exp_avg"] for p in group]
            first = self.flatten(moments)
            second = self.flatten(optimizer.state[p]["exp_avg_sq"] for p in group)
            proposal = self.flatten(group)
            delta = proposal - old
            direction = -first / (second.sqrt() + 1e-5)
            local.append(torch.stack((
                F.cosine_similarity(delta, direction, dim=0),
                F.cosine_similarity(delta, old, dim=0),
                torch.log1p(100 * delta.norm() / (old.norm() + 1e-8)),
                direction.abs().mean(),
            )))
            groups.append((group, moments, old, proposal, first, second))

        shared = torch.stack((torch.ones_like(reward), reward / 10, progress, metrics[2] / 6, metrics[5]))
        features = F.normalize(torch.cat((self.eye, torch.stack(local), shared.expand(4, -1)), dim=1), dim=1)
        outputs = features @ self.rule
        means, value = outputs[:, :4], outputs[:, 4].mean()
        error = self.credit(reward, value)
        noise = torch.randn(means.shape, device=means.device, generator=self.rng)
        sigma = 0.25
        latent = means + sigma * noise
        decision = latent.tanh()
        # Exact score of the sampled latent, before the invertible squash.
        score = features.T @ (noise / sigma)
        # The current write cannot earn the reward that preceded its sampling.
        # Its fourth component allocates plasticity to the rule's own rows.
        plasticity = 1 + features.T @ decision[:, 3] / (features.abs().sum(0) + 1e-8)
        self.reinforce(error, plasticity)
        self.trace = advance_trace(self.trace, score, self.gamma, self.decay)
        self.previous_features = features.mean(0)
        self.previous_value, self.previous_reward = value, reward
        written = []
        with torch.enable_grad():
            latent.requires_grad_(True)
            for action, (group, moments, old, proposal, first, second) in zip(latent.tanh().unbind(), groups):
                weights, memory = self.execute(old, proposal, first, second, action)
                normalized = tuple(self.normalized(group, weights))
                written.extend(normalized)
                with torch.no_grad():
                    torch._foreach_copy_(list(group), list(normalized))
                    self.assign(moments, memory)
        self.pending = features, latent, tuple(written)
        return {
            "lifetime/local_gradient": self.local_gradient.norm(),
            "lifetime/reward": reward, "lifetime/value": value, "lifetime/td": error,
            "lifetime/trace_norm": self.trace.norm(), "lifetime/mean_rms": means.square().mean().sqrt(),
            "lifetime/rule_norm": self.rule.norm(), "lifetime/plasticity": plasticity.mean(),
        }

    @torch.no_grad()
    def finish(self, reward):
        error = self.credit(reward, torch.zeros_like(reward))
        self.reinforce(error, torch.ones_like(self.previous_features))
        return error


def validate_args(args):
    if not 0 <= args.lifetime_discount <= 1 or not 0 <= args.credit_decay <= 1:
        raise ValueError("lifetime discount and trace decay must be probabilities")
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
    configure_runtime(cudnn_deterministic=args.torch_deterministic, matmul_precision="highest", allow_tf32=False)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda")
    horizon = episode_horizon(args.env_id) if args.staggered_starts and args.num_envs > 1 else 0
    args.num_iterations = (args.total_timesteps - horizon * args.num_envs) // args.batch_size
    if args.num_iterations < 2:
        raise ValueError("total_timesteps must cover phase warmup and two full rollouts")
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
        lifetime = LifetimeWriter(agent, args, device)
        value_model = agent.get_value

        def rollout_statistics(observations, native):
            """Old log-probabilities and values for a whole uploaded rollout in one forward."""
            alpha, beta, value = agent.get_policy_and_value(observations)
            return value.flatten(), agent.action_logprob(alpha, beta, native)

        def loss_model(**fields):
            return ppo_loss(agent, args=args, **fields)

        verify_loss = graph_compile(loss_model) if args.compile else loss_model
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
            raw_returns = np.empty((args.num_steps, args.num_envs), dtype=np.float32)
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
                    raw_returns[step] = raw_reward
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

            reward_mean = torch.as_tensor(raw_returns.mean(), device=device)
            with timer.span("gae"), torch.no_grad():
                batch = transfer.upload()
                b_obs = batch.fields["observations"].flatten(0, 1)
                b_native = batch.fields["native_actions"].flatten(0, 1)
                b_values, b_logprobs = rollout_statistics(b_obs, b_native)
                values = b_values.view(args.num_steps, args.num_envs)
                next_obs = transfer.observation(next_obs_np)
                tail_value = value_model(next_obs).flatten()
                truncation_values = bootstraps.resolve(value_model, device)
                advantages, returns = gae_fn(
                    batch.rewards,
                    values,
                    batch.terminations,
                    batch.truncations,
                    truncation_values,
                    tail_value,
                    args.gamma,
                    args.gae_lambda,
                )
                b_advantages = advantages.flatten().clone()
                b_returns = returns.flatten().clone()
            updates = 0
            with timer.span("update"):
                before = lifetime.snapshot()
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
                lifetime.verify(verify_loss, fields)
                if iteration == args.num_iterations:
                    # This batch grades the last write. No unevaluated final proposal.
                    error = lifetime.finish(reward_mean)
                    writer.add_scalar("lifetime/td", error, global_step)
                    writer.add_scalar("lifetime/reward", reward_mean, global_step)
                    break
                if args.capture_update:
                    if captured is None:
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

                lifetime_metrics = lifetime.step(
                    before, optimizer, reward_mean, reward_mean.new_tensor(iteration / args.num_iterations),
                    update_metrics[updates - 1],
                )
            last = update_metrics[updates - 1]
            logged = gather_metrics(
                {
                    **lifetime_metrics,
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
                    "writer_rule": lifetime.rule,
                    "optimizer": optimizer.state_dict(),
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

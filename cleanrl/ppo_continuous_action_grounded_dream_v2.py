# grounded_dream_v2. v1 plus: surprises measured against noisy worlds, as dreamt;
# the real push re-anchored per dream with an importance weight; part of every
# world batch drawn from recent experience; unbiased action-effect diagnostic.
# v1 finding (seed 1, 1M): grounding 1 -> 6.9k, grounding 0 -> 7.7k, physics 10.2k.
# Beliefs are K world networks (a sampled stand-in for weights with a mean and
# a spread). A dream samples one world and holds it for the whole imagined life.
# The policy is pushed by
#   imagined score  +  grad log pi(a) * (real return - return imagined for a)
# where the imagined return is fixed BEFORE the outcome is learned from. The
# second term is zero when the worlds are right and corrects them when wrong.
# Order per chunk: act, compare with old worlds, push policy, then learn worlds.
# The score never reaches the worlds. The critic only shortens imagined lives.
# The real return is traced as world surprises, r + gV(s') - E_w[r + gV(s')].
# They are zero when the worlds are right. Tracing with ground_lambda < 1 leaves
# a bias first order in world error: lasting errors are only partly recovered.
# Known gap: pushes at imagined states are corrected only through the real ones. The policy has no memory, so it
# cannot plan to explore. HalfCheetah only (no terminations).
# Hypothesis: steps to a given return fall well below PPO, and the residual's
# share of the learning signal shrinks as the worlds improve.
# --world physics swaps in exact dynamics: the ceiling for better beliefs.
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

from cleanrl.shared.cuda_update import CudaGraphUpdate
from cleanrl.shared.hc_newton_v1 import HalfCheetah
from cleanrl.shared.host_actor import SiTUGLUBranch, init_situglu_branch, situ_glu
from cleanrl.shared.mujoco_env import make_mujoco_vector_env, make_rollout_step
from cleanrl.shared.ppo_loop import (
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
NATIVE_TASKS = frozenset(("HalfCheetah-v4",))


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

    # Algorithm specific arguments
    env_id: str = "HalfCheetah-v4"
    """the id of the environment"""
    total_timesteps: int = 1000000
    """total timesteps of the experiments"""
    learning_rate: float = 0.0024
    """the learning rate of the optimizer"""
    num_envs: int = 16
    """the number of parallel game environments"""
    num_steps: int = 256
    """the number of steps to run in each environment per policy rollout"""
    anneal_lr: bool = True
    """Toggle learning rate annealing for policy and value networks"""
    gamma: float = 0.99
    """the discount factor gamma"""
    gae_lambda: float = 0.95
    """the lambda for the general advantage estimation"""
    num_minibatches: int = 8
    """the number of mini-batches per dream"""
    update_epochs: int = 2
    """the K epochs over each dream"""
    world: str = "learned"
    """learned, or physics for exact HalfCheetah dynamics"""
    grounding: float = 1.0
    """weight of the real-minus-imagined push (1 = the derived estimator, 0 = off)"""
    ground_lambda: float = 0.95
    """trace length of the real push (1 removes the bias, at higher variance)"""
    dreams: int = 4
    """imagined batches per real chunk, each from the current policy"""
    dream_lanes: int = 4096
    """parallel imagined lives"""
    dream_steps: int = 32
    """imagined steps before the critic closes the life"""
    start_window: int = 65536
    """recent real transitions that half of the dreams start from; the rest use the new chunk"""
    num_worlds: int = 8
    """sampled worlds"""
    world_width: int = 256
    """hidden width of each world"""
    world_lr: float = 1e-3
    """learning rate of the worlds"""
    world_batch: int = 1024
    """rows per world per update"""
    world_updates: int = 200
    """world updates per real chunk"""
    recent_share: float = 0.25
    """share of each world batch drawn from recent_window; the rest from all history"""
    recent_window: int = 16384
    """real transitions that count as recent"""
    world_warmup_updates: int = 2000
    """world updates on the phase-warmup data"""
    snapshots: tuple[int, ...] = (50_000, 100_000, 200_000, 400_000, 700_000, 980_000)
    """real steps at which to save policy, worlds and chunk, before that chunk is used"""
    action_samples: int = 4
    """imagined samples per real state when averaging the worlds' own noise"""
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
    """imagined rows per dream (computed in runtime)"""
    chunk_size: int = 0
    """real rows per iteration (computed in runtime)"""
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


class LearnedWorlds(nn.Module):
    """K independent dynamics networks evaluated together. Inputs are (K, N, dim)."""

    def __init__(self, count, obs_dim, act_dim, width):
        super().__init__()
        self.count, self.obs_dim = count, obs_dim
        sizes = [obs_dim + act_dim, width, width, width, 2 * (obs_dim + 1)]
        self.weights, self.biases = nn.ParameterList(), nn.ParameterList()
        for fan_in, fan_out in zip(sizes, sizes[1:]):
            self.weights.append(nn.Parameter(torch.randn(count, fan_in, fan_out) / fan_in**0.5))
            self.biases.append(nn.Parameter(torch.zeros(count, 1, fan_out)))
        for name, size in (("in", sizes[0]), ("out", obs_dim + 1)):
            self.register_buffer(f"{name}_mean", torch.zeros(size))
            self.register_buffer(f"{name}_std", torch.ones(size))

    def raw(self, inputs):
        h = (inputs - self.in_mean) / self.in_std
        for layer, (weight, bias) in enumerate(zip(self.weights, self.biases)):
            h = torch.baddbmm(bias, h, weight)
            if layer < len(self.weights) - 1:
                # Normalized features bound every predicted change, so a wrong
                # world drifts at most linearly instead of exploding.
                h = F.silu(F.layer_norm(h, h.shape[-1:]))
        mean, spread = h.chunk(2, dim=-1)
        return mean, -10.0 + 12.0 * torch.sigmoid(spread)

    def forward(self, obs, action, noise=None):
        mean, logvar = self.raw(torch.cat((obs, action), dim=-1))
        if noise is not None:
            mean = mean + noise * (0.5 * logvar).exp()
        out = self.out_mean + self.out_std * mean
        return obs + out[..., :-1], out[..., -1]

    def loss(self, inputs, targets):
        mean, logvar = self.raw(inputs)
        square = (mean - (targets - self.out_mean) / self.out_std) ** 2
        # beta-NLL (0.5): plain NLL starves the dimensions it predicts worst.
        nll = 0.5 * (square * (-logvar).exp() + logvar) * (0.5 * logvar).exp().detach()
        return nll.sum(-1).mean(-1).sum(), square.mean(dim=(0, 1))

    @torch.no_grad()
    def fit_scales(self, inputs, targets):
        for name, data in (("in", inputs), ("out", targets)):
            std, mean = torch.std_mean(data, dim=0)
            getattr(self, f"{name}_mean").copy_(mean)
            getattr(self, f"{name}_std").copy_(std.clamp_min(1e-6))


class PhysicsWorld:
    """Exact dynamics. The observation is the full state except x, which nothing depends on."""

    count = 1

    def __init__(self, env_id):
        with gym.make(env_id) as reference:
            self.engine = HalfCheetah(reference.unwrapped.model, dtype=torch.float32)

    def __call__(self, obs, action, noise=None):
        flat = obs.reshape(-1, obs.shape[-1])
        state = flat.new_zeros(len(flat), 27)
        state[:, 1:18] = flat
        action = action.reshape(len(flat), -1).contiguous()
        self.engine.step(state, action, state)
        reward = state[:, 0] / 0.05 - 0.1 * action.square().sum(-1)
        return state[:, 1:18].reshape(obs.shape).contiguous(), reward.view(obs.shape[:-1])


class WarmupRecorder:
    """Keep the raw transitions of the phase warmup; the worlds learn from them."""

    def __init__(self, envs):
        self.envs, self.rows = envs, []

    def reset(self, **kwargs):
        obs, infos = self.envs.reset(**kwargs)
        self.current = np.array(obs)
        return obs, infos

    def reset_at(self, index):
        obs, info = self.envs.reset_at(index)
        self.current[index] = obs
        return obs, info

    def step(self, action):
        obs, reward, terms, truncs, infos = self.envs.step(action)
        after = final_observations(obs, truncs, infos)
        self.rows.append((self.current, np.array(action), after, np.array(reward)))
        self.current = np.array(obs)
        return obs, reward, terms, truncs, infos


def final_observations(obs, truncs, infos):
    after = np.array(obs)
    for index in np.flatnonzero(truncs):
        after[index] = infos["final_observation"][index]
    return after


def grounded_loss(agent, args, real_observations, real_actions, real_logprobs, residuals, **dream):
    """PPO on imagined rows plus the same surrogate on real rows, credited with what imagination missed."""
    loss, metrics = ppo_loss(agent, args=args, **dream)
    alpha, beta = (F.softplus(agent.actor(real_observations)) + 1.0).chunk(2, dim=-1)
    ratio = (agent.action_logprob(alpha, beta, real_actions) - real_logprobs).exp()
    clipped = torch.clamp(ratio, 1 - args.clip_coef, 1 + args.clip_coef_upper)
    ground = torch.max(-residuals * ratio, -residuals * clipped).mean()
    return loss + args.grounding * ground, torch.cat((metrics, ground.detach()[None]))


def validate_args(args):
    if min(args.num_envs, args.num_steps, args.num_minibatches, args.update_epochs) <= 0:
        raise ValueError("environment, rollout, minibatch and epoch counts must be positive")
    if args.env_backend not in {"auto", "native", "threaded", "sync"} or args.env_threads <= 0:
        raise ValueError("invalid environment backend or thread count")
    if args.env_id not in NATIVE_TASKS or args.world not in {"learned", "physics"}:
        raise ValueError("HalfCheetah-v4 with a learned or physics world is required")
    args.chunk_size = args.num_envs * args.num_steps
    args.batch_size = args.dream_lanes * args.dream_steps
    args.minibatch_size = args.batch_size // args.num_minibatches
    if args.batch_size % args.num_minibatches or args.batch_size % args.chunk_size:
        raise ValueError("a dream must hold whole minibatches and whole copies of the real chunk")
    if args.dream_lanes % args.num_worlds or args.dream_lanes % 2:
        raise ValueError("dream lanes must be even and divide evenly between worlds")
    if not args.staggered_starts or args.num_envs < 2:
        raise ValueError("the worlds first learn from the staggered warmup")
    if not (args.compile and args.capture_update):
        raise ValueError("this trainer always captures its updates")
    if not args.cuda:
        raise ValueError("the shared PPO trainer requires CUDA")
    if args.splitk_chunks < 0:
        raise ValueError("splitk_chunks must be non-negative")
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
    args.num_iterations = (args.total_timesteps - horizon * args.num_envs) // args.chunk_size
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

        @graph_compile
        def rollout_statistics(observations, native):
            alpha, beta, value = agent.get_policy_and_value(observations)
            return value.flatten(), agent.action_logprob(alpha, beta, native), alpha, beta

        def loss_model(**fields):
            return grounded_loss(agent, args, **fields)

        captured = None
        gae_fn = get_gae_fn(compiled=True, mode="default")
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
            fields={
                "observations": obs_shape,
                "native_actions": (agent.action_dim,),
                "raw_inputs": (obs_shape[0] + agent.action_dim,),
                "raw_after": obs_shape,
            },
        )
        resources.callback(transfer.close)
        obs_norm = VectorObsNorm(args.num_envs, obs_shape)
        rew_norm = VectorRewardNorm(args.num_envs, args.gamma)
        # Shuffling must not consume the policy sampler's CUDA random stream.
        shuffle_generator = torch.Generator(device=device).manual_seed(args.seed)
        max_updates = args.dreams * args.update_epochs * args.num_minibatches
        update_metrics = torch.empty((max_updates, 7), device=device)
        grad_norms = torch.empty((max_updates, 2), device=device)
        timer = PhaseTimer()
        start_time = time.perf_counter()
        suppress = np.zeros(args.num_envs, dtype=bool)

        def warmup_action(observations):
            return act(observations)[1]

        phases = compute_phase_offsets(args.num_envs, horizon, args.seed)
        recorder = WarmupRecorder(envs)
        warm = run_phase_warmup(
            recorder,
            obs_norm=obs_norm,
            rew_norm=rew_norm,
            act_fn=warmup_action,
            horizon=horizon,
            phase_offsets=phases,
            seed=args.seed,
        )
        next_obs_np, global_step, suppress = warm.next_obs, warm.transitions, warm.suppress_mask
        raw_now = recorder.current

        # Everything ever lived, in time order; row % num_envs is the env.
        obs_dim, act_dim = obs_shape[0], agent.action_dim
        capacity = global_step + args.num_iterations * args.chunk_size
        lived_inputs = torch.empty((capacity, obs_dim + act_dim), device=device)
        lived_targets = torch.empty((capacity, obs_dim + 1), device=device)
        before, acted, after, rewarded = (np.stack(column).astype(np.float32) for column in zip(*recorder.rows))
        lived = global_step
        lived_inputs[:lived] = torch.from_numpy(np.concatenate((before, acted), -1)).to(device).flatten(0, 1)
        lived_targets[:lived] = (
            torch.from_numpy(np.concatenate((after - before, rewarded[..., None]), -1)).to(device).flatten(0, 1)
        )
        dream_generator = torch.Generator(device=device).manual_seed(args.seed + 1)

        if args.world == "learned":
            worlds = LearnedWorlds(args.num_worlds, obs_dim, act_dim, args.world_width).to(device)
            worlds.fit_scales(lived_inputs[:lived], lived_targets[:lived])
            world_optimizer = optim.Adam(worlds.parameters(), lr=args.world_lr, fused=True)
            world_rows = (args.num_worlds, args.world_batch)
            world_update = CudaGraphUpdate(
                lambda rows: worlds.loss(lived_inputs[rows], lived_targets[rows]),
                world_optimizer,
                (torch.zeros(world_rows, dtype=torch.long, device=device),),
                modules=(worlds,),
            )
            world_step = graph_compile(worlds.forward)
        else:
            worlds = world_step = PhysicsWorld(args.env_id)

        def learn_worlds(updates):
            """Each world draws its own memories. Returns the one-step error left, per dimension."""
            if args.world != "learned":
                return None
            worlds.fit_scales(lived_inputs[:lived], lived_targets[:lived])
            recent = int(args.recent_share * args.world_batch)
            newest = max(0, lived - args.recent_window)
            for _ in range(updates):
                rows = torch.randint(lived, world_rows, device=device, generator=dream_generator)
                rows[:, :recent] = torch.randint(
                    newest, lived, (args.num_worlds, recent), device=device, generator=dream_generator
                )
                _, error = world_update(rows)
            return error.clone()

        learn_worlds(args.world_warmup_updates)

        def see(raw, mean, std):
            return ((raw - mean) / std).clamp(-10.0, 10.0)

        @graph_compile
        def dream_policy(raw, mean, std):
            seen = see(raw, mean, std)
            return (seen, *agent.get_policy_and_value(seen))

        dream_logprob = graph_compile(agent.action_logprob)

        @graph_compile
        def close(after, reward, mean, std, scale):
            """What each world says an action is worth."""
            seen = see(after, mean, std).flatten(0, 1)
            return reward * scale + args.gamma * agent.critic(seen).view(reward.shape)

        def imagined_worth(raw, action, mean, std, scale):
            shape = (worlds.count, *raw.shape)
            noise = torch.randn((*shape[:-1], obs_dim + 1), device=device)
            after, reward = world_step(raw.expand(shape), action.expand(worlds.count, *action.shape), noise)
            return close(after, reward, mean, std, scale)

        dream_shape = (args.dream_steps, args.dream_lanes)
        dreamt = {
            "observations": torch.empty((*dream_shape, obs_dim), device=device),
            "native_actions": torch.empty((*dream_shape, act_dim), device=device),
            "old_logprobs": torch.empty(dream_shape, device=device),
            "old_values": torch.empty(dream_shape, device=device),
        }
        dreamt_rewards = torch.empty(dream_shape, device=device)
        never = torch.zeros(dream_shape, device=device)
        lane_shape = (worlds.count, args.dream_lanes // worlds.count)

        def dream(means, stds, scale):
            """Live on from real states, each life inside one fixed world."""
            half = args.dream_lanes // 2
            fresh = torch.randint(lived - args.chunk_size, lived, (half,), device=device, generator=dream_generator)
            oldest = max(0, lived - args.start_window)
            recent = torch.randint(oldest, lived, (half,), device=device, generator=dream_generator)
            rows = torch.cat((fresh, recent))
            rows = rows[torch.randperm(args.dream_lanes, device=device, generator=dream_generator)]
            env = rows % args.num_envs
            mean, std = means[env], stds[env]
            raw = lived_inputs[rows, :obs_dim]
            for step in range(args.dream_steps):
                seen, alpha, beta, value = dream_policy(raw, mean, std)
                native, action = sample_beta_actions(alpha, beta, agent.action_low, agent.action_high)
                dreamt["observations"][step] = seen
                dreamt["native_actions"][step] = native
                dreamt["old_logprobs"][step] = dream_logprob(alpha, beta, native)
                dreamt["old_values"][step] = value.squeeze(-1)
                after, reward = world_step(
                    raw.view(*lane_shape, obs_dim),
                    action.view(*lane_shape, act_dim),
                    torch.randn((*lane_shape, obs_dim + 1), device=device),
                )
                raw = after.reshape(args.dream_lanes, obs_dim).clone()
                dreamt_rewards[step] = reward.reshape(-1)
            tail = dream_policy(raw, mean, std)[3].squeeze(-1).clone()
            return gae_fn(
                dreamt_rewards * scale, dreamt["old_values"], never, never, never, tail, args.gamma, args.gae_lambda
            )

        def trace(credit, truncations, decay):
            """Discounted sum along each real life, cut where the episode ends."""
            zeros = torch.zeros_like(credit)
            return gae_fn(
                credit, zeros, zeros, truncations, zeros, zeros[0], args.gamma, decay
            )[0].clone()

        def open_loop_error(inputs, rewards, truncations, length=50):
            """Replay the real actions in every world: fraction of real reward-sum variance missed."""
            starts = torch.arange(0, args.num_steps - length + 1, length, device=device)
            window = starts[:, None] + torch.arange(length, device=device)
            intact = (truncations[window[:, :-1]].sum(1) == 0).flatten()
            raw = inputs[starts, :, :obs_dim].flatten(0, 1).expand(worlds.count, -1, -1).contiguous()
            guess = real = 0.0
            errors = {}
            for step in range(length):
                action = inputs[starts + step, :, obs_dim:].flatten(0, 1).expand(worlds.count, -1, -1).contiguous()
                raw, reward = (part.clone() for part in world_step(raw, action))
                guess, real = guess + reward, real + rewards[starts + step].flatten()
                if step + 1 in (1, 10, length):
                    miss, truth = guess[:, intact] - real[intact], real[intact]
                    errors[f"belief/missed_h{step + 1}"] = miss.square().mean() / truth.var()
                    errors[f"belief/rmse_per_step_h{step + 1}"] = miss.square().mean().sqrt() / (step + 1)
            return errors

        writer.add_scalar("timing/warmup_s", time.perf_counter() - start_time, global_step)
        interval_start, interval_step = time.perf_counter(), global_step

        for iteration in range(1, args.num_iterations + 1):
            if args.anneal_lr:
                lr = (1.0 - (iteration - 1.0) / args.num_iterations) * args.learning_rate
                if captured is not None:
                    captured.set_learning_rate(lr)
                else:
                    optimizer.param_groups[0]["lr"] = lr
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
                    rew_norm.normalize(raw_reward, terms)
                    next_obs_np, _ = obs_norm.normalize_step(raw_obs, terms, truncs, infos)
                    transfer.push(
                        step,
                        raw_reward,
                        terms,
                        truncs,
                        observations=obs_step,
                        native_actions=native,
                        raw_inputs=np.concatenate((raw_now, host_action), axis=1),
                        raw_after=final_observations(raw_obs, truncs, infos),
                    )
                    raw_now = np.array(raw_obs)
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

            with timer.span("compare"), torch.no_grad():
                batch = transfer.upload()
                scale = torch.tensor(1.0 / np.sqrt(rew_norm.variances.mean() + 1e-8), dtype=torch.float32, device=device)
                means = torch.as_tensor(obs_norm.means, dtype=torch.float32, device=device)
                stds = torch.as_tensor(np.sqrt(obs_norm.variances + 1e-8), dtype=torch.float32, device=device)
                b_obs = batch.fields["observations"].flatten(0, 1)
                b_native = batch.fields["native_actions"].flatten(0, 1)
                inputs, after = batch.fields["raw_inputs"], batch.fields["raw_after"]
                flat_inputs = inputs.flatten(0, 1).contiguous()
                raw, action = (part.contiguous() for part in flat_inputs.split((obs_dim, act_dim), dim=1))
                env = torch.arange(args.chunk_size, device=device) % args.num_envs
                mean, std = means[env], stds[env]
                b_values, b_logprobs, alpha, beta = (x.clone() for x in rollout_statistics(b_obs, b_native))
                rewards = batch.rewards.flatten()

                # The worlds have not learned from this chunk yet.
                happened = close(after.flatten(0, 1)[None], rewards[None], mean, std, scale)[0].clone()
                samples = args.action_samples
                opinions = sum(imagined_worth(raw, action, mean, std, scale) for _ in range(samples)) / samples
                expected = opinions.mean(0)
                # Two independent baselines, so shared sampling luck cannot look like agreement.
                baselines = [torch.zeros_like(expected) for _ in range(2)]
                for draw in range(2 * samples):
                    other = sample_beta_actions(alpha, beta, agent.action_low, agent.action_high)[1]
                    baselines[draw % 2] += imagined_worth(raw, other, mean, std, scale).mean(0) / samples
                # Trace only what surprised the worlds. The critic's own errors are already
                # corrected inside the dream; tracing them here too would count them twice.
                real_shape = (args.num_steps, args.num_envs)
                residual = trace(
                    (happened - expected).view(real_shape), batch.truncations, args.ground_lambda
                ).flatten()
                full = trace(
                    (happened - b_values).view(real_shape), batch.truncations, args.gae_lambda
                ).flatten()
                logged_beliefs = {
                    "ground/share_of_signal": residual.var() / full.var(),
                    "ground/one_step_share": (happened - expected).var() / (happened - b_values).var(),
                    "ground/residual_std": residual.std(),
                    "ground/residual_mean": residual.mean(),
                    "ground/real_advantage_std": full.std(),
                    "belief/action_effect_correlation": torch.corrcoef(
                        torch.stack((expected - baselines[0], happened - baselines[1]))
                    )[0, 1],
                    "charts/real_reward": rewards.mean(),
                    **open_loop_error(inputs, batch.rewards, batch.truncations),
                }
                if worlds.count > 1:
                    logged_beliefs["belief/disagreement"] = opinions.std(0).mean()
                if any(global_step - args.chunk_size < due <= global_step for due in args.snapshots):
                    window = slice(max(0, lived - args.start_window), lived)
                    torch.save(
                        {
                            "global_step": global_step,
                            "args": vars(args),
                            "agent": agent.state_dict(),
                            "optimizer": optimizer.state_dict(),
                            "worlds": worlds.state_dict() if args.world == "learned" else None,
                            "means": means,
                            "stds": stds,
                            "scale": scale,
                            "chunk": {
                                "observations": b_obs,
                                "native_actions": b_native,
                                "logprobs": b_logprobs,
                                "inputs": flat_inputs,
                                "after": after.flatten(0, 1),
                                "rewards": rewards,
                                "truncations": batch.truncations,
                                "residual": residual,
                            },
                            # Starts at a multiple of num_envs, so row % num_envs stays the env.
                            "window_inputs": lived_inputs[window].clone(),
                        },
                        f"runs/{run_name}/snapshot_{global_step}.pt",
                    )
                lived_inputs[lived : lived + args.chunk_size] = flat_inputs
                lived_targets[lived : lived + args.chunk_size, :obs_dim] = after.flatten(0, 1) - raw
                lived_targets[lived : lived + args.chunk_size, obs_dim] = rewards
                lived += args.chunk_size
                copies = args.batch_size // args.chunk_size

            updates = 0
            for _ in range(args.dreams):
                with timer.span("dream"), torch.no_grad():
                    advantages, returns = dream(means, stds, scale)
                    spread = advantages.std() + 1e-8
                    fields = {name: tensor.flatten(0, 1) for name, tensor in dreamt.items()}
                    fields["advantages"] = ((advantages - advantages.mean()) / spread).flatten()
                    fields["returns"] = returns.flatten()
                    # The residual is in the dream's units, so it is quiet when the worlds are right.
                    # Clip from where this dream starts, as the imagined rows do; a fixed
                    # weight accounts for how far earlier dreams already moved the policy.
                    anchor = rollout_statistics(b_obs, b_native)[1].clone()
                    weight = (anchor - b_logprobs).exp()
                    fields["residuals"] = (weight * (residual - residual.mean()) / spread).repeat(copies)
                    fields["real_observations"] = b_obs.repeat(copies, 1)
                    fields["real_actions"] = b_native.repeat(copies, 1)
                    fields["real_logprobs"] = anchor.repeat(copies)
                with timer.span("update"):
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
                    for _ in range(args.update_epochs):
                        for indices in device_minibatches(
                            args.batch_size, args.minibatch_size, device, shuffle_generator
                        ):
                            metrics, norms = captured(indices)
                            update_metrics[updates].copy_(metrics)
                            grad_norms[updates].copy_(norms)
                            updates += 1
            with torch.no_grad():
                moved = rollout_statistics(b_obs, b_native)[1] - b_logprobs
                logged_beliefs["losses/real_approx_kl"] = (moved.exp() - 1 - moved).mean()
                logged_beliefs["ground/residual_over_dream"] = residual.std() / spread
                logged_beliefs["charts/dream_reward"] = dreamt_rewards.mean()
                logged_beliefs["charts/dream_reward_last"] = dreamt_rewards[-1].mean()
            with timer.span("learn_worlds"):
                error = learn_worlds(args.world_updates)
                if error is not None:
                    logged_beliefs["belief/fit_state_missed"] = error[:-1].mean()
                    logged_beliefs["belief/fit_reward_missed"] = error[-1]

            last = update_metrics[updates - 1]
            logged = gather_metrics(
                {
                    "losses/policy_loss": last[0],
                    "losses/value_loss": last[1],
                    "losses/entropy": last[2],
                    "losses/old_approx_kl": last[3],
                    "losses/approx_kl": last[4],
                    "losses/clipfrac": update_metrics[:updates, 5].mean(),
                    "losses/ground_loss": last[6],
                    "losses/explained_variance": explained_variance(fields["old_values"], fields["returns"]),
                    **logged_beliefs,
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

# Neural Epinet v11. One Gaussian hypothesis per lane for a whole episode.
# The conditional Beta policy amortizes improvement of Q_z via clipped PPO.
# Fit Q_z with same-index, one-step sampled SARSA and a persistent target.
# Independent action pairs estimate preferences without fitting to the very
# same action that supplied the reward. No value network or return traces.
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

from cleanrl.shared.epinet_q import Learner, state_action
from cleanrl.shared.host_actor import SiTUGLUBranch, init_situglu_branch, situ_glu
from cleanrl.shared.mujoco_env import make_mujoco_vector_env, make_rollout_step
from cleanrl.shared.ppo_loop import (
    device_minibatches,
    gather_metrics,
)
from cleanrl.shared.rollout_graph import graph_compile
from cleanrl.shared.rollout_transfer import RolloutTransfer
from cleanrl.shared.rollout_update import RolloutUpdate
from cleanrl.shared.runtime import configure_runtime
from cleanrl.shared.sampling import make_beta_sampler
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
    q_updates: int = 128
    """Q minibatches per rollout, independent of PPO epochs."""
    prior_scale: float = 1.0
    """Initial prior standard deviation in reward units."""
    bootstrap: bool = False
    """Use persistent half-space resampling of replay transitions."""
    posterior_mean: bool = False
    """Train the same conditional policy on the index-averaged Q control."""
    num_minibatches: int = 1
    """the number of mini-batches"""
    update_epochs: int = 10
    """the K epochs to update the policy"""
    norm_adv: bool = True
    """Toggles advantages normalization"""
    clip_coef: float = 0.2
    """lower policy ratio clipping coefficient"""
    clip_coef_upper: float = 0.28
    """upper policy ratio clipping coefficient"""
    ent_coef: float = 0.0
    """coefficient of the entropy"""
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
    """compile policy statistics and PPO loss"""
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
        self.actor = ResidualMLP(
            observation_dim + 2, 2 * self.action_dim, output_std=0.01, splitk_chunks=splitk_chunks
        )

    @torch.no_grad()
    def normalize_matrices(self):
        """Match nGPT's matrix axes without changing Adam moments or biases."""
        for trunk in (self.actor,):
            for stage in (trunk.first, trunk.second):
                branch = stage[0]
                for weight, dim in ((branch.gate.weight, 1), (branch.up.weight, 1), (branch.down.weight, 0)):
                    weight.div_(torch.linalg.vector_norm(weight, dim=dim, keepdim=True))
            weight = trunk.head[0].weight
            weight.div_(torch.linalg.vector_norm(weight, dim=1, keepdim=True))

    def concentrations(self, observations):
        return (F.softplus(self.actor(observations)) + 1.0).chunk(2, dim=-1)


def policy_pair(agent, observations):
    alpha, beta = agent.concentrations(observations)
    dist = Beta(alpha, beta, validate_args=False)
    pair = dist.sample((2,)).clamp(SAMPLE_EPS, 1 - SAMPLE_EPS)
    return pair, (dist.log_prob(pair[0]) - agent.log_action_scale).sum(-1)


@torch.no_grad()
def preferences(q, obs, pair, z, average):
    # The second proposal is independent conditional on s,z. The estimate
    # is unbiased for the sampled critic's advantage at the first proposal.
    x = state_action(obs.repeat(2, 1), pair.flatten(0, 1))
    sampled = q(x, z.repeat(2, 1), paired=True).view(2, -1)
    other = q(x, -z.repeat(2, 1), paired=True).view(2, -1)
    diff = sampled[0] - sampled[1]
    opposite = other[0] - other[1]
    if average:
        bank = torch.randn(10, 2, device=obs.device)
        indices = torch.cat((bank, -bank))
        values = torch.cat([q(part, indices).mean(0) for part in x.split(2048)]).view(2, -1)
        advantage = values[0] - values[1]
    else:
        advantage = diff
    return advantage, {
        "epinet/q_mean": sampled.mean(),
        "epinet/preference_rms": diff.square().mean().sqrt(),
        "epinet/sign_disagreement": ((opposite * diff) < 0).float().mean(),
    }


def ppo_loss(agent, observations, native_actions, old_logprobs, advantages, args):
    alpha, beta = agent.concentrations(observations)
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
    entropy_loss = entropy.mean()
    loss = pg_loss - args.ent_coef * entropy_loss
    metrics = torch.stack((pg_loss.detach(), entropy_loss.detach(), old_approx_kl, approx_kl, clipfrac))
    return loss, metrics


def validate_args(args):
    if min(args.num_envs, args.num_steps, args.num_minibatches, args.update_epochs) <= 0:
        raise ValueError("environment, rollout, minibatch and epoch counts must be positive")
    if args.env_backend not in {"auto", "native", "threaded", "sync"} or args.env_threads <= 0:
        raise ValueError("invalid environment backend or thread count")
    args.batch_size = args.num_envs * args.num_steps
    if args.q_updates <= 0 or args.batch_size < 128 or args.prior_scale < 0:
        raise ValueError("invalid Epinet settings")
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
    # Match the fast v2 and control Beta reduction kernels.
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
        actor_parameters = tuple(agent.actor.parameters())
        obs_shape = envs.single_observation_space.shape
        learner = Learner(
            obs_shape[0], agent.action_dim, policy=agent.actor, gamma=args.gamma,
            capacity=2 * args.batch_size, prior_scale=args.prior_scale, bootstrap=args.bootstrap,
        )

        def loss_model(**fields):
            return ppo_loss(agent, args=args, **fields)

        captured = None
        if args.compile:
            if not args.capture_update:
                loss_model = graph_compile(loss_model)
        # The rollout never touches the GPU: act from an FP32 host mirror of the
        # actor, stage everything in pinned memory, upload once per rollout.
        host_actor = ResidualHostMirror(agent.actor, args.num_envs)

        # An altered actor must have a matching rollout implementation.
        # Probe it before collecting a single transition without consuming RNG.
        @torch.no_grad()
        def check_mirror(probe):
            alpha, beta = agent.concentrations(torch.as_tensor(probe, device=device))
            host_params = F.softplus(torch.as_tensor(host_actor(probe), device=device)) + 1
            torch.testing.assert_close(host_params, torch.cat((alpha, beta), dim=1), rtol=2e-5, atol=2e-6)

        check_mirror(np.random.default_rng(args.seed).normal(size=(args.num_envs, obs_shape[0] + 2)).astype(np.float32))
        rollout_step = make_rollout_step(envs)
        action_low, action_high = (buffer.cpu().numpy() for buffer in (agent.action_low, agent.action_high))
        sampler = np.random.default_rng(args.seed)
        sample_actions = make_beta_sampler(args.num_envs, agent.action_dim, action_low, action_high)

        index_rng = np.random.default_rng(args.seed + 17)
        inputs = np.empty((args.num_envs, obs_shape[0] + 2), np.float32)
        inputs[:, -2:] = index_rng.standard_normal((args.num_envs, 2), dtype=np.float32)

        def act(observations):
            inputs[:, :-2] = observations
            native, action = sample_actions(host_actor(inputs), sampler)
            if not np.isfinite(action).all():
                raise FloatingPointError("policy produced nonfinite actions")
            return native, action.reshape((args.num_envs,) + agent.action_shape)

        transfer = RolloutTransfer(
            args.num_steps,
            args.num_envs,
            obs_shape,
            device,
            non_blocking=args.non_blocking_transfers,
            store_transition_observations=True,
            fields={"observations": (obs_shape[0] + 2,), "native_actions": (agent.action_dim,)},
        )
        resources.callback(transfer.close)
        obs_norm = VectorObsNorm(args.num_envs, obs_shape)
        rew_norm = VectorRewardNorm(args.num_envs, args.gamma)
        # Shuffling must not consume the policy sampler's CUDA random stream.
        shuffle_generator = torch.Generator(device=device).manual_seed(args.seed)
        max_updates = args.update_epochs * ((args.batch_size + args.minibatch_size - 1) // args.minibatch_size)
        update_metrics = torch.empty((max_updates, 5), device=device)
        grad_norms = torch.empty((max_updates, 1), device=device)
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
            host_actor.refresh()
            if iteration == 2:
                check_mirror(inputs)
            for step in range(args.num_steps):
                with timer.span("rollout", use_cuda=False):
                    obs_step = next_obs_np
                    native, host_action = act(obs_step)
                with timer.span("env", use_cuda=False):
                    raw_obs, raw_reward, terms, truncs, infos = rollout_step(host_action)
                with timer.span("normalize_transfer", use_cuda=False):
                    reward = rew_norm.normalize(raw_reward, terms)
                    next_obs_np, transition_obs = obs_norm.normalize_step(raw_obs, terms, truncs, infos)
                    transfer.push(step, reward, terms, truncs, transition_obs, observations=inputs, native_actions=native)
                    if np.count_nonzero(terms) or np.count_nonzero(truncs):
                        done = np.flatnonzero(terms | truncs)
                        inputs[done, -2:] = index_rng.standard_normal((len(done), 2), dtype=np.float32)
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

            with timer.span("critic"):
                batch = transfer.upload()
                policy_input = batch.fields["observations"].flatten(0, 1)
                obs, z = policy_input[:, :-2], policy_input[:, -2:]
                learner.add(
                    obs, batch.fields["native_actions"].flatten(0, 1), batch.rewards.flatten(),
                    batch.transition_observations.flatten(0, 1), batch.terminations.flatten(),
                )
                td_loss = learner.train_steps(args.q_updates)
            with timer.span("preferences"), torch.no_grad():
                pair, logprobs = policy_pair(agent, policy_input)
                advantages, q_metrics = preferences(learner.online, obs, pair, z, args.posterior_mean)
            updates = 0
            with timer.span("update"):
                fields = {
                    "observations": policy_input,
                    "native_actions": pair[0],
                    "old_logprobs": logprobs,
                    "advantages": advantages,
                }
                if args.capture_update:
                    if captured is None:
                        captured = RolloutUpdate(
                            loss_model,
                            optimizer,
                            fields,
                            args.minibatch_size,
                            modules=(agent,),
                            clip_groups=(actor_parameters,),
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
                        optimizer.step()
                        normalize_matrices()
                        update_metrics[updates].copy_(metrics)
                        updates += 1
                    # Preserve last-minibatch KL, checked after a complete epoch.
                    # This optional control-flow synchronization is intentional.
                    if args.target_kl is not None and update_metrics[updates - 1, 3] > args.target_kl:
                        break

            last = update_metrics[updates - 1]
            logged = gather_metrics(
                {
                    **q_metrics,
                    "losses/td": td_loss,
                    "losses/policy_loss": last[0],
                    "losses/entropy": last[1],
                    "losses/old_approx_kl": last[2],
                    "losses/approx_kl": last[3],
                    "losses/clipfrac": update_metrics[:updates, 4].mean(),
                    "grad/actor_preclip_norm": grad_norms[:updates, 0].mean(),
                }
            )
            if not all(np.isfinite(value) for value in logged.values()):
                raise FloatingPointError("nonfinite learner metrics")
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
                    "epinet": learner.online.state_dict(),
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

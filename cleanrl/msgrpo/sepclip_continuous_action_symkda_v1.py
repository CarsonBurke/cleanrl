# SepClip PPO + Batch-Symmetric KDA Memory (Stage 2 SOTA Cross-Check, see cleanrl/msgrpo/FAMILY.md).
#
# Identical Batch-Symmetric KDA inter-batch memory, epistemic uncertainty u_b(s),
# multi-span BPTT (M=4), and MemoryResidualHostMirror as msgrpo_continuous_action_symkda_v1.py,
# plugged onto the SepClip PPO+GAE control (cleanrl/awr/ppo_continuous_action_ppo_sepclip_control_v1.py)
# so we can cleanly distinguish "inter-batch memory beats SOTA PPO" from "inter-batch memory
# compensates for critic-free MC variance".
import math
import os
import random
import time
from collections import deque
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

from cleanrl.msgrpo.grpo_continuous_action_control_v1 import (
    BatchSnapshotObsNorm,
    NATIVE_TASKS,
    ResidualMLP,
    make_training_env,
)
from cleanrl.msgrpo.msgrpo_continuous_action_symkda_v1 import (
    BatchSymKDAMemory,
    MemoryResidualActor,
    MemoryResidualHostMirror,
    beta_kl_mean,
    beta_mean_and_log_std,
    compute_episode_ids,
    pearson_corr,
    unroll_memory_span,
)
from cleanrl.shared.ppo_loop import (
    TruncationBootstrapCache,
    device_minibatches,
    explained_variance,
    gather_metrics,
    get_gae_fn,
)
from cleanrl.shared.rollout_transfer import RolloutTransfer
from cleanrl.shared.runtime import configure_runtime
from cleanrl.shared.sampling import make_beta_sampler
from cleanrl.shared.staggered_envs import (
    compute_phase_offsets,
    episode_horizon,
    run_phase_warmup,
)
from cleanrl.shared.timing import PhaseTimer
from cleanrl.shared.vector_norm import PooledRewardNorm


@dataclass
class Args:
    exp_name: str = os.path.basename(__file__)[: -len(".py")]
    seed: int = 1
    torch_deterministic: bool = True
    cuda: bool = True
    track: bool = False
    wandb_project_name: str = "cleanRL"
    wandb_entity: str | None = None
    capture_video: bool = False
    save_model: bool = False

    # PPO SepClip control arguments (matching 8M reference: --no-norm-adv --no-clip-vloss)
    env_id: str = "HalfCheetah-v4"
    total_timesteps: int = 8000000
    learning_rate: float = 0.0024
    memory_lr: float = 0.0012
    num_envs: int = 16
    num_steps: int = 1024
    anneal_lr: bool = True
    gamma: float = 0.99
    gae_lambda: float = 0.95
    num_minibatches: int = 1
    update_epochs: int = 10
    writer_epochs: int = 2
    norm_adv: bool = False
    clip_coef: float = 0.2
    clip_coef_upper: float = 0.28
    clip_vloss: bool = False
    ent_coef: float = 0.0
    vf_coef: float = 0.5
    max_grad_norm: float = 0.5
    target_kl: float | None = None
    staggered_starts: bool = True

    # Inter-batch SymKDA memory arguments
    span_len: int = 4
    mem_heads: int = 4
    mem_dk: int = 32
    mem_dv: int = 32
    mem_encoder_dim: int = 128
    use_uncertainty: bool = True
    anchor_values: bool = False
    aux_coef: float = 0.0
    forget_bias_init: float = 1.5
    lambda_floor: float = 1e-2
    salience_tau: float = 1e-2
    mem_gate_init: float = 0.02

    # Execution controls
    env_backend: str = "auto"
    env_threads: int = 2
    compile: bool = True
    compile_mode: str = "reduce-overhead"
    non_blocking_transfers: bool = False

    batch_size: int = 0
    minibatch_size: int = 0
    num_iterations: int = 0


class SymKDAPPOAgent(nn.Module):
    def __init__(self, envs, args: Args):
        super().__init__()
        space = envs.single_action_space
        if not isinstance(space, gym.spaces.Box):
            raise TypeError("Beta PPO requires a Box action space")
        low, high = np.asarray(space.low), np.asarray(space.high)
        self.action_shape = tuple(space.shape)
        self.action_dim = int(np.prod(space.shape))
        self.obs_dim = int(np.prod(envs.single_observation_space.shape))
        self.register_buffer("action_low", torch.as_tensor(low.reshape(-1).copy(), dtype=torch.float32))
        self.register_buffer("action_high", torch.as_tensor(high.reshape(-1).copy(), dtype=torch.float32))
        self.register_buffer("action_scale", self.action_high - self.action_low)
        self.register_buffer("log_action_scale", self.action_scale.log())

        self.memory = BatchSymKDAMemory(
            obs_dim=self.obs_dim,
            act_dim=self.action_dim,
            num_heads=args.mem_heads,
            head_dim_k=args.mem_dk,
            head_dim_v=args.mem_dv,
            encoder_dim=args.mem_encoder_dim,
            use_uncertainty=args.use_uncertainty,
            anchor_values=args.anchor_values,
            forget_bias_init=args.forget_bias_init,
            lambda_floor=args.lambda_floor,
            salience_tau=args.salience_tau,
        )
        self.critic = ResidualMLP(self.obs_dim, 1, output_std=1.0)
        self.actor = MemoryResidualActor(
            observation_dim=self.obs_dim,
            output_dim=2 * self.action_dim,
            read_dim=self.memory.read_dim,
            output_std=0.01,
            mem_gate_init=args.mem_gate_init,
        )

    def actor_trunk_parameters(self):
        return (
            list(self.actor.first.parameters())
            + list(self.actor.second.parameters())
            + list(self.actor.head.parameters())
            + [self.actor.readout_gain]
        )

    def memory_system_parameters(self):
        return (
            list(self.memory.parameters())
            + list(self.actor.mem_proj.parameters())
            + [self.actor.mem_gate]
        )

    @torch.no_grad()
    def normalize_matrices(self):
        for trunk in (self.actor, self.critic):
            for stage in (trunk.first, trunk.second):
                branch = stage[0]
                for weight, dim in ((branch.gate.weight, 1),
                                    (branch.up.weight, 1),
                                    (branch.down.weight, 0)):
                    weight.div_(torch.linalg.vector_norm(weight, dim=dim, keepdim=True))
            weight = trunk.head[0].weight
            weight.div_(torch.linalg.vector_norm(weight, dim=1, keepdim=True))

    def get_value(self, x):
        return self.critic(x)

    def get_policy_and_value(self, x, S, P, has_memory: float = 1.0):
        if has_memory == 0.0:
            logits, m_val, u = self.actor(x, None, 0.0), None, None
        else:
            mem_feat, m_val, u = self.memory.read(x, S, P)
            logits = self.actor(x, mem_feat, has_memory)
        alpha, beta = (F.softplus(logits) + 1.0).chunk(2, dim=-1)
        return alpha, beta, self.critic(x), m_val, u

    def action_logprob(self, alpha, beta, native_action):
        distribution = Beta(alpha, beta, validate_args=False)
        return (distribution.log_prob(native_action) - self.log_action_scale).sum(-1)


def symkda_ppo_loss(
    agent: SymKDAPPOAgent,
    observations,
    native_actions,
    old_logprobs,
    advantages,
    returns,
    old_values,
    aux_target,
    S,
    P,
    has_memory: float,
    args: Args,
):
    alpha, beta, newvalue, m_val, _u = agent.get_policy_and_value(observations, S, P, has_memory)
    distribution = Beta(alpha, beta, validate_args=False)
    newlogprob = (distribution.log_prob(native_actions) - agent.log_action_scale).sum(-1)
    entropy = (distribution.entropy() + agent.log_action_scale).sum(-1)
    logratio = newlogprob - old_logprobs
    ratio = logratio.exp()
    with torch.no_grad():
        old_approx_kl = (-logratio).mean()
        approx_kl = ((ratio - 1.0) - logratio).mean()
        clipfrac = ((ratio < 1.0 - args.clip_coef) | (ratio > 1.0 + args.clip_coef_upper)).float().mean()
    if args.norm_adv:
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
    pg_loss1 = -advantages * ratio
    pg_loss2 = -advantages * torch.clamp(ratio, 1.0 - args.clip_coef, 1.0 + args.clip_coef_upper)
    pg_loss = torch.max(pg_loss1, pg_loss2).mean()
    newvalue = newvalue.view(-1)
    if args.clip_vloss:
        v_loss_unclipped = (newvalue - returns) ** 2
        v_clipped = old_values + torch.clamp(newvalue - old_values, -args.clip_coef, args.clip_coef)
        v_loss = 0.5 * torch.max(v_loss_unclipped, (v_clipped - returns) ** 2).mean()
    else:
        v_loss = 0.5 * ((newvalue - returns) ** 2).mean()
    entropy_loss = entropy.mean()
    if args.aux_coef > 0.0 and m_val is not None:
        pred = agent.memory.aux_head(m_val)
        aux_mse = ((pred - aux_target) ** 2).mean()
    else:
        aux_mse = torch.zeros((), dtype=torch.float32, device=observations.device)
    loss = pg_loss - args.ent_coef * entropy_loss + v_loss * args.vf_coef + args.aux_coef * aux_mse
    metrics = torch.stack((pg_loss.detach(), v_loss.detach(), entropy_loss.detach(),
                           old_approx_kl, approx_kl, clipfrac, aux_mse.detach()))
    return loss, metrics


class _WarmupObsAdapter:
    """Delegate warmup normalization to PooledObsNorm while capturing exact raw obs and episode ages."""

    def __init__(self, pooled, num_envs, obs_shape):
        self.pooled = pooled
        self.last_raw = np.empty((num_envs,) + tuple(obs_shape), dtype=np.float32)
        self.ep_age = np.zeros(num_envs, dtype=np.int64)

    def normalize(self, obs, rows=None, out_dtype=np.float32):
        arr = np.asarray(obs, dtype=np.float32)
        if rows is None:
            self.last_raw[...] = arr
            self.ep_age[...] = 0
        else:
            self.last_raw[rows] = arr
            self.ep_age[rows] = 0
        return self.pooled.normalize(obs, rows=rows, out_dtype=out_dtype)

    def normalize_step(self, raw_next_obs, terminations, truncations, infos):
        self.last_raw[...] = np.asarray(raw_next_obs, dtype=np.float32)
        done = np.logical_or(np.asarray(terminations, dtype=bool), np.asarray(truncations, dtype=bool))
        self.ep_age = np.where(done, 0, self.ep_age + 1)
        return self.pooled.normalize_step(raw_next_obs, terminations, truncations, infos)


def validate_args(args: Args) -> Args:
    if min(args.num_envs, args.num_steps, args.num_minibatches, args.update_epochs) <= 0:
        raise ValueError("environment, rollout, minibatch and epoch counts must be positive")
    if args.span_len <= 0 or args.writer_epochs < 0:
        raise ValueError("span_len must be > 0 and writer_epochs >= 0")
    if args.env_backend not in {"auto", "native", "threaded", "sync"} or args.env_threads <= 0:
        raise ValueError("invalid environment backend or thread count")
    args.batch_size = args.num_envs * args.num_steps
    args.minibatch_size = args.batch_size // args.num_minibatches
    if args.minibatch_size == 0:
        raise ValueError("num_minibatches cannot exceed batch_size")
    if args.norm_adv and (args.minibatch_size < 2 or args.batch_size % args.minibatch_size == 1):
        raise ValueError("advantage normalization requires at least two samples per minibatch")
    if not args.cuda:
        raise ValueError("CUDA is required")
    return args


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
    writer = SummaryWriter(f"runs/{run_name}")
    resources = ExitStack()
    resources.callback(writer.close)
    try:
        writer.add_text("hyperparameters", "|param|value|\n|-|-|\n" +
                        "\n".join(f"|{key}|{value}|" for key, value in vars(args).items()))
        envs = make_training_env(args, run_name)
        resources.callback(envs.close)
        agent = SymKDAPPOAgent(envs, args).to(device)
        normalize_matrices = agent.normalize_matrices
        if args.compile:
            normalize_matrices = torch.compile(normalize_matrices, fullgraph=True,
                                               options={"triton.cudagraphs": False})
        normalize_matrices()

        actor_parameters = tuple(agent.actor_trunk_parameters())
        critic_parameters = tuple(agent.critic.parameters())
        memory_parameters = tuple(agent.memory_system_parameters())
        optimizer = optim.Adam(
            [
                {"params": actor_parameters + critic_parameters, "lr": args.learning_rate},
                {"params": memory_parameters, "lr": args.memory_lr},
            ],
            eps=1e-5,
            fused=True,
        )
        value_model = agent.get_value
        step_memory_fn = agent.memory.step_batch
        if args.compile:
            value_model = torch.compile(value_model, fullgraph=True, dynamic=True,
                                        options={"triton.cudagraphs": False})
            step_memory_fn = torch.compile(step_memory_fn, fullgraph=False, dynamic=False,
                                           options={"triton.cudagraphs": False})

        def loss_fn_mem(obs, nat, old_lp, adv, ret, old_v, aux_tgt, S, P):
            return symkda_ppo_loss(agent, obs, nat, old_lp, adv, ret, old_v, aux_tgt, S, P, 1.0, args)

        def loss_fn_nomem(obs, nat, old_lp, adv, ret, old_v, aux_tgt, S, P):
            return symkda_ppo_loss(agent, obs, nat, old_lp, adv, ret, old_v, aux_tgt, S, P, 0.0, args)

        if args.compile:
            loss_fn_mem_frozen = torch.compile(loss_fn_mem, mode=args.compile_mode, fullgraph=True, dynamic=False)
            loss_fn_nomem_compiled = torch.compile(loss_fn_nomem, mode=args.compile_mode, fullgraph=True, dynamic=False)
        else:
            loss_fn_mem_frozen = loss_fn_mem
            loss_fn_nomem_compiled = loss_fn_nomem
        gae_fn = get_gae_fn(compiled=args.compile, mode=args.compile_mode)

        obs_shape = envs.single_observation_space.shape
        host_actor = MemoryResidualHostMirror(agent, args.num_envs)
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
        bootstraps = TruncationBootstrapCache(args.num_steps, args.num_envs, obs_shape)
        obs_norm = BatchSnapshotObsNorm(args.num_envs, obs_shape, device)
        rew_norm = PooledRewardNorm(args.num_envs, args.gamma)
        shuffle_generator = torch.Generator(device=device).manual_seed(args.seed)
        max_updates = args.update_epochs * ((args.batch_size + args.minibatch_size - 1) // args.minibatch_size)
        update_metrics = torch.empty((max_updates, 7), device=device)
        grad_norms = torch.empty((max_updates, 3), device=device)
        timer = PhaseTimer()
        start_time = time.perf_counter()
        suppress = np.zeros(args.num_envs, dtype=bool)
        ep_age_np = np.zeros(args.num_envs, dtype=np.int64)
        ep_horizon_val = float(episode_horizon(args.env_id))

        def warmup_action(observations):
            return act(observations)[1]

        if horizon:
            phases = compute_phase_offsets(args.num_envs, horizon, args.seed)
            writer.add_text("initial_phase_offsets", ",".join(map(str, phases)))
            warmup_adapter = _WarmupObsAdapter(obs_norm.pooled, args.num_envs, obs_shape)
            warm = run_phase_warmup(envs, obs_norm=warmup_adapter, rew_norm=rew_norm,
                                    act_fn=warmup_action, horizon=horizon,
                                    phase_offsets=phases, seed=args.seed)
            obs_norm.snapshot()
            raw_next_obs = warmup_adapter.last_raw.copy()
            global_step, suppress = warm.transitions, warm.suppress_mask
            ep_age_np = warmup_adapter.ep_age.copy()
        else:
            raw_next_obs, _ = envs.reset(seed=args.seed)
            obs_norm.warmup_step(raw_next_obs)
            obs_norm.snapshot()
            global_step = 0
        writer.add_scalar("timing/warmup_s", time.perf_counter() - start_time, global_step)
        interval_start, interval_step = time.perf_counter(), global_step

        S_anchor, C_anchor, P_anchor = agent.memory.initial_state(device)
        ring_buf = deque()
        zero_scalar = torch.zeros((), dtype=torch.float32, device=device)
        ones_valid = torch.ones((args.num_steps, args.num_envs), dtype=torch.float32, device=device)
        age_norm_host = np.empty((args.num_steps, args.num_envs), dtype=np.float32)

        for iteration in range(1, args.num_iterations + 1):
            if args.anneal_lr:
                frac = 1.0 - (iteration - 1.0) / args.num_iterations
                optimizer.param_groups[0]["lr"] = frac * args.learning_rate
                optimizer.param_groups[1]["lr"] = frac * args.memory_lr
            bootstraps.reset()

            has_mem = len(ring_buf) > 0
            with timer.span("mem_unroll"), torch.no_grad():
                if has_mem:
                    S_rollout, C_rollout, P_rollout, _ = unroll_memory_span(
                        agent.memory, S_anchor, C_anchor, P_anchor, ring_buf, obs_norm, step_fn=step_memory_fn
                    )
                else:
                    S_rollout, C_rollout, P_rollout = S_anchor, C_anchor, P_anchor
            host_actor.refresh(S_rollout, P_rollout, has_memory=has_mem)

            for step in range(args.num_steps):
                with timer.span("rollout", use_cuda=False):
                    raw_step = raw_next_obs
                    obs_step = obs_norm.transform_np(raw_step)
                    native, host_action = act(obs_step)
                    age_norm_host[step] = ep_age_np / ep_horizon_val
                with timer.span("env", use_cuda=False):
                    raw_next_obs, raw_reward, terms, truncs, infos = envs.step(host_action)
                with timer.span("normalize_transfer", use_cuda=False):
                    reward = rew_norm.normalize(raw_reward, terms)
                    bootstraps.push(step, truncs, infos)
                    transfer.push(step, reward, terms, truncs, raw_observations=raw_step, native_actions=native)
                    done_step = np.logical_or(terms, truncs)
                    ep_age_np = np.where(done_step, 0, ep_age_np + 1)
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
                raw_obs_tn = batch.fields["raw_observations"].clone()
                native_tn = batch.fields["native_actions"].clone()
                b_obs = obs_norm.transform_torch(raw_obs_tn.flatten(0, 1))
                b_native = native_tn.flatten(0, 1)
                b_alpha, b_beta, b_values_2d, _, b_u = agent.get_policy_and_value(
                    b_obs, S_rollout, P_rollout, 1.0 if has_mem else 0.0
                )
                b_values = b_values_2d.flatten()
                b_logprobs = agent.action_logprob(b_alpha, b_beta, b_native)
                if has_mem:
                    a0, b0, _, _, _ = agent.get_policy_and_value(b_obs, S_anchor, P_anchor, 0.0)
                    ablation_kl = beta_kl_mean(b_alpha, b_beta, a0, b0)
                else:
                    ablation_kl = zero_scalar
                values = b_values.view(args.num_steps, args.num_envs)
                next_obs = transfer.observation(obs_norm.transform_np(raw_next_obs))
                tail_value = value_model(next_obs).flatten()
                truncation_values = bootstraps.resolve(
                    lambda raw_finals: value_model(obs_norm.transform_torch(raw_finals)), device
                )
                if args.compile:
                    torch.compiler.cudagraph_mark_step_begin()
                advantages, returns = gae_fn(
                    batch.rewards, values, batch.terminations, batch.truncations,
                    truncation_values, tail_value, args.gamma, args.gae_lambda,
                )
                b_advantages = advantages.flatten().clone()
                b_returns = returns.flatten().clone()
                adv_norm_tn = ((advantages - advantages.mean()) / (advantages.std(unbiased=False) + 1e-8)).clone()
                del advantages, returns
                mu_tn, log_std_tn = beta_mean_and_log_std(
                    b_alpha.view(args.num_steps, args.num_envs, agent.action_dim),
                    b_beta.view(args.num_steps, args.num_envs, agent.action_dim),
                )
                b_aux_target = torch.tanh((b_native - mu_tn.flatten(0, 1)) * adv_norm_tn.flatten().unsqueeze(-1))
                done_tn = (batch.terminations > 0.5) | (batch.truncations > 0.5)
                ep_ids_tn = compute_episode_ids(done_tn)
                age_norm_tn = torch.from_numpy(age_norm_host).to(device)
                if b_u is not None:
                    u_mean_sample = b_u.mean(dim=-1)
                    b_ent = (Beta(b_alpha, b_beta, validate_args=False).entropy() + agent.log_action_scale).sum(-1)
                    u_mean_val = u_mean_sample.mean()
                    u_ent_corr = pearson_corr(u_mean_sample, b_ent, ones_valid.flatten())
                else:
                    u_mean_val = zero_scalar
                    u_ent_corr = zero_scalar

            updates = 0
            S_frozen, P_frozen = S_rollout, P_rollout
            with timer.span("update"):
                for epoch in range(args.update_epochs):
                    train_writer = has_mem and (epoch < args.writer_epochs)
                    if has_mem and args.writer_epochs > 0 and epoch == args.writer_epochs:
                        with torch.no_grad():
                            S_frozen, _, P_frozen, _ = unroll_memory_span(
                                agent.memory, S_anchor, C_anchor, P_anchor, ring_buf, obs_norm, step_fn=step_memory_fn
                            )
                    for indices in device_minibatches(args.batch_size, args.minibatch_size, device, shuffle_generator):
                        if train_writer:
                            S_cur, _, P_cur, _ = unroll_memory_span(
                                agent.memory, S_anchor, C_anchor, P_anchor, ring_buf, obs_norm, step_fn=step_memory_fn
                            )
                            loss, metrics = loss_fn_mem(
                                b_obs[indices], b_native[indices], b_logprobs[indices],
                                b_advantages[indices], b_returns[indices], b_values[indices],
                                b_aux_target[indices], S_cur, P_cur,
                            )
                        else:
                            if args.compile:
                                torch.compiler.cudagraph_mark_step_begin()
                            fn = loss_fn_mem_frozen if has_mem else loss_fn_nomem_compiled
                            loss, metrics = fn(
                                b_obs[indices], b_native[indices], b_logprobs[indices],
                                b_advantages[indices], b_returns[indices], b_values[indices],
                                b_aux_target[indices], S_frozen, P_frozen,
                            )
                        optimizer.zero_grad(set_to_none=True)
                        loss.backward()
                        grad_norms[updates, 0] = nn.utils.clip_grad_norm_(actor_parameters, args.max_grad_norm, foreach=True)
                        grad_norms[updates, 1] = nn.utils.clip_grad_norm_(critic_parameters, args.max_grad_norm, foreach=True)
                        grad_norms[updates, 2] = nn.utils.clip_grad_norm_(memory_parameters, args.max_grad_norm, foreach=True)
                        optimizer.step()
                        normalize_matrices()
                        update_metrics[updates].copy_(metrics)
                        updates += 1
                    if args.target_kl is not None and update_metrics[updates - 1, 4] > args.target_kl:
                        break

            with timer.span("mem_commit"), torch.no_grad():
                if has_mem:
                    S_before, C_before, P_before, _ = unroll_memory_span(
                        agent.memory, S_anchor, C_anchor, P_anchor, ring_buf, obs_norm, step_fn=step_memory_fn
                    )
                    a_pre, b_pre, _, _, _ = agent.get_policy_and_value(b_obs, S_before, P_before, 1.0)
                else:
                    S_before, C_before, P_before = S_anchor, C_anchor, P_anchor
                    a_pre, b_pre, _, _, _ = agent.get_policy_and_value(b_obs, S_anchor, P_anchor, 0.0)
                cur_rec = {
                    "raw_obs": raw_obs_tn,
                    "a_native": native_tn,
                    "mu": mu_tn,
                    "log_std": log_std_tn,
                    "adv": adv_norm_tn.clone(),
                    "age_norm": age_norm_tn,
                    "valid": ones_valid,
                    "ep_ids": ep_ids_tn,
                }
                S_after, _, P_after, push_stats = step_memory_fn(
                    S_before, C_before,
                    obs_norm.transform_torch(raw_obs_tn),
                    cur_rec["a_native"], cur_rec["mu"], cur_rec["log_std"],
                    cur_rec["adv"], cur_rec["age_norm"], cur_rec["valid"], cur_rec["ep_ids"],
                )
                a_post, b_post, _, _, _ = agent.get_policy_and_value(b_obs, S_after, P_after, 1.0)
                inter_batch_kl = beta_kl_mean(a_pre, b_pre, a_post, b_post)
                a_b_stat, lam_stat, beta_stat = push_stats
                beta_mean_step = beta_stat.mean(dim=-1)
                beta_adv_corr = pearson_corr(beta_mean_step, adv_norm_tn.flatten(), ones_valid.flatten())
                beta_abs_adv_corr = pearson_corr(beta_mean_step, adv_norm_tn.flatten().abs(), ones_valid.flatten())
                state_norm = torch.linalg.vector_norm(S_after)

                ring_buf.append(cur_rec)

            # Commit obs_norm before folding oldest into S_anchor so S_anchor uses obs_norm_{b+1}.
            obs_norm.commit_batch(transfer._host_extra["raw_observations"])
            obs_norm.snapshot()

            if len(ring_buf) > args.span_len:
                with timer.span("mem_commit"), torch.no_grad():
                    oldest = ring_buf.popleft()
                    S_anchor, C_anchor, P_anchor, _ = step_memory_fn(
                        S_anchor, C_anchor,
                        obs_norm.transform_torch(oldest["raw_obs"]),
                        oldest["a_native"], oldest["mu"], oldest["log_std"],
                        oldest["adv"], oldest["age_norm"], oldest["valid"], oldest["ep_ids"],
                    )
                    S_anchor, C_anchor, P_anchor = S_anchor.detach(), C_anchor.detach(), P_anchor.detach()

            last = update_metrics[updates - 1]
            logged = gather_metrics({
                "losses/policy_loss": last[0],
                "losses/value_loss": last[1],
                "losses/entropy": last[2],
                "losses/old_approx_kl": last[3],
                "losses/approx_kl": last[4],
                "losses/clipfrac": update_metrics[:updates, 5].mean(),
                "losses/aux_mse": update_metrics[:updates, 6].mean(),
                "losses/explained_variance": explained_variance(b_values, b_returns),
                "grad/actor_preclip_norm": grad_norms[:updates, 0].mean(),
                "grad/critic_preclip_norm": grad_norms[:updates, 1].mean(),
                "grad/memory_preclip_norm": grad_norms[:updates, 2].mean(),
                "mem/ablation_kl": ablation_kl,
                "mem/inter_batch_kl": inter_batch_kl,
                "mem/state_norm": state_norm,
                "mem/mem_gate": torch.tanh(agent.actor.mem_gate.detach()),
                "mem/forget_gate_mean": a_b_stat.mean(),
                "mem/forget_gate_std": a_b_stat.std(unbiased=False),
                "mem/lambda_mean": lam_stat.mean(),
                "mem/beta_mean": beta_stat.mean(),
                "mem/beta_adv_corr": beta_adv_corr,
                "mem/beta_abs_adv_corr": beta_abs_adv_corr,
                "mem/u_mean": u_mean_val,
                "mem/u_entropy_corr": u_ent_corr,
            })
            if any(not np.isfinite(value) for name, value in logged.items()
                   if name != "losses/explained_variance"):
                raise FloatingPointError("nonfinite PPO+SymKDA learner metrics")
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
    finally:
        resources.close()


if __name__ == "__main__":
    main()

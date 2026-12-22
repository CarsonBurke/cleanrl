# Multi-Span-Batch GRPO v4 Clean — Zero-Confound, Unnormalized-Advantage Cross-Batch KDA.
#
# Resolves EVERY confound identified in v1-v3:
# 1. No 64-wide capacity confound:
#    - Base actor trunk defaults to width=128 (matching grpo_continuous_action_control_v2.py).
#    - ZERO separate 2-layer query_net(obs) MLP! The read query is a single linear projection
#      q = F.normalize(W_q(h_final.detach())) on the actor's OWN trunk representation, and
#      memory injects ONLY directly into the 2*act_dim policy logits (no extra hidden branch!).
# 2. No per-batch advantage normalization (`--no-norm-adv` default):
#    - Uses batch-frozen PooledRewardNorm (BatchSnapshotRewardNorm) so advantages keep natural
#      sepclip scale (~0.3-0.5) and cross-batch contrast without dividing by per-batch adv std.
# 3. Zero static DC shortcut: strictly odd torch.tanh + explicit batch-centering (E[V] == 0).
# 4. True cross-batch recurrence: coupled critic-free KDA (S_R, S_mu) gives S_pi genuine
#    cross-batch progress delta_R = G - R_prev and policy-update delta_mu = mu - mu_prev
#    (plus optional unbiased Leave-One-Episode-Out + prior S_R baseline via --use-sr-baseline).
# 5. Built on cleanrl/msgrpo/fast_ops.py (GEMM MC scan, cuDNN depthwise conv, fused host mirror).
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

from cleanrl.msgrpo.fast_ops import (
    BatchSnapshotRewardNorm,
    FastBatchSnapshotObsNorm,
    FastMCAdvantageEngine,
    FastZeroBiasDepthwiseConv1d,
)
from cleanrl.msgrpo.grpo_continuous_action_control_v1 import (
    compute_clip_bounds,
    layer_init,
    make_training_env,
)
from cleanrl.msgrpo.msgrpo_continuous_action_symkda_v1 import (
    beta_kl_mean,
    beta_mean_and_log_std,
    pearson_corr,
)
from cleanrl.msgrpo.msgrpo_continuous_action_symkda_v2 import soft_rms_squash
from cleanrl.msgrpo.msgrpo_symkda_v3_xbatch import (
    CrossBatchReturnPolicyTracker,
    CrossBatchSymKDAMemory,
    unroll_xbatch_span,
    xbatch_grpo_loss,
)
from cleanrl.shared.host_actor import SiTUGLUBranch, init_situglu_branch
from cleanrl.shared.host_graph import make_host_mirror
from cleanrl.shared.ppo_loop import device_minibatches, explained_variance, gather_metrics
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
    memory_lr: float = 0.0012
    num_envs: int = 16
    num_steps: int = 1000
    anneal_lr: bool = True
    gamma: float = 0.99
    norm_adv: bool = False
    actor_width: int = 128
    trajectory_level_adv: bool = False
    num_minibatches: int = 1
    update_epochs: int = 10
    writer_epochs: int = 2
    clip_mode: str = "ripo_upper"
    isometric_rms: float = 0.3
    ripo_max_ratio: float = 1.6
    clip_coef: float = 0.2
    clip_coef_upper: float = 0.28
    ent_coef: float = 0.0
    max_grad_norm: float = 0.5
    target_kl: float | None = None

    sr_dim: int = 128
    sr_decay: float = 0.65
    sr_lambda: float = 1.0
    use_sr_baseline: bool = True

    span_len: int = 4
    mem_heads: int = 4
    mem_dk: int = 32
    mem_dv: int = 32
    mem_encoder_dim: int = 128
    forget_bias_init: float = 1.5
    lambda_floor: float = 1e-2
    salience_tau: float = 1e-2
    mem_gate_init: float = 0.05

    env_backend: str = "auto"
    env_threads: int = 2
    compile: bool = True
    compile_mode: str = "reduce-overhead"
    non_blocking_transfers: bool = False

    batch_size: int = 0
    minibatch_size: int = 0
    num_iterations: int = 0


class SharedTrunkLogitMemoryActor(nn.Module):
    """Scalable ResidualMLP (width W) whose memory query comes from its OWN trunk h_final.

    ZERO extra obs->hidden MLP! Memory adds only `tanh(mem_gate) * mem_proj(S @ q(h_final.detach()))`
    directly to the 2*act_dim policy logits.
    """

    def __init__(self, observation_dim: int, output_dim: int, width: int, num_heads: int,
                 head_dim_k: int, head_dim_v: int, output_std: float, mem_gate_init: float = 0.05):
        super().__init__()
        self.width = int(width)
        self.scale = math.sqrt(float(width))
        self.num_heads = num_heads
        self.head_dim_k = head_dim_k
        self.head_dim_v = head_dim_v

        def stage(in_dim):
            return nn.Sequential(init_situglu_branch(SiTUGLUBranch(in_dim, self.width)))

        self.first = stage(observation_dim)
        self.second = stage(self.width)
        self.head = nn.Sequential(layer_init(nn.Linear(self.width, output_dim), std=output_std))
        self.readout_gain = nn.Parameter(torch.ones(output_dim))

        # Single linear query from trunk representation (no separate obs MLP!)
        self.q_proj = layer_init(nn.Linear(self.width, num_heads * head_dim_k, bias=False), std=1.0)
        self.mem_proj = layer_init(nn.Linear(num_heads * head_dim_v, output_dim, bias=False), std=0.1)
        self.mem_gate = nn.Parameter(torch.tensor(float(mem_gate_init)))

    def forward_trunk(self, x: torch.Tensor):
        h = F.normalize(self.first(x), p=2, dim=-1)
        branch = F.normalize(self.second(self.scale * h), p=2, dim=-1)
        h_final = F.normalize(h + branch, p=2, dim=-1)
        logits = self.readout_gain * self.head(self.scale * h_final)
        return logits, h_final

    def forward_with_memory(self, x: torch.Tensor, S: torch.Tensor, has_memory: float = 1.0):
        logits, h_final = self.forward_trunk(x)
        if has_memory == 0.0:
            return logits, None
        q = F.normalize(self.q_proj(h_final.detach()).view(-1, self.num_heads, self.head_dim_k), p=2, dim=-1)
        m_val = torch.einsum("hvk,bhk->bhv", S, q).reshape(x.shape[0], self.num_heads * self.head_dim_v)
        logits = logits + (has_memory * torch.tanh(self.mem_gate)) * self.mem_proj(m_val)
        return logits, m_val


class SharedTrunkLogitHostMirror:
    """Zero-allocation FP32 host mirror for SharedTrunkLogitMemoryActor (fuses S @ mem_proj)."""

    def __init__(self, actor: SharedTrunkLogitMemoryActor, num_envs: int):
        self.actor = actor
        self.scale = np.float32(actor.scale)
        self.H = actor.num_heads
        self.dk = actor.head_dim_k
        self.dv = actor.head_dim_v
        self.out_dim = actor.mem_proj.out_features
        self.first = make_host_mirror(actor.first, num_envs)
        self.second = make_host_mirror(actor.second, num_envs)
        self.head = make_host_mirror(actor.head, num_envs)
        self.hidden = np.empty((num_envs, actor.width), dtype=np.float32)
        self.branch = np.empty_like(self.hidden)
        self.scaled = np.empty_like(self.hidden)
        self.squared = np.empty_like(self.hidden)
        self.norm = np.empty((num_envs, 1), dtype=np.float32)
        self.readout_gain = np.empty(actor.readout_gain.numel(), dtype=np.float32)

        self.q_w = np.empty((actor.width, self.H * self.dk), dtype=np.float32)
        self.W_fused = np.zeros((self.H * self.dk, self.out_dim), dtype=np.float32)
        self.mem_gate_val = np.float32(0.0)
        self.has_memory = False
        self._q = np.empty((num_envs, self.H * self.dk), dtype=np.float32)
        self._q3 = self._q.reshape(num_envs, self.H, self.dk)
        self._qsq = np.empty((num_envs, self.H, self.dk), dtype=np.float32)
        self._qn = np.empty((num_envs, self.H, 1), dtype=np.float32)
        self._delta = np.empty((num_envs, self.out_dim), dtype=np.float32)
        self.refresh(None, has_memory=False)

    def refresh(self, S_t, has_memory: bool):
        self.first.refresh()
        self.second.refresh()
        self.head.refresh()
        np.copyto(self.readout_gain, self.actor.readout_gain.detach().cpu().numpy())
        np.copyto(self.q_w, self.actor.q_proj.weight.detach().cpu().numpy().T)
        self.mem_gate_val = np.float32(math.tanh(float(self.actor.mem_gate.detach().item())))
        self.has_memory = bool(has_memory)
        if S_t is not None:
            S_np = S_t.detach().cpu().numpy()
            proj_w = self.actor.mem_proj.weight.detach().cpu().numpy().T.reshape(self.H, self.dv, self.out_dim)
            fused = np.matmul(S_np.transpose(0, 2, 1), proj_w).reshape(self.H * self.dk, self.out_dim)
            np.copyto(self.W_fused, fused)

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
        self._normalize(self.hidden)  # self.hidden is now h_final!
        np.multiply(self.hidden, self.scale, out=self.scaled)
        output = self.head(self.scaled)
        np.multiply(output, self.readout_gain, out=output)
        if self.has_memory:
            np.matmul(self.hidden, self.q_w, out=self._q)
            np.multiply(self._q3, self._q3, out=self._qsq)
            np.sum(self._qsq, axis=2, keepdims=True, out=self._qn)
            np.sqrt(self._qn, out=self._qn)
            np.maximum(self._qn, np.float32(1e-12), out=self._qn)
            np.divide(self._q3, self._qn, out=self._q3)
            np.matmul(self._q, self.W_fused, out=self._delta)
            np.multiply(self._delta, self.mem_gate_val, out=self._delta)
            np.add(output, self._delta, out=output)
        return output


class CleanV4Agent(nn.Module):
    def __init__(self, envs, args: Args):
        super().__init__()
        space = envs.single_action_space
        low, high = np.asarray(space.low), np.asarray(space.high)
        self.action_shape = tuple(space.shape)
        self.action_dim = int(np.prod(space.shape))
        self.obs_dim = int(np.prod(envs.single_observation_space.shape))
        self.register_buffer("action_low", torch.as_tensor(low.reshape(-1).copy(), dtype=torch.float32))
        self.register_buffer("action_high", torch.as_tensor(high.reshape(-1).copy(), dtype=torch.float32))
        self.register_buffer("action_scale", self.action_high - self.action_low)
        self.register_buffer("log_action_scale", self.action_scale.log())

        # Writer uses actor's detached trunk features h_final as key input too (shared key-query space!)
        self.memory = CrossBatchSymKDAMemory(
            obs_dim=args.actor_width, act_dim=self.action_dim,
            num_heads=args.mem_heads, head_dim_k=args.mem_dk, head_dim_v=args.mem_dv,
            encoder_dim=args.mem_encoder_dim, forget_bias_init=args.forget_bias_init,
            lambda_floor=args.lambda_floor, salience_tau=args.salience_tau,
        )
        # Drop unused query_net from memory (actor.q_proj handles queries directly from h_final!)
        self.memory.query_net = nn.Identity()
        self.actor = SharedTrunkLogitMemoryActor(
            observation_dim=self.obs_dim, output_dim=2 * self.action_dim, width=args.actor_width,
            num_heads=args.mem_heads, head_dim_k=args.mem_dk, head_dim_v=args.mem_dv,
            output_std=0.01, mem_gate_init=args.mem_gate_init,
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
            + list(self.actor.q_proj.parameters())
            + list(self.actor.mem_proj.parameters())
            + [self.actor.mem_gate]
        )

    @torch.no_grad()
    def normalize_matrices(self):
        for stage in (self.actor.first, self.actor.second):
            branch = stage[0]
            for weight, dim in ((branch.gate.weight, 1), (branch.up.weight, 1), (branch.down.weight, 0)):
                weight.div_(torch.linalg.vector_norm(weight, dim=dim, keepdim=True))
        weight = self.actor.head[0].weight
        weight.div_(torch.linalg.vector_norm(weight, dim=1, keepdim=True))

    def get_policy_logits(self, x: torch.Tensor, S: torch.Tensor, has_memory: float = 1.0):
        return self.actor.forward_with_memory(x, S, has_memory)

    def get_policy(self, x: torch.Tensor, S: torch.Tensor, has_memory: float = 1.0):
        logits, m_val = self.actor.forward_with_memory(x, S, has_memory)
        alpha, beta = (F.softplus(logits) + 1.0).chunk(2, dim=-1)
        return alpha, beta, m_val

    def action_logprob(self, alpha, beta, native_action):
        distribution = Beta(alpha, beta, validate_args=False)
        return (distribution.log_prob(native_action) - self.log_action_scale).sum(-1)


def unroll_v4_span(agent: CleanV4Agent, S_anchor, ring_buf, obs_norm, *, single_episode: bool = False):
    S = S_anchor
    last_stats = None
    for rec in ring_buf:
        obs_tn = obs_norm.transform_torch(rec["raw_obs"])
        with torch.no_grad():
            _, h_flat = agent.actor.forward_trunk(obs_tn.flatten(0, 1))
            h_tn = h_flat.view(obs_tn.shape[0], obs_tn.shape[1], -1)
        S, last_stats = agent.memory.step_batch(
            S, h_tn, rec["a_native"], rec["mu"], rec["log_std"],
            rec["delta_mu"], rec["delta_r"], rec["valid"], rec["ep_ids"], single_episode=single_episode,
        )
    return S, last_stats


def validate_args(args: Args) -> Args:
    args.batch_size = args.num_envs * args.num_steps
    args.minibatch_size = args.batch_size // args.num_minibatches
    if args.minibatch_size == 0 or args.span_len <= 0 or args.actor_width <= 0 or not args.cuda:
        raise ValueError("invalid arguments")
    if args.env_id == "HalfCheetah-v4" and args.num_steps < episode_horizon(args.env_id):
        raise ValueError("HalfCheetah-v4 full-MC MS-GRPO requires num_steps >= 1000")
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
        agent = CleanV4Agent(envs, args).to(device)
        sr_tracker = CrossBatchReturnPolicyTracker(
            obs_dim=agent.obs_dim, act_dim=agent.action_dim,
            basis_dim=args.sr_dim, decay=args.sr_decay, ridge_lam=args.sr_lambda,
        ).to(device)
        normalize_matrices = agent.normalize_matrices
        if args.compile:
            normalize_matrices = torch.compile(normalize_matrices, fullgraph=True,
                                               options={"triton.cudagraphs": False})
        normalize_matrices()

        actor_params = tuple(agent.actor_trunk_parameters())
        mem_params = tuple(agent.memory_system_parameters())
        optimizer = optim.Adam(
            [{"params": actor_params, "lr": args.learning_rate}, {"params": mem_params, "lr": args.memory_lr}],
            eps=1e-5, fused=True,
        )

        def loss_fn_mem(obs, nat, old_lp, lo, hi, adv, valid, S):
            return xbatch_grpo_loss(agent, obs, nat, old_lp, lo, hi, adv, valid, S, 1.0, args)

        def loss_fn_nomem(obs, nat, old_lp, lo, hi, adv, valid, S):
            return xbatch_grpo_loss(agent, obs, nat, old_lp, lo, hi, adv, valid, S, 0.0, args)

        if args.compile:
            loss_fn_mem_frozen = torch.compile(loss_fn_mem, mode=args.compile_mode, fullgraph=True, dynamic=False)
            loss_fn_nomem_compiled = torch.compile(loss_fn_nomem, mode=args.compile_mode, fullgraph=True, dynamic=False)
        else:
            loss_fn_mem_frozen = loss_fn_mem
            loss_fn_nomem_compiled = loss_fn_nomem

        obs_shape = envs.single_observation_space.shape
        host_actor = SharedTrunkLogitHostMirror(agent.actor, args.num_envs)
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
        update_metrics = torch.empty((max_updates, 5), device=device)
        grad_norms = torch.empty((max_updates, 2), device=device)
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
        S_anchor = agent.memory.initial_state(device)
        ring_buf = deque()
        zero_scalar = torch.zeros((), dtype=torch.float32, device=device)

        for iteration in range(1, args.num_iterations + 1):
            if args.anneal_lr:
                frac = 1.0 - (iteration - 1.0) / args.num_iterations
                optimizer.param_groups[0]["lr"] = frac * args.learning_rate
                optimizer.param_groups[1]["lr"] = frac * args.memory_lr

            has_mem = len(ring_buf) > 0
            with timer.span("mem_unroll"), torch.no_grad():
                S_rollout = unroll_v4_span(agent, S_anchor, ring_buf, obs_norm, single_episode=fixed_horizon_sync)[0] if has_mem else S_anchor
            host_actor.refresh(S_rollout, has_memory=has_mem)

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
                raw_obs_tn = batch.fields["raw_observations"].clone()
                native_tn = batch.fields["native_actions"].clone()
                obs_tn = obs_norm.transform_torch(raw_obs_tn)
                b_obs = obs_tn.flatten(0, 1)
                b_native = native_tn.flatten(0, 1)
                if has_mem:
                    b_alpha, b_beta, b_mval = agent.get_policy(b_obs, S_rollout, 1.0)
                    b_logprobs = agent.action_logprob(b_alpha, b_beta, b_native)
                    a0, b0, _ = agent.get_policy(b_obs, S_anchor, 0.0)
                    ablation_kl = beta_kl_mean(b_alpha, b_beta, a0, b0)
                    read_norm = torch.linalg.vector_norm(b_mval, dim=-1).mean()
                else:
                    b_alpha, b_beta, _ = agent.get_policy(b_obs, S_anchor, 0.0)
                    b_logprobs = agent.action_logprob(b_alpha, b_beta, b_native)
                    ablation_kl = zero_scalar
                    read_norm = zero_scalar
                b_lo, b_hi = compute_clip_bounds(b_alpha, b_beta, b_native, args)
                scaled_rew = rew_norm.scale_rewards_torch(batch.rewards) if rew_norm is not None else batch.rewards
                rloo_adv, returns, valid_mask, ep_ages, ep_ids_tn = mc_engine.compute(
                    scaled_rew, batch.terminations, batch.truncations,
                    trajectory_level_adv=args.trajectory_level_adv,
                    is_fixed_sync=fixed_horizon_sync,
                    norm_adv=args.norm_adv,
                )
                age_norm_tn = ep_ages.float() / float(horizon)
                mu_tn, log_std_tn = beta_mean_and_log_std(
                    b_alpha.view(args.num_steps, args.num_envs, agent.action_dim),
                    b_beta.view(args.num_steps, args.num_envs, agent.action_dim),
                )

                phi_r = sr_tracker.features(obs_tn, age_norm_tn)
                if sr_tracker.initialized:
                    r_prev, mu_prev = sr_tracker.predict_prior(phi_r)
                    ev_prev = explained_variance(r_prev.flatten(), returns.flatten())
                    raw_dr = returns - r_prev
                    dr_scale = returns.std(unbiased=False) + 1e-8
                    delta_r_xbatch = (raw_dr / dr_scale) * valid_mask
                    delta_mu_tn = (mu_tn - mu_prev) * valid_mask.unsqueeze(-1)
                    xbatch_progress_mean = (raw_dr * valid_mask).sum() / valid_mask.sum().clamp(min=1.0)
                else:
                    ev_prev = zero_scalar
                    delta_r_xbatch = (rloo_adv / (rloo_adv.std(unbiased=False) + 1e-8)) * valid_mask
                    delta_mu_tn = torch.zeros_like(mu_tn)
                    xbatch_progress_mean = zero_scalar

                r_loo = sr_tracker.compute_loo_return_baseline(phi_r, returns, valid_mask)
                ev_loo = explained_variance(r_loo.flatten(), returns.flatten())
                if args.use_sr_baseline:
                    raw_sr_adv = (returns - r_loo) * valid_mask
                    v_cnt = valid_mask.sum().clamp(min=1.0)
                    sr_mean = raw_sr_adv.sum() / v_cnt
                    sr_centered = (raw_sr_adv - sr_mean) * valid_mask
                    if args.norm_adv:
                        sr_std = torch.sqrt((sr_centered ** 2).sum() / v_cnt) + 1e-8
                        advantages = sr_centered / sr_std
                    else:
                        advantages = sr_centered
                else:
                    advantages = rloo_adv

                b_advantages = advantages.flatten().clone()
                b_valid = valid_mask.flatten().clone()
                b_delta_r = delta_r_xbatch.flatten().clone()
                adv_std_logged = b_advantages.std(unbiased=False)

            updates = 0
            S_frozen = S_rollout
            with timer.span("update"):
                for epoch in range(args.update_epochs):
                    train_writer = has_mem and (epoch < args.writer_epochs)
                    if has_mem and args.writer_epochs > 0 and epoch == args.writer_epochs:
                        with torch.no_grad():
                            S_frozen = unroll_v4_span(agent, S_anchor, ring_buf, obs_norm, single_episode=fixed_horizon_sync)[0]
                    for indices in device_minibatches(args.batch_size, args.minibatch_size, device, shuffle_generator):
                        if train_writer:
                            S_cur, _ = unroll_v4_span(agent, S_anchor, ring_buf, obs_norm, single_episode=fixed_horizon_sync)
                            loss, metrics = loss_fn_mem(
                                b_obs[indices], b_native[indices], b_logprobs[indices],
                                b_lo[indices], b_hi[indices], b_advantages[indices], b_valid[indices], S_cur,
                            )
                        else:
                            if args.compile:
                                torch.compiler.cudagraph_mark_step_begin()
                            fn = loss_fn_mem_frozen if has_mem else loss_fn_nomem_compiled
                            loss, metrics = fn(
                                b_obs[indices], b_native[indices], b_logprobs[indices],
                                b_lo[indices], b_hi[indices], b_advantages[indices], b_valid[indices], S_frozen,
                            )
                        optimizer.zero_grad(set_to_none=True)
                        loss.backward()
                        grad_norms[updates, 0] = nn.utils.clip_grad_norm_(actor_params, args.max_grad_norm, foreach=True)
                        grad_norms[updates, 1] = nn.utils.clip_grad_norm_(mem_params, args.max_grad_norm, foreach=True)
                        optimizer.step()
                        normalize_matrices()
                        update_metrics[updates].copy_(metrics)
                        updates += 1

            with timer.span("mem_commit"), torch.no_grad():
                sr_tracker.update(phi_r, returns, mu_tn, valid_mask)
                if has_mem:
                    S_before, _ = unroll_v4_span(agent, S_anchor, ring_buf, obs_norm, single_episode=fixed_horizon_sync)
                    a_pre, b_pre, _ = agent.get_policy(b_obs, S_before, 1.0)
                else:
                    S_before = S_anchor
                    a_pre, b_pre, _ = agent.get_policy(b_obs, S_anchor, 0.0)
                _, h_cur_flat = agent.actor.forward_trunk(b_obs)
                h_cur_tn = h_cur_flat.view(args.num_steps, args.num_envs, -1)
                cur_rec = {
                    "raw_obs": raw_obs_tn, "a_native": native_tn, "mu": mu_tn, "log_std": log_std_tn,
                    "delta_mu": delta_mu_tn.clone(), "delta_r": delta_r_xbatch.clone(),
                    "valid": valid_mask.clone(), "ep_ids": ep_ids_tn.clone(),
                }
                S_after, push_stats = agent.memory.step_batch(
                    S_before, h_cur_tn,
                    cur_rec["a_native"], cur_rec["mu"], cur_rec["log_std"],
                    cur_rec["delta_mu"], cur_rec["delta_r"], cur_rec["valid"], cur_rec["ep_ids"],
                    single_episode=fixed_horizon_sync,
                )
                a_post, b_post, _ = agent.get_policy(b_obs, S_after, 1.0)
                inter_batch_kl = beta_kl_mean(a_pre, b_pre, a_post, b_post)
                a_b_stat, lam_stat, beta_stat = push_stats
                beta_step = beta_stat.mean(dim=-1)
                beta_dr_corr = pearson_corr(beta_step, b_delta_r, b_valid)
                beta_abs_dr_corr = pearson_corr(beta_step, b_delta_r.abs(), b_valid)
                state_norm = torch.linalg.vector_norm(S_after)
                ring_buf.append(cur_rec)

            obs_norm.commit_batch(transfer._host_extra["raw_observations"])
            obs_norm.snapshot()
            if rew_norm is not None:
                rew_norm.commit_batch(transfer._host_fields[0], transfer._host_fields[1])
                rew_norm.snapshot()

            if len(ring_buf) > args.span_len:
                with timer.span("mem_commit"), torch.no_grad():
                    oldest = ring_buf.popleft()
                    old_obs = obs_norm.transform_torch(oldest["raw_obs"])
                    _, old_h = agent.actor.forward_trunk(old_obs.flatten(0, 1))
                    S_anchor, _ = agent.memory.step_batch(
                        S_anchor, old_h.view(args.num_steps, args.num_envs, -1),
                        oldest["a_native"], oldest["mu"], oldest["log_std"],
                        oldest["delta_mu"], oldest["delta_r"], oldest["valid"], oldest["ep_ids"],
                        single_episode=fixed_horizon_sync,
                    )
                    S_anchor = S_anchor.detach()

            last = update_metrics[updates - 1]
            logged = gather_metrics({
                "losses/policy_loss": last[0],
                "losses/entropy": last[1],
                "losses/old_approx_kl": last[2],
                "losses/approx_kl": last[3],
                "losses/clipfrac": update_metrics[:updates, 4].mean(),
                "grad/actor_preclip_norm": grad_norms[:updates, 0].mean(),
                "grad/memory_preclip_norm": grad_norms[:updates, 1].mean(),
                "mc/adv_std": adv_std_logged,
                "sr/explained_variance_prev": ev_prev,
                "sr/explained_variance_loo": ev_loo,
                "sr/xbatch_progress_mean": xbatch_progress_mean,
                "mem/ablation_kl": ablation_kl,
                "mem/inter_batch_kl": inter_batch_kl,
                "mem/read_norm": read_norm,
                "mem/state_norm": state_norm,
                "mem/mem_gate": torch.tanh(agent.actor.mem_gate.detach()),
                "mem/forget_gate_mean": a_b_stat.mean(),
                "mem/forget_gate_std": a_b_stat.std(unbiased=False),
                "mem/lambda_mean": lam_stat.mean(),
                "mem/beta_dr_corr": beta_dr_corr,
                "mem/beta_abs_dr_corr": beta_abs_dr_corr,
            })
            if any(not np.isfinite(val) for name, val in logged.items() if not name.startswith("sr/explained")):
                raise FloatingPointError("nonfinite v4_clean learner metrics")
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

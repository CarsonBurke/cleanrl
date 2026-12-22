# Matched Static Direct-Logit Control for MS-GRPO v3 Cross-Batch (Epistemic Control — NO S_b Recurrence).
#
# Exact static counterpart to `msgrpo_symkda_v3_xbatch.py` (`LogitMemoryResidualActor`):
#   base_logits = readout_gain * head(8 * norm(h + second(8 * h)))
#   extra_logits = tanh(mem_gate) * mem_proj(static_S @ static_q(obs))   (UNBOUNDED, no soft_l2_squash!)
#   logits = base_logits + extra_logits
#
# Purpose: Disambiguate whether `msgrpo_symkda_v3_xbatch_rloo` (5,532, entropy=-4.91, state_norm=276,
# read_norm=101, forget_gate=0.956) jumped +1,001 over `ctrl_wide_v1` (4,530) because of genuine
# cross-batch (S_R, S_mu, S_pi) recurrence or because an unconstrained direct logit head bypassed
# `normalize_matrices()`'s logit-norm throttle.
import math
import os
import random
import time
from contextlib import ExitStack
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import tyro
from torch.distributions import Beta
from torch.utils.tensorboard import SummaryWriter

from cleanrl.msgrpo.fast_ops import (
    FastBatchSnapshotObsNorm,
    FastMCAdvantageEngine,
    WideStaticHostMirror,
)
from cleanrl.msgrpo.grpo_continuous_action_control_v1 import (
    compute_clip_bounds,
    grpo_loss,
    layer_init,
    make_training_env,
)
from cleanrl.msgrpo.msgrpo_continuous_action_symkda_v1 import beta_kl_mean
from cleanrl.shared.host_actor import SiTUGLUBranch, init_situglu_branch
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
    extra_lr: float = 0.0012
    num_envs: int = 16
    num_steps: int = 1000
    anneal_lr: bool = True
    gamma: float = 0.99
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

    mem_heads: int = 4
    mem_dk: int = 32
    mem_dv: int = 32
    mem_gate_init: float = 0.05

    env_backend: str = "auto"
    env_threads: int = 2
    compile: bool = True
    compile_mode: str = "reduce-overhead"
    non_blocking_transfers: bool = False

    batch_size: int = 0
    minibatch_size: int = 0
    num_iterations: int = 0


class WideStaticLogitResidualMLP(nn.Module):
    """ResidualMLP + matched static direct-logit (static_q -> static_S -> mem_proj) head, no recurrence."""

    def __init__(
        self,
        observation_dim: int,
        output_dim: int,
        output_std: float,
        num_heads: int = 4,
        head_dim_k: int = 32,
        head_dim_v: int = 32,
        mem_gate_init: float = 0.05,
    ):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim_k = head_dim_k
        self.head_dim_v = head_dim_v

        def stage(in_dim):
            return nn.Sequential(init_situglu_branch(SiTUGLUBranch(in_dim, 64)))

        self.first = stage(observation_dim)
        self.second = stage(64)
        self.head = nn.Sequential(layer_init(nn.Linear(64, output_dim), std=output_std))
        self.readout_gain = nn.Parameter(torch.ones(output_dim))

        self.static_q = nn.Sequential(
            layer_init(nn.Linear(observation_dim, 64), std=math.sqrt(2.0)),
            nn.SiLU(),
            layer_init(nn.Linear(64, num_heads * head_dim_k), std=1.0),
        )
        self.static_S = nn.Parameter(torch.randn(num_heads, head_dim_v, head_dim_k) * (1.0 / math.sqrt(head_dim_k)))
        self.mem_proj = layer_init(nn.Linear(num_heads * head_dim_v, output_dim, bias=False), std=0.1)
        self.mem_gate = nn.Parameter(torch.tensor(float(mem_gate_init)))

    def forward_parts(self, x: torch.Tensor):
        h = F.normalize(self.first(x), p=2, dim=-1)
        branch = F.normalize(self.second(8.0 * h), p=2, dim=-1)
        base_logits = self.readout_gain * self.head(8.0 * F.normalize(h + branch, p=2, dim=-1))
        q = F.normalize(self.static_q(x).view(-1, self.num_heads, self.head_dim_k), p=2, dim=-1)
        m_val = torch.einsum("hvk,bhk->bhv", self.static_S, q).reshape(x.shape[0], self.num_heads * self.head_dim_v)
        logits = base_logits + torch.tanh(self.mem_gate) * self.mem_proj(m_val)
        return logits, base_logits, m_val

    def forward(self, x: torch.Tensor):
        logits, _, _ = self.forward_parts(x)
        return logits


class WideStaticLogitGRPOAgent(nn.Module):
    def __init__(self, envs, args: Args):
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
        self.actor = WideStaticLogitResidualMLP(
            obs_dim, 2 * self.action_dim, output_std=0.01,
            num_heads=args.mem_heads, head_dim_k=args.mem_dk, head_dim_v=args.mem_dv,
            mem_gate_init=args.mem_gate_init,
        )

    def trunk_parameters(self):
        return (
            list(self.actor.first.parameters())
            + list(self.actor.second.parameters())
            + list(self.actor.head.parameters())
            + [self.actor.readout_gain]
        )

    def extra_parameters(self):
        return (
            list(self.actor.static_q.parameters())
            + [self.actor.static_S]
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

    def get_policy(self, x):
        alpha, beta = (F.softplus(self.actor(x)) + 1.0).chunk(2, dim=-1)
        return alpha, beta

    def get_policy_with_diagnostics(self, x):
        logits, base_logits, m_val = self.actor.forward_parts(x)
        alpha, beta = (F.softplus(logits) + 1.0).chunk(2, dim=-1)
        a0, b0 = (F.softplus(base_logits) + 1.0).chunk(2, dim=-1)
        ablation_kl = beta_kl_mean(alpha, beta, a0, b0)
        read_norm = torch.linalg.vector_norm(m_val, dim=-1).mean()
        return alpha, beta, ablation_kl, read_norm

    def action_logprob(self, alpha, beta, native_action):
        distribution = Beta(alpha, beta, validate_args=False)
        return (distribution.log_prob(native_action) - self.log_action_scale).sum(-1)


def validate_args(args: Args) -> Args:
    args.batch_size = args.num_envs * args.num_steps
    args.minibatch_size = args.batch_size // args.num_minibatches
    if args.minibatch_size == 0 or not args.cuda:
        raise ValueError("invalid batch/cuda configuration")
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
        agent = WideStaticLogitGRPOAgent(envs, args).to(device)
        normalize_matrices = agent.normalize_matrices
        if args.compile:
            normalize_matrices = torch.compile(normalize_matrices, fullgraph=True,
                                               options={"triton.cudagraphs": False})
        normalize_matrices()

        trunk_params = tuple(agent.trunk_parameters())
        extra_params = tuple(agent.extra_parameters())
        optimizer = optim.Adam(
            [
                {"params": trunk_params, "lr": args.learning_rate},
                {"params": extra_params, "lr": args.extra_lr},
            ],
            eps=1e-5,
            fused=True,
        )

        def rollout_statistics(observations, native):
            alpha, beta, abl_kl, read_n = agent.get_policy_with_diagnostics(observations)
            return alpha, beta, agent.action_logprob(alpha, beta, native), abl_kl, read_n

        def loss_model(observations, native, old_logprobs, lo, hi, adv, valid):
            return grpo_loss(agent, observations, native, old_logprobs, lo, hi, adv, valid, args)

        if args.compile:
            rollout_statistics = graph_compile(rollout_statistics)
            loss_model = torch.compile(loss_model, mode=args.compile_mode, fullgraph=True, dynamic=False)

        obs_shape = envs.single_observation_space.shape
        host_actor = WideStaticHostMirror(agent.actor, args.num_envs, logit_injection=True, apply_soft_l2=False)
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
        mc_engine = FastMCAdvantageEngine(args.num_steps, args.num_envs, args.gamma, device)
        shuffle_generator = torch.Generator(device=device).manual_seed(args.seed)
        max_updates = args.update_epochs * ((args.batch_size + args.minibatch_size - 1) // args.minibatch_size)
        update_metrics = torch.empty((max_updates, 6), device=device)
        grad_norms = torch.empty((max_updates, 2), device=device)
        timer = PhaseTimer()
        start_time = time.perf_counter()

        raw_obs, _ = envs.reset(seed=args.seed)
        warm_obs = obs_norm.warmup_step(raw_obs)
        for _ in range(horizon):
            _, warm_action = act(warm_obs)
            raw_obs, _, terms, truncs, infos = envs.step(warm_action)
            warm_obs = obs_norm.warmup_step(raw_obs, terms, truncs, infos)
        obs_norm.snapshot()
        global_step = warmup_transitions
        raw_next_obs, _ = envs.reset(seed=args.seed + 1)
        writer.add_scalar("timing/warmup_s", time.perf_counter() - start_time, global_step)
        interval_start, interval_step = time.perf_counter(), global_step
        fixed_horizon_sync = args.env_id == "HalfCheetah-v4" and args.num_steps == horizon

        for iteration in range(1, args.num_iterations + 1):
            if args.anneal_lr:
                frac = 1.0 - (iteration - 1.0) / args.num_iterations
                optimizer.param_groups[0]["lr"] = frac * args.learning_rate
                optimizer.param_groups[1]["lr"] = frac * args.extra_lr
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
                b_alpha, b_beta, b_logprobs, ablation_kl, read_norm = rollout_statistics(b_obs, b_native)
                b_lo, b_hi = compute_clip_bounds(b_alpha, b_beta, b_native, args)
                advantages, returns, valid_mask, _, _ = mc_engine.compute(
                    batch.rewards, batch.terminations, batch.truncations,
                    trajectory_level_adv=args.trajectory_level_adv, is_fixed_sync=fixed_horizon_sync,
                )
                b_advantages = advantages.flatten().clone()
                b_valid = valid_mask.flatten().clone()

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
                        grad_norms[updates, 0] = nn.utils.clip_grad_norm_(trunk_params, args.max_grad_norm, foreach=True)
                        grad_norms[updates, 1] = nn.utils.clip_grad_norm_(extra_params, args.max_grad_norm, foreach=True)
                        optimizer.step()
                        normalize_matrices()
                        update_metrics[updates].copy_(metrics)
                        updates += 1

            obs_norm.commit_batch(transfer._host_extra["raw_observations"])
            obs_norm.snapshot()

            last = update_metrics[updates - 1]
            logged = gather_metrics({
                "losses/policy_loss": last[0],
                "losses/entropy": last[1],
                "losses/old_approx_kl": last[2],
                "losses/approx_kl": last[3],
                "losses/clipfrac": update_metrics[:updates, 4].mean(),
                "grad/actor_preclip_norm": grad_norms[:updates, 0].mean(),
                "grad/extra_preclip_norm": grad_norms[:updates, 1].mean(),
                "mem/mem_gate": torch.tanh(agent.actor.mem_gate.detach()),
                "mem/ablation_kl": ablation_kl,
                "mem/read_norm": read_norm,
                "mem/state_norm": torch.linalg.vector_norm(agent.actor.static_S.detach()),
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

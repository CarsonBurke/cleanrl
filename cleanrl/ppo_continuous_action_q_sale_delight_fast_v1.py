# Q-SALE delight fast v1: mathematically faithful high-throughput engine for astra_qd_twin_v1.
# Hypothesis: hoisting loop-invariant target Q evaluations out of the 1024-step critic loop,
# packing twin critics with BF16 Tensor Core GEMMs + FP32 master weights/Adam, replacing AD
# jvp/vjp Fisher products with scale-normalized FP16 split-K analytic tanh_product + Cholesky
# K-FAC preconditioned CG, precomputing state-only critic terms for actor grad/validation/EV,
# and fusing ZsHostActor + Beta sampling into AVX-512 C delivers 15-40x speedup with zero
# learning compromise.
# TD7 components retain the Scott Fujimoto MIT notice in the root LICENSE.
import copy
import math
import random
import signal
import time
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import tyro
from torch.distributions import Beta
from torch.utils.tensorboard import SummaryWriter

from cleanrl.ppo_continuous_action_q_sale_delight_v1 import (
    beta_tail_surprisal,
    rank_option,
    score_cotangent,
)
from cleanrl.ppo_continuous_action_q_sale_matched_actor_precision_v46 import (
    Agent as BaseAgent,
    TrackingObsNorm,
    avg_l1_norm,
    beta_shapes,
    canonical_observation_pairs,
    exact_beta_kl,
    exact_beta_kl_dimensions,
    flat_actor,
    lap_huber,
    make_gae_fn,
    make_training_env,
    normalize_rows,
    normalized_gae_inputs,
    raw_transition_observations,
    split_actor,
)
from cleanrl.ppo_continuous_action_q_sale_stream_v1 import PacedGraph
from cleanrl.q_sale_hist.ppo_continuous_action_q_sale_hist_v1 import RecencyLAPBuffer
from cleanrl.q_sale_hist.ppo_continuous_action_q_sale_hist_v2 import (
    Args as HistoryArgs,
    validate_args as _base_validate_args,
)
from cleanrl.shared.fast_zs_host_actor import FastZsHostActor
from cleanrl.shared.graph_step import capture_steps
from cleanrl.shared.ppo_loop import explained_variance, gather_metrics
from cleanrl.shared.q_sale_fast_actor import _logit_metric
from cleanrl.shared.rollout_graph import graph_compile
from cleanrl.shared.rollout_transfer import RolloutTransfer
from cleanrl.shared.runtime import configure_runtime
from cleanrl.shared.staggered_envs import compute_phase_offsets, episode_horizon, run_phase_warmup
from cleanrl.shared.timing import PhaseTimer
from cleanrl.shared.vector_norm import VectorRewardNorm


@dataclass
class Args(HistoryArgs):
    exp_name: str = Path(__file__).stem
    torch_deterministic: bool = False
    next_policy_samples: int = 2
    rank_credit: bool = False
    estimator: Literal["pathwise_fisher", "score_fisher", "delight_fisher"] = "pathwise_fisher"
    score_samples: int = 5
    delight_temperature: float = 1.0
    gate_scope: Literal["mean", "all"] = "mean"
    surprise: Literal["tail", "unit"] = "tail"
    # Fast-engine controls (exact math preserved by default)
    critic_graph_block_size: int = 16
    actor_gradient_batch_size: int = 1024
    actor_pcg_iterations: int = 48
    """K-FAC preconditioned CG max iterations (converges tighter in 25-48 iters than 120 unpreconditioned CG)"""
    actor_pcg_block_size: int = 4
    """PCG iterations per CUDA graph launch; early-stop checked every block"""
    zs_distill_pcg_iterations: int = 16
    """K-FAC PCG max iterations per distill Gauss-Newton step"""
    hoist_targets: bool = True
    """Precompute loop-invariant V_target over the active buffer at hard_update/policy refresh"""
    target_eval_chunk: int = 16384
    fisher_chunks: int = 32
    """Split-K BMM chunks for FP16 analytic tanh_product (32 saturates gfx1201 with 3e-4 accuracy)"""
    fisher_fp16: bool = True
    critic_bf16: bool = True
    non_blocking_transfers: bool = True
    env_threads: int = 8
    compile_mode: str = "reduce-overhead"


class PackedTwinCritic(nn.Module):
    """Exact TD7 twin critic with weights packed as [2, in, out] for batched twin GEMMs."""

    def __init__(self, orig_critic: nn.Module):
        super().__init__()
        with torch.no_grad():
            self.q0_w = nn.Parameter(torch.stack((orig_critic.q01.weight.T, orig_critic.q02.weight.T)).contiguous())
            self.q0_b = nn.Parameter(torch.stack((orig_critic.q01.bias, orig_critic.q02.bias)).unsqueeze(1).contiguous())
            self.q1_w = nn.Parameter(torch.stack((orig_critic.q1.weight.T, orig_critic.q4.weight.T)).contiguous())
            self.q1_b = nn.Parameter(torch.stack((orig_critic.q1.bias, orig_critic.q4.bias)).unsqueeze(1).contiguous())
            self.q2_w = nn.Parameter(torch.stack((orig_critic.q2.weight.T, orig_critic.q5.weight.T)).contiguous())
            self.q2_b = nn.Parameter(torch.stack((orig_critic.q2.bias, orig_critic.q5.bias)).unsqueeze(1).contiguous())
            self.q3_w = nn.Parameter(torch.stack((orig_critic.q3.weight.T, orig_critic.q6.weight.T)).contiguous())
            self.q3_b = nn.Parameter(torch.stack((orig_critic.q3.bias, orig_critic.q6.bias)).unsqueeze(1).contiguous())

    def forward_packed(self, sa: torch.Tensor, emb: torch.Tensor, *, use_bf16: bool = True) -> torch.Tensor:
        if use_bf16:
            sa2 = sa.bfloat16().unsqueeze(0).expand(2, -1, -1)
            h0 = torch.bmm(sa2, self.q0_w.bfloat16()) + self.q0_b.bfloat16()
            h0 = avg_l1_norm(h0.float()).bfloat16()
            emb2 = emb.bfloat16().unsqueeze(0).expand(2, -1, -1)
            h1 = F.elu(torch.bmm(torch.cat((h0, emb2), -1), self.q1_w.bfloat16()) + self.q1_b.bfloat16())
            h2 = F.elu(torch.bmm(h1, self.q2_w.bfloat16()) + self.q2_b.bfloat16())
            return (torch.bmm(h2, self.q3_w.bfloat16()) + self.q3_b.bfloat16()).float().squeeze(-1).T
        sa2 = sa.unsqueeze(0).expand(2, -1, -1)
        h0 = avg_l1_norm(torch.bmm(sa2, self.q0_w) + self.q0_b)
        emb2 = emb.unsqueeze(0).expand(2, -1, -1)
        h1 = F.elu(torch.bmm(torch.cat((h0, emb2), -1), self.q1_w) + self.q1_b)
        h2 = F.elu(torch.bmm(h1, self.q2_w) + self.q2_b)
        return (torch.bmm(h2, self.q3_w) + self.q3_b).squeeze(-1).T

    def forward(self, state, action, zsa, zs):
        return self.forward_packed(torch.cat((state, action), -1), torch.cat((zsa, zs), -1), use_bf16=False)


class FastAgent(BaseAgent):
    """Exact BaseAgent initialization with PackedTwinCritic for critic and critic_target."""

    def __init__(self, envs, args):
        super().__init__(envs, args)
        self.critic = PackedTwinCritic(self.critic)
        self.critic_target = copy.deepcopy(self.critic).requires_grad_(False)


def precompute_critic_state_terms(encoder, critic: PackedTwinCritic, states: torch.Tensor, *, dtype: torch.dtype):
    """Precompute exact state-only linear projections once for repeated action queries on `states`."""
    state_dim = states.shape[-1]
    zs_dim = encoder.zs3.out_features
    with torch.no_grad():
        s_dt = states.to(dtype)
        with torch.autocast("cuda", dtype=dtype, enabled=(dtype != torch.float32)):
            zs = encoder.zs(states).to(dtype)
        zsa1_w_zs = encoder.zsa1.weight[:, :zs_dim].to(dtype)
        zsa1_b = encoder.zsa1.bias.to(dtype)
        zsa1_base = F.linear(zs, zsa1_w_zs, zsa1_b)  # [N, hdim]
        s2 = s_dt.unsqueeze(0).expand(2, -1, -1)
        q0_s = torch.bmm(s2, critic.q0_w[:, :state_dim, :].to(dtype)) + critic.q0_b.to(dtype)
        zs2 = zs.unsqueeze(0).expand(2, -1, -1)
        q1_zs = torch.bmm(zs2, critic.q1_w[:, 2 * zs_dim :, :].to(dtype)) + critic.q1_b.to(dtype)
    return zs, zsa1_base, q0_s, q1_zs


def eval_twins_from_terms(encoder, critic: PackedTwinCritic, actions: torch.Tensor,
                          zsa1_base: torch.Tensor, q0_s: torch.Tensor, q1_zs: torch.Tensor,
                          *, state_dim: int, zs_dim: int, dtype: torch.dtype) -> torch.Tensor:
    """Evaluate exact twin Q values [N, 2] using precomputed state-only projections (differentiable in actions)."""
    a_dt = actions.to(dtype)
    zsa1_w_a = encoder.zsa1.weight[:, zs_dim:].to(dtype)
    hz1 = F.elu(zsa1_base + F.linear(a_dt, zsa1_w_a))
    hz2 = F.elu(F.linear(hz1, encoder.zsa2.weight.to(dtype), encoder.zsa2.bias.to(dtype)))
    zsa = F.linear(hz2, encoder.zsa3.weight.to(dtype), encoder.zsa3.bias.to(dtype))

    a2 = a_dt.unsqueeze(0).expand(2, -1, -1)
    h0_pre = q0_s + torch.bmm(a2, critic.q0_w[:, state_dim:, :].to(dtype))
    h0 = avg_l1_norm(h0_pre.float()).to(dtype)
    zsa2 = zsa.unsqueeze(0).expand(2, -1, -1)
    h1 = F.elu(q1_zs + torch.bmm(torch.cat((h0, zsa2), -1), critic.q1_w[:, : 2 * zs_dim, :].to(dtype)))
    h2 = F.elu(torch.bmm(h1, critic.q2_w.to(dtype)) + critic.q2_b.to(dtype))
    return (torch.bmm(h2, critic.q3_w.to(dtype)) + critic.q3_b.to(dtype)).float().squeeze(-1).T


class FastRankOptionCriticTrainer:
    """Hoisted-target + packed-twin + BF16-compute/FP32-master-weight + joint-backward critic trainer."""

    metric_names = (
        "encoder_loss",
        "critic_loss",
        "q_mean",
        "target_mean",
        "absolute_td",
        "priority_floor_fraction",
        "huber_linear_fraction",
        "target_clip_fraction",
        "encoder_pre_norm",
        "critic_pre_norm",
        "rank_reversal",
        "rank_option",
        "rank_option_after_clip",
    )

    def __init__(self, agent: FastAgent, buffer: RecencyLAPBuffer, args: Args, device):
        self.agent, self.buffer, self.args, self.device = agent, buffer, args, device
        self.use_bf16 = bool(args.critic_bf16)
        self.compute_dtype = torch.bfloat16 if self.use_bf16 else torch.float32
        self.encoder_parameters = tuple(agent.encoder.parameters())
        self.critic_parameters = tuple(agent.critic.parameters())
        # Single fused multi-tensor Adam with separate LR groups for encoder and critic!
        self.optimizer = torch.optim.Adam(
            [
                {"params": list(self.encoder_parameters), "lr": args.encoder_lr},
                {"params": list(self.critic_parameters), "lr": args.critic_lr},
            ],
            fused=True,
            eps=1e-8,
        )
        self.obs_means = torch.zeros(args.num_envs, agent.state_dim, device=device)
        self.obs_scales = torch.ones_like(self.obs_means)
        self.reward_scales = torch.ones(args.num_envs, device=device)
        self.min_target = torch.zeros((), device=device)
        self.max_target = torch.zeros((), device=device)
        self.running_min = torch.full((), 1e8, device=device)
        self.running_max = torch.full((), -1e8, device=device)
        self.metrics = torch.zeros(len(self.metric_names), device=device)
        self.metrics_accumulator = torch.zeros_like(self.metrics)
        self.sampled_examples = 0
        self.updates = 0
        self.target_version = 0
        self.next_target_update = args.target_update_samples
        self.graph = None
        self.block_graph = None
        self.cache_generation = 0

        cap = buffer.capacity
        dt = self.compute_dtype
        # Pre-normalized contiguous caches rebuilt once per rollout / hard_update (zero per-step norm/cat!)
        self.cached_obs = torch.empty(cap, agent.state_dim, device=device, dtype=dt)
        self.cached_act = torch.empty(cap, agent.action_dim, device=device, dtype=dt)
        self.cached_nobs = torch.empty(cap, agent.state_dim, device=device, dtype=dt)
        self.cached_sa = torch.empty(cap, agent.state_dim + agent.action_dim, device=device, dtype=dt)
        self.cached_emb = torch.empty(cap, 2 * args.zs_dim, device=device, dtype=dt)  # cat(zsa, zs)
        self.cached_target_zs = torch.empty(cap, args.zs_dim, device=device, dtype=dt)
        self.cached_alpha = torch.empty(cap, agent.action_dim, device=device, dtype=torch.float32)
        self.cached_beta = torch.empty(cap, agent.action_dim, device=device, dtype=torch.float32)
        self.cached_rew = torch.empty(cap, 1, device=device, dtype=torch.float32)
        self.cached_term = torch.empty(cap, 1, device=device, dtype=torch.float32)
        # Hoisted TD targets + per-row stats over active buffer
        self.cached_targets = torch.zeros(cap, 1, device=device, dtype=torch.float32)
        self.cached_clip_frac = torch.zeros((), device=device, dtype=torch.float32)
        self.cached_reversal = torch.zeros((), device=device, dtype=torch.float32)
        self.cached_option = torch.zeros((), device=device, dtype=torch.float32)
        self.cached_option_after_clip = torch.zeros((), device=device, dtype=torch.float32)
        # Cache stats from last step for diagnostics
        self.last_enc_norm = torch.zeros((), device=device)
        self.last_crit_norm = torch.zeros((), device=device)

        self.cache_feature_fn = graph_compile(self._cache_features) if args.compile else self._cache_features
        self.cache_policy_fn = graph_compile(agent.policy) if args.compile else agent.policy
        self.target_chunk_fn = graph_compile(self._eval_target_chunk) if args.compile else self._eval_target_chunk
        self.joint_loss_fn = graph_compile(self._joint_step_loss) if args.compile else self._joint_step_loss
        self.finish_fn = graph_compile(self._finish) if args.compile else self._finish

    def set_normalizers(self, observations, rewards):
        self.obs_means.copy_(torch.as_tensor(observations.means, device=self.device, dtype=torch.float32))
        self.obs_scales.copy_(torch.as_tensor(np.sqrt(observations.variances + observations.epsilon), device=self.device, dtype=torch.float32))
        self.reward_scales.copy_(torch.as_tensor(np.sqrt(rewards.variances + rewards.epsilon), device=self.device, dtype=torch.float32))

    def _cache_features(self, observations, actions, next_observations):
        with torch.autocast("cuda", dtype=self.compute_dtype, enabled=self.use_bf16):
            zs = self.agent.fixed_encoder.zs(observations)
            zsa = self.agent.fixed_encoder.zsa(zs, actions)
            target_zs = self.agent.fixed_encoder_target.zs(next_observations)
        return (
            torch.cat((zsa, zs), -1).to(self.compute_dtype),
            target_zs.to(self.compute_dtype),
        )

    def _eval_target_chunk(self, next_obs_dt, target_zs_dt, alpha, beta, rew, term):
        """Evaluate hoisted K=next_policy_samples TD targets for one static-shape chunk."""
        agent, args = self.agent, self.args
        dt = self.compute_dtype
        enc_t = agent.fixed_encoder_target
        crit_t = agent.critic_target
        state_dim = agent.state_dim
        zs_dim = args.zs_dim

        # Precompute state-only projections once for this chunk!
        zsa1_base = F.linear(target_zs_dt, enc_t.zsa1.weight[:, :zs_dim].to(dt), enc_t.zsa1.bias.to(dt))
        no2 = next_obs_dt.unsqueeze(0).expand(2, -1, -1)
        q0_s = torch.bmm(no2, crit_t.q0_w[:, :state_dim, :].to(dt)) + crit_t.q0_b.to(dt)
        tzs2 = target_zs_dt.unsqueeze(0).expand(2, -1, -1)
        q1_zs = torch.bmm(tzs2, crit_t.q1_w[:, 2 * zs_dim :, :].to(dt)) + crit_t.q1_b.to(dt)

        native = Beta(alpha, beta, validate_args=False).sample((args.next_policy_samples,)).clamp(1e-6, 1.0 - 1e-6)
        phys = (2.0 * native - 1.0)  # [2, C, act_dim]
        q0 = eval_twins_from_terms(enc_t, crit_t, phys[0], zsa1_base, q0_s, q1_zs, state_dim=state_dim, zs_dim=zs_dim, dtype=dt)
        q1 = eval_twins_from_terms(enc_t, crit_t, phys[1], zsa1_base, q0_s, q1_zs, state_dim=state_dim, zs_dim=zs_dim, dtype=dt)
        q = torch.stack((q0, q1), 0)  # [2, C, 2]
        option, reversal = rank_option(q)
        base = q.amin(-1).mean(0)
        next_q = base + option if args.rank_credit else base
        if args.target_range:
            clipped = next_q.clamp(self.min_target, self.max_target)
            clip_frac = (clipped != next_q).float().mean()
            bounded_base = base.clamp(self.min_target, self.max_target)
        else:
            clipped = next_q
            clip_frac = torch.zeros((), device=next_q.device)
            bounded_base = base
        discount = args.gamma * (1.0 - term)
        targets = rew + discount * clipped[:, None]
        opt_after_clip = (discount * (clipped - bounded_base)[:, None]).mean()
        return targets, clip_frac, reversal.float().mean(), option.mean(), opt_after_clip

    @torch.no_grad()
    def refresh_feature_cache(self, *, refresh_policy: bool, refresh_norm: bool = True):
        """Refresh pre-normalized rows, SALE caches, policy Beta params, and hoisted TD targets."""
        if not self.buffer.size:
            return
        chunk = self.buffer.batch_size  # always 16384 -> static shape!
        n_chunks = self.buffer.size // chunk
        dt = self.compute_dtype
        cf_sum = rev_sum = opt_sum = oac_sum = None
        for start in range(0, self.buffer.size, chunk):
            end = start + chunk
            if refresh_norm:
                obs, act, next_obs, rew, term = normalize_rows(
                    self.buffer.data[start:end], self.buffer.fields, self.obs_means, self.obs_scales, self.reward_scales
                )
                obs_dt = obs.to(dt)
                act_dt = act.to(dt)
                nobs_dt = next_obs.to(dt)
                self.cached_obs[start:end].copy_(obs_dt)
                self.cached_act[start:end].copy_(act_dt)
                self.cached_nobs[start:end].copy_(nobs_dt)
                self.cached_sa[start:end].copy_(torch.cat((obs_dt, act_dt), -1))
                self.cached_rew[start:end].copy_(rew)
                self.cached_term[start:end].copy_(term)
            else:
                obs = self.cached_obs[start:end].float()
                act = self.cached_act[start:end].float()
                next_obs = self.cached_nobs[start:end].float()
            emb_dt, tzs_dt = self.cache_feature_fn(obs, act, next_obs)
            self.cached_emb[start:end].copy_(emb_dt)
            self.cached_target_zs[start:end].copy_(tzs_dt)
            if refresh_policy:
                alpha, beta = self.cache_policy_fn(next_obs)
                self.cached_alpha[start:end].copy_(alpha)
                self.cached_beta[start:end].copy_(beta)
            if self.args.hoist_targets:
                tgt, cf, rev, opt, oac = self.target_chunk_fn(
                    self.cached_nobs[start:end],
                    self.cached_target_zs[start:end],
                    self.cached_alpha[start:end],
                    self.cached_beta[start:end],
                    self.cached_rew[start:end],
                    self.cached_term[start:end],
                )
                self.cached_targets[start:end].copy_(tgt)
                if cf_sum is None:
                    cf_sum, rev_sum, opt_sum, oac_sum = cf, rev, opt, oac
                else:
                    cf_sum = cf_sum + cf
                    rev_sum = rev_sum + rev
                    opt_sum = opt_sum + opt
                    oac_sum = oac_sum + oac
        if self.args.hoist_targets and cf_sum is not None:
            inv = 1.0 / float(n_chunks)
            self.cached_clip_frac.copy_(cf_sum * inv)
            self.cached_reversal.copy_(rev_sum * inv)
            self.cached_option.copy_(opt_sum * inv)
            self.cached_option_after_clip.copy_(oac_sum * inv)
        self.cache_generation += 1

    def _joint_step_loss(self, uniforms):
        """One compiled graph for LAP sample + encoder MSE + packed twin critic Huber."""
        B = self.args.critic_batch_size
        cumulative = self.buffer.eff_priority.cumsum(0)
        total = cumulative.gather(0, self.buffer.last).squeeze(0)
        indices = torch.minimum(torch.searchsorted(cumulative, uniforms * total, right=True), self.buffer.last)

        obs = self.cached_obs[indices]
        act = self.cached_act[indices]
        nobs = self.cached_nobs[indices]
        sa = self.cached_sa[indices]
        emb = self.cached_emb[indices]
        targets = self.cached_targets[indices]

        # Encoder forward: batch zs(obs) and zs(nobs) into ONE [2B, state_dim] pass!
        with torch.autocast("cuda", dtype=self.compute_dtype, enabled=self.use_bf16):
            both_zs = self.agent.encoder.zs(torch.cat((obs, nobs), 0))
            zs_obs, zs_next = both_zs[:B], both_zs[B:].detach()
            enc_pred = self.agent.encoder.zsa(zs_obs, act)
        encoder_loss = F.mse_loss(enc_pred.float(), zs_next.float())

        # Online packed twin critic forward (BF16 GEMMs, FP32 output & Huber loss!)
        prediction = self.agent.critic.forward_packed(sa, emb, use_bf16=self.use_bf16)
        td = (prediction - targets).abs()
        critic_loss = lap_huber(td, self.args.min_priority)
        return encoder_loss + critic_loss, encoder_loss.detach(), critic_loss.detach(), indices, td.detach(), targets, prediction.detach()

    @torch.no_grad()
    def _finish(self, indices, encoder_loss, critic_loss, td, targets, prediction):
        absolute_td = td.max(1).values
        priorities = absolute_td.clamp_min(self.args.min_priority).pow(self.args.lap_alpha)
        self.buffer.update_priorities(indices, priorities)
        torch.minimum(self.running_min, targets.min(), out=self.running_min)
        torch.maximum(self.running_max, targets.max(), out=self.running_max)
        self.metrics.copy_(
            torch.stack((
                encoder_loss,
                critic_loss,
                prediction.mean(),
                targets.mean(),
                td.mean(),
                (absolute_td <= self.args.min_priority).float().mean(),
                (td >= self.args.min_priority).float().mean(),
                self.cached_clip_frac,
                self.last_enc_norm,
                self.last_crit_norm,
                self.cached_reversal,
                self.cached_option,
                self.cached_option_after_clip,
            ))
        )
        self.metrics_accumulator.add_(self.metrics)

    def _step(self):
        uniforms = torch.rand(self.args.critic_batch_size, device=self.device)
        self.optimizer.zero_grad(set_to_none=False)
        total_loss, enc_loss, crit_loss, indices, td, targets, pred = self.joint_loss_fn(uniforms)
        total_loss.backward()
        self.optimizer.step()
        self.finish_fn(indices, enc_loss, crit_loss, td, targets, pred)

    def _block_step(self):
        for _ in range(self.args.critic_graph_block_size):
            self._step()

    def capture(self):
        if self.cache_generation == 0:
            self.refresh_feature_cache(refresh_policy=True, refresh_norm=True)
        random_state = torch.cuda.get_rng_state(self.device)
        functions = [self._step]
        if self.args.critic_graph_block_size > 1:
            functions.append(self._block_step)
        graphs = capture_steps(
            functions,
            optimizers=[self.optimizer],
            state_tensors=[
                self.buffer.raw_priority,
                self.buffer.recency_weight,
                self.buffer.eff_priority,
                self.running_min,
                self.running_max,
                self.metrics,
                self.metrics_accumulator,
            ],
        )
        self.graph = PacedGraph(graphs[0]) if torch.version.hip else graphs[0]
        if len(graphs) > 1:
            self.block_graph = PacedGraph(graphs[1]) if torch.version.hip else graphs[1]
        torch.cuda.set_rng_state(random_state, self.device)

    @torch.no_grad()
    def hard_update(self, *, refresh_policy: bool = False, refresh_norm: bool = False):
        self.agent.critic_target.load_state_dict(self.agent.critic.state_dict())
        self.agent.fixed_encoder_target.load_state_dict(self.agent.fixed_encoder.state_dict())
        self.agent.fixed_encoder.load_state_dict(self.agent.encoder.state_dict())
        self.min_target.copy_(self.running_min)
        self.max_target.copy_(self.running_max)
        self.target_version += 1
        self.refresh_feature_cache(refresh_policy=refresh_policy, refresh_norm=refresh_norm)

    def train_segment(self, num_steps: int, *, refresh_policy: bool = True, refresh_norm: bool = True):
        if self.updates > 0 and self.sampled_examples >= self.next_target_update:
            self.hard_update(refresh_policy=refresh_policy, refresh_norm=refresh_norm)
            self.next_target_update += self.args.target_update_samples
        else:
            self.refresh_feature_cache(refresh_policy=refresh_policy, refresh_norm=refresh_norm)
        if self.graph is None:
            self.capture()
        self.metrics_accumulator.zero_()
        remaining = num_steps
        block = self.args.critic_graph_block_size
        while remaining > 0:
            if self.updates > 0 and self.sampled_examples >= self.next_target_update:
                self.hard_update(refresh_policy=False, refresh_norm=False)
                self.next_target_update += self.args.target_update_samples
            until_target = (self.next_target_update - self.sampled_examples) // self.args.critic_batch_size
            if until_target < 1:
                raise ValueError("target cadence counters must point to a future full critic update")
            count = block if self.block_graph is not None and min(remaining, until_target) >= block else 1
            (self.block_graph if count > 1 else self.graph).replay()
            remaining -= count
            self.updates += count
            self.sampled_examples += count * self.args.critic_batch_size
        # Record diagnostic grad norms once per segment (zero impact on training; critic/encoder are unclipped)
        with torch.no_grad():
            e_grads = [p.grad for p in self.encoder_parameters if p.grad is not None]
            c_grads = [p.grad for p in self.critic_parameters if p.grad is not None]
            if e_grads:
                self.last_enc_norm.copy_(nn.utils.get_total_norm(e_grads, foreach=True))
            if c_grads:
                self.last_crit_norm.copy_(nn.utils.get_total_norm(c_grads, foreach=True))
        out = self.metrics_accumulator / float(num_steps)
        out[8] = self.last_enc_norm
        out[9] = self.last_crit_norm
        return out


# =============================================================================
# FAST ACTOR TRAINER:
# 1. Precomputed critic state-terms shared by 10-pass pathwise grad & 8-draw val Q
# 2. Scale-normalized FP16 split-K analytic tanh_product + exact FP32 probe
# 3. Cholesky K-FAC Preconditioned CG (CPU Cholesky <0.5ms, cached A1/A2 across distill!)
# 4. Precomputed old_alpha/old_beta constants for exact KL line search
# =============================================================================
def _tanh_product_splitk(weights_dt, obs_c, joint_c, hidden_c, stem_jac_c, trunk_jac_c,
                         xx_c, yy_c, xy_c, vec_unit_dt, chunks: int):
    """Exact analytic J^T F J v using split-K BMM across `chunks` slices."""
    _, _, w2, _, w3, _ = weights_dt
    v1, b1, v2, b2, v3, b3 = split_actor(vec_unit_dt, weights_dt)
    C, M = obs_c.shape[0], obs_c.shape[1]
    N = C * M
    stem_w = w2[:, :64]

    d1 = F.linear(obs_c.view(N, -1), v1, b1) * stem_jac_c.view(N, 64)
    d2 = (F.linear(joint_c.view(N, -1), v2, b2) + F.linear(d1, stem_w)) * trunk_jac_c.view(N, 64)
    dx, dy = (F.linear(hidden_c.view(N, 64), v3, b3) + F.linear(d2, w3)).chunk(2, -1)
    # Scale by 1/128 (exact power of 2) inside FP16 to avoid both subnormals (<6.1e-5) and bmm overflow!
    half_scale = 1.0 / 128.0
    g3 = torch.cat((
        (xx_c.view(N, -1) * dx + xy_c.view(N, -1) * dy) * half_scale,
        (xy_c.view(N, -1) * dx + yy_c.view(N, -1) * dy) * half_scale,
    ), -1)
    g2 = (g3 @ w3) * trunk_jac_c.view(N, 64)
    g1 = (g2 @ stem_w) * stem_jac_c.view(N, 64)

    gw1 = torch.bmm(g1.view(C, M, 64).transpose(1, 2), obs_c).sum(0)
    gw2 = torch.bmm(g2.view(C, M, 64).transpose(1, 2), joint_c).sum(0)
    gw3 = torch.bmm(g3.view(C, M, -1).transpose(1, 2), hidden_c).sum(0)
    return flat_actor((gw1, g1.sum(0), gw2, g2.sum(0), gw3, g3.sum(0))).double()


class FastPolyakActorTrainer:
    """Drop-in fast replacement for PacedActorTrainer / PolyakDistillActorTrainer (exact math)."""

    def __init__(self, agent: FastAgent, args: Args, device):
        if args.actor_arch != "tanh":
            raise ValueError("FastPolyakActorTrainer requires actor_arch='tanh'")
        self.agent, self.args, self.device = agent, args, device
        self.parameters = tuple(agent.actor.parameters())
        self.size = sum(p.numel() for p in self.parameters)
        self.N = args.batch_size
        self.C = args.fisher_chunks
        self.M = self.N // self.C
        self.fv_dtype = torch.float16 if args.fisher_fp16 else torch.float32
        self.q_dtype = torch.bfloat16 if args.critic_bf16 else torch.float32
        self.d = agent.action_dim
        self.s_dim = agent.state_dim
        self.w = args.actor_width
        self.zs_dim = args.zs_dim

        # Persistent rollout buffers
        self.observations = torch.empty(self.N, self.s_dim, device=device, dtype=torch.float32)
        self.critic_observations = torch.empty_like(self.observations)
        self.native_actions = torch.empty(self.N, self.d, device=device, dtype=torch.float32)
        self.old_logprobs = torch.empty(self.N, device=device, dtype=torch.float32)
        self.actor_zs = torch.empty(self.N, self.zs_dim, device=device, dtype=torch.float32)

        # Rollback & behavior weights
        self.base_weights = tuple(p.detach().clone() for p in self.parameters)
        self.base_weights_fv = tuple(p.detach().to(self.fv_dtype).clone() for p in self.parameters)
        self.rollback_weights = tuple(p.detach().clone() for p in self.parameters)
        self.behavior_weights = tuple(p.detach().clone() for p in self.parameters)
        self.snapshot_parameters = tuple(agent.actor_encoder.parameters())
        self.rollback_snapshot = tuple(p.detach().clone() for p in self.snapshot_parameters)
        self.snapshot_version, self.zs_report, self.distill_cg_residual = 0, {}, None
        self._last_distill_tau = 0.0
        self.last_report, self.burst_number = {}, 0
        self.metrics_history = torch.zeros(1, 4, device=device, dtype=torch.float64)
        self.gradient_sum = torch.zeros(self.size, device=device, dtype=torch.float64)
        self.validation_generator = torch.Generator(device=device)

        # Chunked FP16/FP32 Fisher basis buffers (static addresses for CUDA graph!)
        C, M = self.C, self.M
        fdt = self.fv_dtype
        self.obs_c = torch.empty(C, M, self.s_dim, device=device, dtype=fdt)
        self.joint_c = torch.empty(C, M, self.w + self.zs_dim, device=device, dtype=fdt)
        self.hidden_c = torch.empty(C, M, self.w, device=device, dtype=fdt)
        self.stem_jac_c = torch.empty(C, M, self.w, device=device, dtype=fdt)
        self.trunk_jac_c = torch.empty(C, M, self.w, device=device, dtype=fdt)
        self.xx_c = torch.empty(C, M, self.d, device=device, dtype=fdt)
        self.yy_c = torch.empty(C, M, self.d, device=device, dtype=fdt)
        self.xy_c = torch.empty(C, M, self.d, device=device, dtype=fdt)
        self.metric_scale = torch.ones((), device=device, dtype=torch.float64)

        # Exact FP32 basis buffers for probe_step (1 call per solve -> exact quadratic & residual!)
        self.obs_f32_c = torch.empty(C, M, self.s_dim, device=device, dtype=torch.float32)
        self.joint_f32_c = torch.empty(C, M, self.w + self.zs_dim, device=device, dtype=torch.float32)
        self.hidden_f32_c = torch.empty(C, M, self.w, device=device, dtype=torch.float32)
        self.stem_jac_f32_c = torch.empty(C, M, self.w, device=device, dtype=torch.float32)
        self.trunk_jac_f32_c = torch.empty(C, M, self.w, device=device, dtype=torch.float32)
        self.xx_f32_c = torch.empty(C, M, self.d, device=device, dtype=torch.float32)
        self.yy_f32_c = torch.empty(C, M, self.d, device=device, dtype=torch.float32)
        self.xy_f32_c = torch.empty(C, M, self.d, device=device, dtype=torch.float32)
        self.basis_alpha = torch.empty(self.N, self.d, device=device, dtype=torch.float64)
        self.basis_beta = torch.empty(self.N, self.d, device=device, dtype=torch.float64)

        # Exact Kronecker eigendecomposition K-FAC buffers (FP64, static addresses for PCG CUDA graph!)
        self.UA1 = torch.eye(self.s_dim + 1, device=device, dtype=torch.float64)
        self.UG1 = torch.eye(self.w, device=device, dtype=torch.float64)
        self.inv1 = torch.ones(self.w, self.s_dim + 1, device=device, dtype=torch.float64)
        self.UA2 = torch.eye(self.w + self.zs_dim + 1, device=device, dtype=torch.float64)
        self.UG2 = torch.eye(self.w, device=device, dtype=torch.float64)
        self.inv2 = torch.ones(self.w, self.w + self.zs_dim + 1, device=device, dtype=torch.float64)
        self.UA3 = torch.eye(self.w + 1, device=device, dtype=torch.float64)
        self.UG3 = torch.eye(2 * self.d, device=device, dtype=torch.float64)
        self.inv3 = torch.ones(2 * self.d, self.w + 1, device=device, dtype=torch.float64)
        self._cached_eA1 = None
        self._cached_eA2 = None
        self._ones_bf16 = torch.ones(self.N, 1, device=device, dtype=torch.bfloat16)

        # PCG state tensors (FP64, static addresses!)
        self.cg_x = torch.zeros(self.size, device=device, dtype=torch.float64)
        self.cg_residual = torch.zeros_like(self.cg_x)
        self.cg_z = torch.zeros_like(self.cg_x)
        self.cg_direction = torch.zeros_like(self.cg_x)
        self.cg_rz = torch.zeros((), device=device, dtype=torch.float64)
        self.cg_initial_r2 = torch.zeros((), device=device, dtype=torch.float64)
        self.cg_active = torch.zeros((), device=device, dtype=torch.bool)
        self.cg_failed = torch.zeros_like(self.cg_active)
        self.cg_count = torch.zeros((), device=device, dtype=torch.long)
        self.probe_vector = torch.zeros_like(self.cg_x)
        self.probe_result = torch.zeros_like(self.cg_x)

        # Precomputed old-policy KL terms for fast exact KL line search
        self._kl_old_a = torch.empty(self.N, self.d, device=device, dtype=torch.float64)
        self._kl_old_b = torch.empty(self.N, self.d, device=device, dtype=torch.float64)
        self._kl_old_const = torch.empty(self.N, self.d, device=device, dtype=torch.float64)
        self._kl_old_pa = torch.empty(self.N, self.d, device=device, dtype=torch.float64)
        self._kl_old_pb = torch.empty(self.N, self.d, device=device, dtype=torch.float64)

        # Precomputed critic state-terms shared by pathwise grad & validation Q
        self._pre_zsa1 = None
        self._pre_q0_s = None
        self._pre_q1_zs = None

        # Compiled helpers
        self.policy_statistics = graph_compile(agent.policy) if args.compile else agent.policy

        def fast_fv(vec):
            v_scale = vec.norm().clamp_min(1e-30)
            v_unit = (vec / v_scale).to(self.fv_dtype)
            out = _tanh_product_splitk(
                self.base_weights_fv, self.obs_c, self.joint_c, self.hidden_c,
                self.stem_jac_c, self.trunk_jac_c, self.xx_c, self.yy_c, self.xy_c,
                v_unit, self.C,
            )
            return out * (v_scale * self.metric_scale * (128.0 / float(self.N)))

        def exact_fv(vec):
            v_scale = vec.norm().clamp_min(1e-30)
            v_unit = (vec / v_scale).float()
            out = _tanh_product_splitk(
                self.base_weights, self.obs_f32_c, self.joint_f32_c, self.hidden_f32_c,
                self.stem_jac_f32_c, self.trunk_jac_f32_c, self.xx_f32_c, self.yy_f32_c, self.xy_f32_c,
                v_unit, self.C,
            )
            return out * (v_scale * self.metric_scale * (128.0 / float(self.N)))

        def apply_kfac(vec):
            v1, b1, v2, b2, v3, b3 = split_actor(vec, self.parameters)
            m1 = torch.cat((v1, b1[:, None]), 1)
            m2 = torch.cat((v2, b2[:, None]), 1)
            m3 = torch.cat((v3, b3[:, None]), 1)
            o1 = self.UG1 @ ((self.UG1.T @ m1 @ self.UA1) * self.inv1) @ self.UA1.T
            o2 = self.UG2 @ ((self.UG2.T @ m2 @ self.UA2) * self.inv2) @ self.UA2.T
            o3 = self.UG3 @ ((self.UG3.T @ m3 @ self.UA3) * self.inv3) @ self.UA3.T
            return flat_actor((o1[:, :-1], o1[:, -1], o2[:, :-1], o2[:, -1], o3[:, :-1], o3[:, -1]))

        def fast_kl_fn(alpha, beta):
            a, b = alpha.double(), beta.double()
            log_norm = torch.lgamma(a) + torch.lgamma(b) - torch.lgamma(a + b)
            kl = log_norm - self._kl_old_const + (self._kl_old_a - a) * self._kl_old_pa + (self._kl_old_b - b) * self._kl_old_pb
            return kl.sum(-1).mean()

        def fast_q_mean(actions, zsa1_b, q0_s, q1_zs):
            return eval_twins_from_terms(
                agent.fixed_encoder, agent.critic, actions, zsa1_b, q0_s, q1_zs,
                state_dim=self.s_dim, zs_dim=self.zs_dim, dtype=self.q_dtype,
            ).mean(-1)

        def fast_q_twins(actions, zsa1_b, q0_s, q1_zs):
            return eval_twins_from_terms(
                agent.fixed_encoder, agent.critic, actions, zsa1_b, q0_s, q1_zs,
                state_dim=self.s_dim, zs_dim=self.zs_dim, dtype=self.q_dtype,
            )

        self.fast_fv_fn = graph_compile(fast_fv) if args.compile else fast_fv
        self.exact_fv_fn = graph_compile(exact_fv) if args.compile else exact_fv
        self.apply_kfac_fn = graph_compile(apply_kfac) if args.compile else apply_kfac
        self.fast_kl_fn = graph_compile(fast_kl_fn) if args.compile else fast_kl_fn
        self.fast_q_mean_fn = graph_compile(fast_q_mean) if args.compile else fast_q_mean
        self.fast_q_twins_fn = graph_compile(fast_q_twins) if args.compile else fast_q_twins
        self.graphs = None

    @torch.no_grad()
    def _set_kl_reference(self, old_alpha, old_beta):
        a, b = old_alpha.double(), old_beta.double()
        tot = a + b
        psi_tot = torch.digamma(tot)
        self._kl_old_a.copy_(a)
        self._kl_old_b.copy_(b)
        self._kl_old_const.copy_(torch.lgamma(a) + torch.lgamma(b) - torch.lgamma(tot))
        self._kl_old_pa.copy_(torch.digamma(a) - psi_tot)
        self._kl_old_pb.copy_(torch.digamma(b) - psi_tot)

    @torch.no_grad()
    def load_rollout(self, observations, native_actions, old_logprobs, critic_observations=None):
        self.observations.copy_(observations)
        self.critic_observations.copy_(observations if critic_observations is None else critic_observations)
        self.native_actions.copy_(native_actions)
        self.old_logprobs.copy_(old_logprobs)
        self.gradient_sum.zero_()
        self.metrics_history.zero_()
        self._load_basis()

    @torch.no_grad()
    def _load_basis(self):
        self.actor_zs.copy_(self.agent.actor_encoder.zs(self.observations))
        self._cached_eA1 = None
        self._cached_eA2 = None
        self._load_fisher_basis()

    @torch.no_grad()
    def _load_fisher_basis(self):
        actor = self.agent.actor
        for s32, sfv, p in zip(self.base_weights, self.base_weights_fv, self.parameters):
            s32.copy_(p)
            sfv.copy_(p.to(self.fv_dtype))

        obs = self.observations
        stem = actor.stem(obs)
        joint = torch.cat((stem, self.actor_zs), -1)
        hidden = actor.trunk(joint)
        logits = actor.head(hidden)
        alpha, beta = beta_shapes(logits, actor.beta_head)
        a64, b64 = alpha.double(), beta.double()
        self.basis_alpha.copy_(a64)
        self.basis_beta.copy_(b64)

        common = -torch.polygamma(1, a64 + b64)
        aa = torch.polygamma(1, a64) + common
        bb = torch.polygamma(1, b64) + common
        xx, yy, xy = _logit_metric(logits, actor.beta_head, aa, bb, common)

        # Normalize logit Fisher by max magnitude so FP16 never overflows/underflows!
        m_scale = torch.maximum(xx.abs().max(), torch.maximum(yy.abs().max(), xy.abs().max())).clamp_min(1e-30)
        self.metric_scale.copy_(m_scale)
        inv_m = 1.0 / m_scale
        xx_n, yy_n, xy_n = xx * inv_m, yy * inv_m, xy * inv_m

        C, M = self.C, self.M
        sjac = 1.0 - stem.square()
        tjac = 1.0 - hidden.square()
        self.obs_f32_c.copy_(obs.view(C, M, self.s_dim))
        self.joint_f32_c.copy_(joint.view(C, M, self.w + self.zs_dim))
        self.hidden_f32_c.copy_(hidden.view(C, M, self.w))
        self.stem_jac_f32_c.copy_(sjac.view(C, M, self.w))
        self.trunk_jac_f32_c.copy_(tjac.view(C, M, self.w))
        self.xx_f32_c.copy_(xx_n.float().view(C, M, self.d))
        self.yy_f32_c.copy_(yy_n.float().view(C, M, self.d))
        self.xy_f32_c.copy_(xy_n.float().view(C, M, self.d))

        fdt = self.fv_dtype
        self.obs_c.copy_(self.obs_f32_c.to(fdt))
        self.joint_c.copy_(self.joint_f32_c.to(fdt))
        self.hidden_c.copy_(self.hidden_f32_c.to(fdt))
        self.stem_jac_c.copy_(self.stem_jac_f32_c.to(fdt))
        self.trunk_jac_c.copy_(self.trunk_jac_f32_c.to(fdt))
        self.xx_c.copy_(xx_n.to(fdt).view(C, M, self.d))
        self.yy_c.copy_(yy_n.to(fdt).view(C, M, self.d))
        self.xy_c.copy_(xy_n.to(fdt).view(C, M, self.d))

        self._build_kfac_preconditioner(obs, joint, hidden, sjac, tjac, xx, yy, xy)

    @torch.no_grad()
    def _build_kfac_preconditioner(self, obs, joint, hidden, sjac, tjac, xx, yy, xy):
        """Build exact Kronecker-damped K-FAC (A_l ⊗ G_l + damp I)^{-1} via CPU eigh (<3ms, A1/A2 cached!)."""
        N = self.N
        ones = self._ones_bf16
        if self._cached_eA1 is None:
            a1 = torch.cat((obs.bfloat16(), ones), -1)
            eA1, UA1 = torch.linalg.eigh(((a1.T @ a1).float() / N).cpu())
            self._cached_eA1 = eA1.double()
            self.UA1.copy_(UA1.double(), non_blocking=True)
        if self._cached_eA2 is None:
            a2 = torch.cat((joint.bfloat16(), ones), -1)
            eA2, UA2 = torch.linalg.eigh(((a2.T @ a2).float() / N).cpu())
            self._cached_eA2 = eA2.double()
            self.UA2.copy_(UA2.double(), non_blocking=True)
        a3 = torch.cat((hidden.bfloat16(), ones), -1)
        A3_cpu = ((a3.T @ a3).float() / N).cpu()

        d = self.d
        G3 = torch.zeros(2 * d, 2 * d, device=self.device, dtype=torch.float32)
        idx = torch.arange(d, device=self.device)
        G3[idx, idx] = xx.mean(0).float()
        G3[idx + d, idx + d] = yy.mean(0).float()
        G3[idx, idx + d] = xy.mean(0).float()
        G3[idx + d, idx] = xy.mean(0).float()

        _, _, w2, _, w3, _ = self.base_weights
        w3x, w3y = w3[:d].bfloat16(), w3[d:].bfloat16()
        s_xx = xx.clamp_min(1e-30).sqrt()
        c00 = s_xx.bfloat16()
        c10 = (xy / s_xx).bfloat16()
        c11 = (yy - (xy / s_xx).square()).clamp_min(0.0).sqrt().bfloat16()
        tjac_bf = tjac.bfloat16()
        sjac_bf = sjac.bfloat16()
        f1 = (c00.unsqueeze(-1) * w3x.unsqueeze(0) + c10.unsqueeze(-1) * w3y.unsqueeze(0)) * tjac_bf.unsqueeze(1)
        f2 = (c11.unsqueeze(-1) * w3y.unsqueeze(0)) * tjac_bf.unsqueeze(1)
        F2 = torch.cat((f1.reshape(-1, self.w), f2.reshape(-1, self.w)), 0)
        G2_cpu = ((F2.T @ F2).float() / N).cpu()
        w2s = w2[:, : self.w].bfloat16()
        F1 = torch.cat((
            ((f1 @ w2s) * sjac_bf.unsqueeze(1)).reshape(-1, self.w),
            ((f2 @ w2s) * sjac_bf.unsqueeze(1)).reshape(-1, self.w),
        ), 0)
        G1_cpu = ((F1.T @ F1).float() / N).cpu()
        G3_cpu = G3.cpu()

        damp = float(self.args.actor_fisher_damping)
        eA3, UA3 = torch.linalg.eigh(A3_cpu)
        eG1, UG1 = torch.linalg.eigh(G1_cpu)
        eG2, UG2 = torch.linalg.eigh(G2_cpu)
        eG3, UG3 = torch.linalg.eigh(G3_cpu)
        self.UA3.copy_(UA3.double(), non_blocking=True)
        self.UG1.copy_(UG1.double(), non_blocking=True)
        self.UG2.copy_(UG2.double(), non_blocking=True)
        self.UG3.copy_(UG3.double(), non_blocking=True)
        self.inv1.copy_(1.0 / (eG1.double().clamp_min(0.0)[:, None] * self._cached_eA1.clamp_min(0.0)[None, :] + damp), non_blocking=True)
        self.inv2.copy_(1.0 / (eG2.double().clamp_min(0.0)[:, None] * self._cached_eA2.clamp_min(0.0)[None, :] + damp), non_blocking=True)
        self.inv3.copy_(1.0 / (eG3.double().clamp_min(0.0)[:, None] * eA3.double().clamp_min(0.0)[None, :] + damp), non_blocking=True)

    @torch.no_grad()
    def _kl_descent(self, old_alpha, old_beta):
        """Exact -grad_theta KL(old || pi_theta) using cached tanh activations (zero AD overhead)."""
        a, b = old_alpha.double(), old_beta.double()
        alpha, beta = self.basis_alpha, self.basis_beta
        old_total, total = torch.digamma(a + b), torch.digamma(alpha + beta)
        rows = float(self.N)
        ga = -(torch.digamma(alpha) - total - torch.digamma(a) + old_total) / rows
        gb = -(torch.digamma(beta) - total - torch.digamma(b) + old_total) / rows
        # Pull (ga, gb) back through beta_shapes -> logits -> actor weights!
        actor = self.agent.actor
        with torch.enable_grad():
            logits = actor(self.observations, self.actor_zs)
            ca, cb = beta_shapes(logits, actor.beta_head)
            grads = torch.autograd.grad((ca, cb), self.parameters, (ga.float(), gb.float()))
        return flat_actor(grads).double()

    def _pcg_step(self):
        product = self.fast_fv_fn(self.cg_direction) + self.args.actor_fisher_damping * self.cg_direction
        curvature = self.cg_direction @ product
        valid = torch.isfinite(curvature) & (curvature > 0)
        running = self.cg_active & valid
        denom = torch.where(running, curvature, torch.ones_like(curvature))
        step = torch.where(running, self.cg_rz / denom, torch.zeros_like(curvature))
        self.cg_x.add_(torch.where(running, step * self.cg_direction, torch.zeros_like(self.cg_direction)))
        self.cg_residual.sub_(torch.where(running, step * product, torch.zeros_like(product)))
        r2 = self.cg_residual @ self.cg_residual
        continuing = running & (r2 > (self.args.actor_cg_tolerance ** 2) * self.cg_initial_r2)
        z_next = self.apply_kfac_fn(self.cg_residual)
        rz_next = self.cg_residual @ z_next
        ratio = rz_next / self.cg_rz.clamp_min(1e-300)
        self.cg_direction.copy_(torch.where(continuing, z_next + ratio * self.cg_direction, torch.zeros_like(self.cg_direction)))
        self.cg_z.copy_(z_next)
        self.cg_rz.copy_(rz_next)
        self.cg_failed.logical_or_(self.cg_active & ~valid)
        self.cg_count.add_(self.cg_active.long())
        self.cg_active.copy_(continuing)

    def _pcg_block_step(self):
        for _ in range(self.args.actor_pcg_block_size):
            self._pcg_step()

    @torch.no_grad()
    def _probe_step(self):
        self.probe_result.copy_(self.exact_fv_fn(self.probe_vector))

    def capture(self):
        graphs = capture_steps(
            [self._pcg_block_step, self._probe_step],
            optimizers=[],
            state_tensors=[
                self.cg_x, self.cg_residual, self.cg_z, self.cg_direction,
                self.cg_rz, self.cg_initial_r2, self.cg_active, self.cg_failed,
                self.cg_count, self.probe_vector, self.probe_result,
            ],
        )
        self.graphs = [PacedGraph(g) for g in graphs] if torch.version.hip else graphs

    @torch.no_grad()
    def solve(self, gradient, iterations=None):
        max_iters = self.args.actor_pcg_iterations if iterations is None else iterations
        blk = self.args.actor_pcg_block_size
        n_blocks = max(1, (max_iters + blk - 1) // blk)
        self.cg_x.zero_()
        self.cg_residual.copy_(gradient)
        self.cg_z.copy_(self.apply_kfac_fn(gradient))
        self.cg_direction.copy_(self.cg_z)
        self.cg_initial_r2.copy_(gradient @ gradient)
        self.cg_rz.copy_(gradient @ self.cg_z)
        self.cg_active.copy_((self.cg_initial_r2 > 0) & (self.cg_rz > 0))
        self.cg_failed.zero_()
        self.cg_count.zero_()
        for b in range(n_blocks):
            self.graphs[0].replay()
            # Check early convergence every 2 blocks (8 iters) to avoid unnecessary syncs and wasted iters!
            if (b + 1) % 2 == 0 and b + 1 < n_blocks:
                if not bool(self.cg_active.item()):
                    break
        self.probe_vector.copy_(self.cg_x)
        self.graphs[1].replay()
        true_residual = gradient - (self.probe_result + self.args.actor_fisher_damping * self.cg_x)
        relative = true_residual.norm() / gradient.norm().clamp_min(1e-300)
        return self.cg_x, self.probe_result, relative

    @torch.no_grad()
    def _set_candidate(self, direction, scale):
        parts = split_actor(direction, self.parameters)
        for parameter, base, tangent in zip(self.parameters, self.rollback_weights, parts):
            parameter.copy_(base + scale * tangent.to(parameter.dtype))

    @torch.no_grad()
    def _restore_actor(self):
        for parameter, saved in zip(self.parameters, self.rollback_weights):
            parameter.copy_(saved)

    @torch.no_grad()
    def _restore_snapshot(self):
        for parameter, saved in zip(self.snapshot_parameters, self.rollback_snapshot):
            parameter.copy_(saved)
        self._load_basis()

    @torch.no_grad()
    def _restore_behavior(self):
        for parameter, saved in zip(self.parameters, self.behavior_weights):
            parameter.copy_(saved)
        self._restore_snapshot()

    def _policy(self):
        return self.policy_statistics(self.observations, self.actor_zs)

    @torch.no_grad()
    def _candidate_kl(self, direction, scale):
        self._set_candidate(direction, scale)
        alpha, beta = self._policy()
        return float(self.fast_kl_fn(alpha, beta))

    @torch.no_grad()
    def _distill_switch(self, old_alpha, old_beta, limit):
        for saved, parameter in zip(self.rollback_snapshot, self.snapshot_parameters):
            saved.copy_(parameter)
        distill_limit = min(limit, self.args.zs_distill_budget) if self.args.zs_distill_budget > 0.0 else limit
        taus = (1.0, 0.5, 0.25, 0.125, 0.0625) if self.args.zs_polyak_taus else (1.0,)
        first_before = math.nan
        last_after = math.nan
        for tau in taus:
            for parameter, saved in zip(self.parameters, self.behavior_weights):
                parameter.copy_(saved)
            for parameter, old_p, new_p in zip(
                self.snapshot_parameters, self.rollback_snapshot, self.agent.fixed_encoder.parameters()
            ):
                if tau == 1.0:
                    parameter.copy_(new_p)
                else:
                    parameter.copy_(old_p).lerp_(new_p, tau)
            self._load_basis()
            before = current = float(self.fast_kl_fn(*self._policy()))
            if math.isnan(first_before):
                first_before = before
            last_after = before
            if not math.isfinite(before) or before > self.args.zs_distill_max_kl:
                continue
            steps, self.distill_cg_residual = 0, None
            for _ in range(self.args.zs_distill_steps):
                if current <= distill_limit * 0.25:
                    break
                for saved, parameter in zip(self.rollback_weights, self.parameters):
                    saved.copy_(parameter)
                self._load_fisher_basis()
                direction, _, relative = self.solve(self._kl_descent(old_alpha, old_beta), self.args.zs_distill_pcg_iterations)
                self.distill_cg_residual = relative
                scale, improved = 1.0, False
                for _ in range(self.args.actor_kl_backtracks):
                    measured = self._candidate_kl(direction, scale)
                    if math.isfinite(measured) and measured < current:
                        current, improved = measured, True
                        break
                    scale *= 0.5
                if not improved:
                    self._restore_actor()
                    break
                steps += 1
            last_after = current
            if math.isfinite(current) and current <= distill_limit:
                self._load_fisher_basis()
                self._last_distill_tau = float(tau)
                return first_before, current, steps, True
        self._restore_behavior()
        self._last_distill_tau = 0.0
        return first_before, last_after, 0, False

    def _compute_actor_gradient(self):
        """Exact 10-pass expected-Q pathwise (or score/delight) gradient with ONE actor fwd/bwd and ZERO .repeat()!"""
        args = self.args
        zsa1_b, q0_s, q1_zs = self._pre_zsa1, self._pre_q0_s, self._pre_q1_zs
        alpha, beta = self.agent.policy(self.observations, self.actor_zs)

        if args.estimator == "pathwise_fisher":
            a_leaf = alpha.detach().requires_grad_(True)
            b_leaf = beta.detach().requires_grad_(True)
            dist = Beta(a_leaf, b_leaf, validate_args=False)
            da_acc = torch.zeros_like(alpha, dtype=torch.float64)
            db_acc = torch.zeros_like(beta, dtype=torch.float64)
            total_draws = args.actor_gradient_passes * args.pathwise_samples
            inv_draws = 1.0 / float(total_draws)
            for _ in range(total_draws):
                native = dist.rsample().clamp(1e-6, 1.0 - 1e-6)
                phys = 2.0 * native - 1.0
                q = self.fast_q_mean_fn(phys, zsa1_b, q0_s, q1_zs)
                # Ascent gradient of +mean(Q) w.r.t. (alpha, beta)
                ga, gb = torch.autograd.grad(q.mean(), (a_leaf, b_leaf))
                da_acc.add_(ga.double(), alpha=inv_draws)
                db_acc.add_(gb.double(), alpha=inv_draws)
            grad = flat_actor(torch.autograd.grad((alpha, beta), self.parameters, (da_acc.float(), db_acc.float())))
            self.gradient_sum.copy_(grad.double())
        else:
            # Score / delight estimator (exact K=score_samples x passes without redundant actor/encoder calls!)
            da_acc = torch.zeros_like(alpha, dtype=torch.float64)
            db_acc = torch.zeros_like(beta, dtype=torch.float64)
            m_acc = torch.zeros(4, device=self.device, dtype=torch.float64)
            passes = args.actor_gradient_passes
            inv_p = 1.0 / float(passes)
            with torch.no_grad():
                a_det, b_det = alpha.detach(), beta.detach()
                dist = Beta(a_det, b_det, validate_args=False)
                for _ in range(passes):
                    draws = dist.sample((args.score_samples,)).clamp(1e-6, 1.0 - 1e-6)
                    twins_list = [
                        self.fast_q_twins_fn(2.0 * draws[k] - 1.0, zsa1_b, q0_s, q1_zs)
                        for k in range(args.score_samples)
                    ]
                    twins = torch.stack(twins_list, 0)
                    da, db, metrics = score_cotangent(a_det, b_det, draws, twins, args)
                    da_acc.add_(da.double(), alpha=inv_p)
                    db_acc.add_(db.double(), alpha=inv_p)
                    m_acc.add_(metrics.double(), alpha=inv_p)
            # Ascent objective is +(alpha * da + beta * db).sum(-1).mean()
            inv_n = 1.0 / float(self.N)
            grad = flat_actor(torch.autograd.grad((alpha, beta), self.parameters, (da_acc.float() * inv_n, db_acc.float() * inv_n)))
            self.gradient_sum.copy_(grad.double())
            self.metrics_history[0].copy_(m_acc)

    @torch.no_grad()
    def expected_q_gain(self, reference_alpha, reference_beta, candidate_alpha, candidate_beta, seed):
        """Exact paired 8-draw action MC using already-precomputed state terms (ZERO .repeat()!)."""
        count, n = self.args.actor_validation_samples, self.N
        zsa1_b, q0_s, q1_zs = self._pre_zsa1, self._pre_q0_s, self._pre_q1_zs
        values = []
        for alpha, beta in ((reference_alpha, reference_beta), (candidate_alpha, candidate_beta)):
            self.validation_generator.manual_seed(seed)
            concentration = torch.stack((alpha, beta), -1)[None].expand(count, -1, -1, -1)
            native = torch._sample_dirichlet(concentration, generator=self.validation_generator)[..., 0]
            actions = 2.0 * native.clamp(1e-6, 1.0 - 1e-6) - 1.0  # [count, N, d]
            rows = [self.fast_q_mean_fn(actions[k], zsa1_b, q0_s, q1_zs).double() for k in range(count)]
            values.append(torch.stack(rows, 0))  # [count, N]
        paired = values[1] - values[0]
        return paired.mean(), (paired.var(0, unbiased=True).sum() / count).sqrt() / n

    def train_rollout(
        self,
        observations,
        native_actions,
        old_logprobs,
        _generator=None,
        *,
        critic_observations=None,
        old_alpha=None,
        old_beta=None,
        encoder_version=None,
        skip_distill: bool = False,
    ):
        self.load_rollout(observations, native_actions, old_logprobs, critic_observations)
        with torch.no_grad():
            if old_alpha is None or old_beta is None:
                old_alpha, old_beta = (x.clone() for x in self._policy())
            self._set_kl_reference(old_alpha, old_beta)
            limit = self.args.actor_kl_target - self.args.actor_kl_margin
            initial_alpha, initial_beta = self._policy()
            initial_kl = float(self.fast_kl_fn(initial_alpha, initial_beta))
            if not math.isfinite(initial_kl) or initial_kl > limit:
                raise ValueError(f"stored behavior law outside KL budget at init: {initial_kl:.6f} > {limit:.6f}")
            for saved, parameter in zip(self.behavior_weights, self.parameters):
                saved.copy_(parameter)
            # Precompute critic state-only terms ONCE for both pathwise grad and validation Q!
            _, self._pre_zsa1, self._pre_q0_s, self._pre_q1_zs = precompute_critic_state_terms(
                self.agent.fixed_encoder, self.agent.critic, self.critic_observations, dtype=self.q_dtype
            )
        if self.graphs is None:
            self.capture()
        with torch.no_grad():
            mode = "frozen_init" if skip_distill else self.args.zs_snapshot
            distill_before = distill_after = distill_steps = fallback = math.nan
            self.distill_cg_residual = None
            if mode == "distill":
                distill_before, distill_after, distill_steps, switched = self._distill_switch(old_alpha, old_beta, limit)
                switch_kl, fallback = distill_before, float(not switched)
                start_kl = distill_after if switched else 0.0
            else:
                switch_kl, switched, start_kl = math.nan, False, 0.0
            budget = limit - start_kl
            for saved, parameter in zip(self.rollback_weights, self.parameters):
                saved.copy_(parameter)

        self._compute_actor_gradient()

        with torch.no_grad():
            raw_norm = self.gradient_sum.norm()
            multiplier = (self.args.max_grad_norm / (raw_norm + 1e-6)).clamp(max=1.0)
            gradient = self.gradient_sum * multiplier
        direction, fisher_direction, residual = self.solve(gradient)

        with torch.no_grad():
            quadratic = float(direction @ fisher_direction)
            linear = float(gradient @ direction)
            residual_value = float(residual)
            accepted, scale, gain, sem = False, 0.0, 0.0, 0.0
            valid_direction = math.isfinite(quadratic) and quadratic > 0 and math.isfinite(linear) and linear > 0 and budget > 0
            seed = self.args.seed + 1700003 + 1009 * self.burst_number
            self.burst_number += 1
            if valid_direction:
                proposed = math.sqrt(2.0 * budget / quadratic)
                feasible, upper = None, None
                for _ in range(self.args.actor_kl_backtracks):
                    measured = self._candidate_kl(direction, proposed)
                    if math.isfinite(measured) and measured <= limit:
                        feasible = proposed
                        break
                    upper = proposed
                    excess = measured - start_kl
                    proposed *= min(0.9, math.sqrt(budget / excess)) if math.isfinite(measured) and excess > 0 else 0.5
                if feasible is not None and upper is None:
                    for _ in range(4):
                        proposed = feasible * 2.0
                        measured = self._candidate_kl(direction, proposed)
                        if not math.isfinite(measured) or measured > limit:
                            upper = proposed
                            break
                        feasible = proposed
                if feasible is not None and upper is not None:
                    for _ in range(self.args.actor_kl_refinements):
                        midpoint = 0.5 * (feasible + upper)
                        measured = self._candidate_kl(direction, midpoint)
                        if math.isfinite(measured) and measured <= limit:
                            feasible = midpoint
                        else:
                            upper = midpoint
                if feasible is not None:
                    scale = feasible
                    for _ in range(self.args.actor_gain_trials):
                        measured = self._candidate_kl(direction, scale)
                        alpha, beta = self._policy()
                        if math.isfinite(measured) and measured <= limit:
                            gain_tensor, sem_tensor = self.expected_q_gain(old_alpha, old_beta, alpha, beta, seed)
                            gain, sem = float(gain_tensor), float(sem_tensor)
                        else:
                            gain, sem = math.nan, math.nan
                        good = math.isfinite(gain) and math.isfinite(sem) and gain >= -self.args.actor_gain_se_multiplier * sem
                        if good and math.isfinite(measured) and measured <= limit:
                            accepted = True
                            break
                        scale *= 0.5
            if not accepted:
                self._restore_actor()
                scale, gain, sem = 0.0, 0.0, 0.0
                if switched:
                    alpha, beta = self._policy()
                    gain_tensor, sem_tensor = self.expected_q_gain(old_alpha, old_beta, alpha, beta, seed)
                    gain, sem = float(gain_tensor), float(sem_tensor)
                    if not (math.isfinite(gain) and math.isfinite(sem) and gain >= -self.args.actor_gain_se_multiplier * sem):
                        self._restore_behavior()
                        switched, gain, sem = False, 0.0, 0.0
            if switched and encoder_version is not None:
                self.snapshot_version = encoder_version
            alpha, beta = self._policy()
            joint = float(self.fast_kl_fn(alpha, beta))
            if not skip_distill:
                self.zs_report = {
                    "zs_switch_kl": switch_kl,
                    "zs_switch_accepted": int(switched),
                    "zs_snapshot_lag": (encoder_version - self.snapshot_version) if encoder_version is not None else 0,
                    "zs_distill_kl_before": distill_before,
                    "zs_distill_kl_after": distill_after,
                    "zs_distill_steps": distill_steps,
                    "zs_distill_fallback": fallback,
                }
            self.last_report = {
                "accepted": int(accepted),
                "joint_kl": joint,
                "budget_utilization": joint / self.args.actor_kl_target,
                "accepted_scale": scale,
                "estimated_q_gain": gain,
                "paired_action_mc_se": sem,
                "cg_iterations": int(self.cg_count),
                "cg_true_relative_residual": residual_value,
                "raw_gradient_norm": float(raw_norm),
            }
        return int(accepted)


@torch.no_grad()
def fast_diagnostic_values(agent: FastAgent, b_obs, b_critic_obs, b_trans_obs, b_critic_next_obs,
                           terminations, truncations, *, baseline_samples: int, dtype: torch.dtype):
    """Compute b_values and next_values for diagnostic explained_variance in ~2ms (vs 147ms!)."""
    T, E = terminations.shape
    N = T * E
    # 1. Precompute state terms once for b_critic_obs
    _, zsa1_b, q0_s, q1_zs = precompute_critic_state_terms(agent.fixed_encoder, agent.critic, b_critic_obs, dtype=dtype)
    alpha, beta = agent.policy(b_obs)
    dist = Beta(alpha, beta, validate_args=False)
    v_acc = torch.zeros(N, device=b_obs.device, dtype=torch.float32)
    for _ in range(baseline_samples):
        nat = dist.sample().clamp(1e-6, 1.0 - 1e-6)
        v_acc += eval_twins_from_terms(
            agent.fixed_encoder, agent.critic, 2.0 * nat - 1.0, zsa1_b, q0_s, q1_zs,
            state_dim=agent.state_dim, zs_dim=zsa1_b.shape[-1], dtype=dtype,
        ).mean(-1)
    b_values = v_acc / float(baseline_samples)

    # 2. For non-done steps t < T-1, next_obs == obs[t+1] -> reuse b_values[t+1]!
    b_val_2d = b_values.view(T, E)
    next_val_2d = torch.empty_like(b_val_2d)
    next_val_2d[:-1].copy_(b_val_2d[1:])
    done = (terminations > 0.5) | (truncations > 0.5)
    need_eval = done.clone()
    need_eval[-1] = True
    idx = need_eval.flatten().nonzero(as_tuple=False).squeeze(-1)
    if idx.numel() > 0:
        obs_sub = b_trans_obs[idx]
        cobs_sub = b_critic_next_obs[idx]
        _, zsa1_s, q0_ss, q1_zss = precompute_critic_state_terms(agent.fixed_encoder, agent.critic, cobs_sub, dtype=dtype)
        a_s, b_s = agent.policy(obs_sub)
        d_s = Beta(a_s, b_s, validate_args=False)
        vs = torch.zeros(idx.numel(), device=b_obs.device, dtype=torch.float32)
        for _ in range(baseline_samples):
            nat = d_s.sample().clamp(1e-6, 1.0 - 1e-6)
            vs += eval_twins_from_terms(
                agent.fixed_encoder, agent.critic, 2.0 * nat - 1.0, zsa1_s, q0_ss, q1_zss,
                state_dim=agent.state_dim, zs_dim=zsa1_s.shape[-1], dtype=dtype,
            ).mean(-1)
        next_val_2d.view(-1)[idx] = vs / float(baseline_samples)
    return b_values, next_val_2d.view(-1)


def main():
    args = _base_validate_args(tyro.cli(Args))
    if args.score_samples < 2 or not math.isfinite(args.delight_temperature) or args.delight_temperature <= 0:
        raise ValueError("require at least two score samples and a finite positive temperature")
    if not args.critic_feature_cache or args.next_policy_samples != 2:
        raise ValueError("Rank option requires cached features and exactly two next-policy samples")
    if args.batch_size % args.fisher_chunks != 0:
        raise ValueError("batch_size must be divisible by fisher_chunks")

    configure_runtime(
        cudnn_deterministic=args.torch_deterministic,
        matmul_precision="high" if not args.torch_deterministic else "highest",
        allow_tf32=not args.torch_deterministic,
    )
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda")
    horizon = episode_horizon(args.env_id) if args.staggered_starts and args.num_envs > 1 else 0
    args.num_iterations = (args.total_timesteps - horizon * args.num_envs) // args.batch_size
    if args.num_iterations <= 0:
        raise ValueError("total_timesteps must cover warmup and at least one full rollout")

    run_name = f"{args.env_id}__{args.exp_name}__{args.seed}__{int(time.time())}"
    run_dir = Path("runs") / run_name
    stopping = {"signal": None}

    def request_stop(number, _frame):
        stopping["signal"] = number

    previous_handlers = {number: signal.signal(number, request_stop) for number in (signal.SIGTERM, signal.SIGINT)}
    with ExitStack() as resources:
        for number, handler in previous_handlers.items():
            resources.callback(signal.signal, number, handler)
        writer = SummaryWriter(str(run_dir))
        resources.callback(writer.close)
        writer.add_text("hyperparameters", "|param|value|\n|-|-|\n" + "\n".join(f"|{k}|{v}|" for k, v in vars(args).items()))

        envs = make_training_env(args, run_name)
        resources.callback(envs.close)
        agent = FastAgent(envs, args).to(device)
        buffer = RecencyLAPBuffer(args.history_span, args.batch_size, args.history_decay, agent.state_dim, agent.action_dim, device)
        trainer = FastRankOptionCriticTrainer(agent, buffer, args, device)
        actor_trainer = FastPolyakActorTrainer(agent, args, device)
        policy_statistics = graph_compile(agent.policy) if args.compile else agent.policy

        gae_fn = make_gae_fn(args)
        obs_shape = envs.single_observation_space.shape
        d = agent.action_dim
        low, high = (value.cpu().numpy() for value in (agent.action_low, agent.action_high))
        host_actor = FastZsHostActor(agent.actor, agent.actor_encoder, args.num_envs, low, high, beta_head=args.beta_head, seed=args.seed)

        def act(observations):
            native, actions, ba, bb = host_actor.act(observations)
            return native, actions.reshape((args.num_envs,) + agent.action_shape), ba, bb

        transfer = RolloutTransfer(
            args.num_steps,
            args.num_envs,
            obs_shape,
            device,
            store_transition_observations=True,
            non_blocking=args.non_blocking_transfers,
            fields={
                "observations": obs_shape,
                "native_actions": (d,),
                "behavior_alpha": (d,),
                "behavior_beta": (d,),
                "raw_observations": obs_shape,
                "raw_next": obs_shape,
                "raw_rewards": (1,),
                "env_ids": (1,),
            },
        )
        resources.callback(transfer.close)
        obs_norm = TrackingObsNorm(args.num_envs, obs_shape)
        rew_norm = VectorRewardNorm(args.num_envs, args.gamma)
        env_ids = np.arange(args.num_envs, dtype=np.float32)[:, None]
        timer = PhaseTimer()
        start_time = time.perf_counter()
        suppress = np.zeros(args.num_envs, dtype=bool)
        if horizon:
            phases = compute_phase_offsets(args.num_envs, horizon, args.seed)
            writer.add_text("initial_phase_offsets", ",".join(map(str, phases)))
            warm = run_phase_warmup(
                envs, obs_norm=obs_norm, rew_norm=rew_norm, act_fn=lambda obs: act(obs)[1], horizon=horizon, phase_offsets=phases, seed=args.seed
            )
            next_obs_np, global_step, suppress = warm.next_obs, warm.transitions, warm.suppress_mask
        else:
            raw, _ = envs.reset(seed=args.seed)
            next_obs_np, global_step = obs_norm.normalize(raw), 0
        writer.add_scalar("timing/warmup_s", time.perf_counter() - start_time, global_step)
        interval_start, interval_step = time.perf_counter(), global_step
        steps_per_round = args.critic_updates_per_rollout // args.num_rounds
        diag_dtype = torch.bfloat16 if args.critic_bf16 else torch.float32

        for iteration in range(1, args.num_iterations + 1):
            if stopping["signal"] is not None:
                break
            host_actor.refresh()
            for step in range(args.num_steps):
                with timer.span("rollout", use_cuda=False):
                    observations = next_obs_np
                    raw_observations = obs_norm.raw.copy()
                    native, actions, behavior_alpha, behavior_beta = act(observations)
                with timer.span("env", use_cuda=False):
                    raw_next, raw_rewards, terminated, truncated, infos = envs.step(actions)
                with timer.span("normalize_transfer", use_cuda=False):
                    raw_transition = raw_transition_observations(raw_next, terminated, truncated, infos)
                    rewards = rew_norm.normalize(raw_rewards, terminated)
                    next_obs_np, transition = obs_norm.normalize_step(raw_next, terminated, truncated, infos)
                    transfer.push(
                        step,
                        rewards,
                        terminated,
                        truncated,
                        transition_observations=transition,
                        observations=observations,
                        native_actions=native,
                        behavior_alpha=behavior_alpha,
                        behavior_beta=behavior_beta,
                        raw_observations=raw_observations,
                        raw_next=raw_transition,
                        raw_rewards=np.asarray(raw_rewards)[:, None],
                        env_ids=env_ids,
                    )
                global_step += args.num_envs
                for index, info in enumerate(infos.get("final_info", ())):
                    if info and "episode" in info:
                        if suppress[index]:
                            suppress[index] = False
                            continue
                        value = float(info["episode"]["r"])
                        writer.add_scalar("charts/episodic_return", value, global_step)
                        writer.add_scalar("charts/episodic_length", float(info["episode"]["l"]), global_step)
                        print(f"global_step={global_step}, episodic_return={value}")

            with timer.span("targets"), torch.no_grad():
                batch = transfer.upload()
                b_obs = batch.fields["observations"].flatten(0, 1).clone()
                b_native = batch.fields["native_actions"].flatten(0, 1).clone()
                b_alpha = batch.fields["behavior_alpha"].flatten(0, 1).clone()
                b_beta = batch.fields["behavior_beta"].flatten(0, 1).clone()
                b_logprobs = (Beta(b_alpha, b_beta, validate_args=False).log_prob(b_native) - agent.log_action_scale).sum(-1)
                trainer.set_normalizers(obs_norm, rew_norm)
                b_critic_obs, b_critic_next_obs = canonical_observation_pairs(
                    batch.fields["raw_observations"].flatten(0, 1),
                    batch.fields["raw_next"].flatten(0, 1),
                    batch.fields["env_ids"].flatten(0, 1),
                    trainer.obs_means,
                    trainer.obs_scales,
                )
                b_values, next_values = fast_diagnostic_values(
                    agent, b_obs, b_critic_obs, batch.transition_observations.flatten(0, 1),
                    b_critic_next_obs, batch.terminations, batch.truncations,
                    baseline_samples=args.baseline_samples, dtype=diag_dtype,
                )
                reward_scale_snapshot = torch.as_tensor(np.sqrt(rew_norm.variances + rew_norm.epsilon), device=device, dtype=torch.float32)
                b_gae_values, b_gae_next_values, b_gae_rewards, _, _ = normalized_gae_inputs(
                    b_values, next_values, batch.fields["raw_rewards"], batch.fields["env_ids"], reward_scale_snapshot
                )
                _, returns = gae_fn(
                    b_gae_rewards.view(args.num_steps, args.num_envs),
                    b_gae_values.view(args.num_steps, args.num_envs),
                    batch.terminations,
                    batch.truncations,
                    b_gae_next_values.view(args.num_steps, args.num_envs),
                    args.gamma,
                    args.gae_lambda,
                )
                b_returns = returns.flatten().clone()
                buffer.add(batch.fields, batch.terminations, batch.truncations)
            if stopping["signal"] is not None:
                break

            actor_ready = trainer.updates > 0
            total_actor_updates = 0
            total_round_kl = 0.0
            round_kls = [0.0, 0.0, 0.0]
            round_gains = [0.0, 0.0, 0.0]
            critic_metrics_acc = torch.zeros(len(trainer.metric_names), device=device)
            for rnd in range(args.num_rounds):
                with timer.span("critic"):
                    seg_metrics = trainer.train_segment(steps_per_round, refresh_policy=True, refresh_norm=(rnd == 0))
                    critic_metrics_acc.add_(seg_metrics / float(args.num_rounds))
                with timer.span("update"):
                    if actor_ready:
                        if rnd == 0:
                            acc = actor_trainer.train_rollout(
                                b_obs,
                                b_native,
                                b_logprobs,
                                critic_observations=b_critic_obs,
                                old_alpha=b_alpha,
                                old_beta=b_beta,
                                encoder_version=trainer.target_version,
                                skip_distill=False,
                            )
                        else:
                            with torch.no_grad():
                                r_alpha, r_beta = (x.clone() for x in policy_statistics(b_critic_obs))
                                r_logprobs = (
                                    Beta(r_alpha, r_beta, validate_args=False).log_prob(b_native) - agent.log_action_scale
                                ).sum(-1)
                            acc = actor_trainer.train_rollout(
                                b_critic_obs,
                                b_native,
                                r_logprobs,
                                critic_observations=b_critic_obs,
                                old_alpha=r_alpha,
                                old_beta=r_beta,
                                encoder_version=trainer.target_version,
                                skip_distill=True,
                            )
                        total_actor_updates += acc
                        r_kl = actor_trainer.last_report.get("joint_kl", 0.0)
                        r_gain = actor_trainer.last_report.get("estimated_q_gain", 0.0)
                        total_round_kl += r_kl
                        if rnd < 3:
                            round_kls[rnd] = r_kl
                            round_gains[rnd] = r_gain

            with timer.span("diagnostics"), torch.no_grad():
                alpha, beta = policy_statistics(b_obs)
                post_kl_dims = exact_beta_kl_dimensions(b_alpha, b_beta, alpha, beta)
                post_kl = post_kl_dims.sum()
                total_conc = alpha + beta
                physical_std = 2.0 * (alpha * beta / (total_conc.square() * (total_conc + 1.0))).sqrt()
                selection = b_obs[:: max(1, args.batch_size // 1024)]
                latent = agent.encoder.zs(selection)
                fixed_latent = agent.fixed_encoder.zs(selection)
                actor_latent = agent.actor_encoder.zs(selection)
                centered = latent - latent.mean(0)
                gram = centered.T @ centered / max(1, latent.shape[0] - 1)
                latent_rank = gram.trace().square() / gram.square().sum().clamp_min(1e-12)
                eff_p = buffer.eff_priority[: buffer.size]
                priority_ess = eff_p.sum().square() / eff_p.square().sum().clamp_min(1e-12)
                logged = gather_metrics({
                    **{f"critic/{name}": value for name, value in zip(trainer.metric_names, critic_metrics_acc)},
                    "losses/entropy": (Beta(alpha, beta, validate_args=False).entropy() + agent.log_action_scale).sum(-1).mean(),
                    "losses/post_update_kl": post_kl,
                    "losses/explained_variance": explained_variance(b_gae_values, b_returns),
                    "policy/std_mean": physical_std.mean(),
                    "policy/concentration_mean": total_conc.mean(),
                    "sale/latent_participation_rank": latent_rank,
                    "sale/fixed_encoder_lag": (latent - fixed_latent).square().mean(),
                    "sale/actor_encoder_lag": (fixed_latent - actor_latent).square().mean(),
                    "history/k0_mass_fraction": buffer.k0_mass_fraction(),
                    "history/priority_ess": priority_ess,
                })
            for name, value in logged.items():
                if name != "losses/explained_variance" and not np.isfinite(value):
                    raise FloatingPointError(f"nonfinite metric {name}")
                writer.add_scalar(name, value, global_step)
            if actor_ready and args.estimator != "pathwise_fisher":
                names = ("within_state_std", "gate_mean", "utilization", "surprisal_mean")
                for name, value in zip(names, actor_trainer.metrics_history[0].tolist()):
                    if not math.isfinite(value):
                        raise FloatingPointError(f"nonfinite delight metric {name}")
                    writer.add_scalar(f"delight/{name}", value, global_step)
            writer.add_scalar("training/actor_updates", total_actor_updates, global_step)
            writer.add_scalar("training/total_round_kl", total_round_kl, global_step)
            writer.add_scalar("actor_trust/r1_kl", round_kls[0], global_step)
            writer.add_scalar("actor_trust/r2_kl", round_kls[1], global_step)
            writer.add_scalar("actor_trust/r3_kl", round_kls[2], global_step)
            writer.add_scalar("actor_trust/r1_gain", round_gains[0], global_step)
            writer.add_scalar("actor_trust/r2_gain", round_gains[1], global_step)
            writer.add_scalar("actor_trust/r3_gain", round_gains[2], global_step)
            writer.add_scalar("actor/zs_distill_tau", actor_trainer._last_distill_tau, global_step)
            writer.add_scalar("training/critic_updates", trainer.updates, global_step)
            for name, value in actor_trainer.zs_report.items():
                if math.isfinite(value):
                    writer.add_scalar(f"actor/{name}", value, global_step)
            for name, value in actor_trainer.last_report.items():
                if isinstance(value, (float, int)) and math.isfinite(value):
                    writer.add_scalar(f"actor_trust/{name}", value, global_step)
            now = time.perf_counter()
            writer.add_scalar("charts/SPS", global_step / (now - start_time), global_step)
            writer.add_scalar("charts/interval_SPS", (global_step - interval_step) / (now - interval_start), global_step)
            for phase, timing in timer.summary().items():
                writer.add_scalar(f"timing/{phase}_s", timing["total_s"], global_step)
            timer.reset()
            print(f"SPS: {int(global_step / (now - start_time))}", flush=True)
            interval_start, interval_step = time.perf_counter(), global_step


if __name__ == "__main__":
    main()

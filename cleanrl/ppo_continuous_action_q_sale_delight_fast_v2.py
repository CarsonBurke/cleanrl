# Q-SALE delight fast v2: eliminates the remaining bottlenecks profiled in fast_v1:
# 1. FP32 K-FAC preconditioner (20x faster than FP64 matmuls on RDNA4) + fully compiled _pcg_step
# 2. Realistic PCG early-stop tol (2e-3, still 25x tighter than v1's 0.053) + smart tau warm-start
# 3. GPU-side 8-step KL bisection with ZERO per-step float() GPU syncs (eliminates 16+ syncs/iter!)
# 4. Batched multi-draw compiled Q evaluation (zero .repeat() copies) for actor grad, val Q, and EV
# 5. Critic block_size=32 + configurable Adam betas for exact Malladi SDE batch-size scaling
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

from cleanrl.ppo_continuous_action_q_sale_delight_fast_v1 import (
    FastAgent,
    PackedTwinCritic,
    eval_twins_from_terms,
    precompute_critic_state_terms,
)
from cleanrl.ppo_continuous_action_q_sale_delight_v1 import (
    rank_option,
    score_cotangent,
)
from cleanrl.ppo_continuous_action_q_sale_matched_actor_precision_v46 import (
    TrackingObsNorm,
    avg_l1_norm,
    beta_shapes,
    canonical_observation_pairs,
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
    # Fast-engine v2 controls
    critic_graph_block_size: int = 32
    critic_adam_beta1: float = 0.9
    critic_adam_beta2: float = 0.999
    actor_gradient_batch_size: int = 1024
    actor_pcg_iterations: int = 32
    actor_pcg_tol: float = 2e-3
    """PCG relative residual stop threshold (2e-3 is ~25x tighter than v1's 0.053 and avoids spinning at FP16 floor)"""
    actor_pcg_block_size: int = 4
    use_kfac: bool = True
    """Use Kronecker K-FAC preconditioner in CG (disable to match unpreconditioned CG trajectory)"""
    zs_distill_pcg_iterations: int = 12
    zs_smart_tau_start: bool = True
    """Start Polyak distill tau search from min(1.0, 2 * last_tau) to skip guaranteed-failing tau=1.0"""
    hoist_targets: bool = True
    fisher_dtype: Literal["fp16", "bf16", "fp32"] = "fp16"
    fisher_chunks: int = 32
    critic_bf16: bool = True
    non_blocking_transfers: bool = True
    env_threads: int = 8
    compile_mode: str = "reduce-overhead"


def eval_twins_batched_from_terms(
    encoder, critic: PackedTwinCritic, actions_k: torch.Tensor,
    zsa1_base: torch.Tensor, q0_s: torch.Tensor, q1_zs: torch.Tensor,
    *, state_dim: int, zs_dim: int, dtype: torch.dtype,
) -> torch.Tensor:
    """Evaluate exact twin Q values [K, N, 2] for K draws with ZERO .repeat() copy of state terms!"""
    K, N, d = actions_k.shape
    a_dt = actions_k.to(dtype)  # [K, N, d]
    zsa1_w_a = encoder.zsa1.weight[:, zs_dim:].to(dtype)
    hz1 = F.elu(zsa1_base.unsqueeze(0) + F.linear(a_dt, zsa1_w_a)).reshape(K * N, -1)
    hz2 = F.elu(F.linear(hz1, encoder.zsa2.weight.to(dtype), encoder.zsa2.bias.to(dtype)))
    zsa = F.linear(hz2, encoder.zsa3.weight.to(dtype), encoder.zsa3.bias.to(dtype))  # [K*N, zs_dim]

    a2 = a_dt.reshape(K * N, d).unsqueeze(0).expand(2, -1, -1)  # [2, K*N, d]
    h0_a = torch.bmm(a2, critic.q0_w[:, state_dim:, :].to(dtype)).view(2, K, N, -1)
    h0_pre = (q0_s.unsqueeze(1) + h0_a).reshape(2, K * N, -1)
    h0 = avg_l1_norm(h0_pre.float()).to(dtype)
    zsa2 = zsa.unsqueeze(0).expand(2, -1, -1)
    h1_part = torch.bmm(torch.cat((h0, zsa2), -1), critic.q1_w[:, : 2 * zs_dim, :].to(dtype)).view(2, K, N, -1)
    h1 = F.elu(q1_zs.unsqueeze(1) + h1_part).reshape(2, K * N, -1)
    h2 = F.elu(torch.bmm(h1, critic.q2_w.to(dtype)) + critic.q2_b.to(dtype))
    out = (torch.bmm(h2, critic.q3_w.to(dtype)) + critic.q3_b.to(dtype)).float().squeeze(-1)  # [2, K*N]
    return out.view(2, K, N).permute(1, 2, 0)  # [K, N, 2]


class FastRankOptionCriticTrainerV2:
    """Hoisted-target + packed-twin + BF16-compute/FP32-master + block=32 + configurable Adam betas."""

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
        self.optimizer = torch.optim.Adam(
            [
                {"params": list(self.encoder_parameters), "lr": args.encoder_lr},
                {"params": list(self.critic_parameters), "lr": args.critic_lr},
            ],
            betas=(args.critic_adam_beta1, args.critic_adam_beta2),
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
        self.cached_obs = torch.empty(cap, agent.state_dim, device=device, dtype=dt)
        self.cached_act = torch.empty(cap, agent.action_dim, device=device, dtype=dt)
        self.cached_nobs = torch.empty(cap, agent.state_dim, device=device, dtype=dt)
        self.cached_sa = torch.empty(cap, agent.state_dim + agent.action_dim, device=device, dtype=dt)
        self.cached_emb = torch.empty(cap, 2 * args.zs_dim, device=device, dtype=dt)
        self.cached_target_zs = torch.empty(cap, args.zs_dim, device=device, dtype=dt)
        self.cached_alpha = torch.empty(cap, agent.action_dim, device=device, dtype=torch.float32)
        self.cached_beta = torch.empty(cap, agent.action_dim, device=device, dtype=torch.float32)
        self.cached_rew = torch.empty(cap, 1, device=device, dtype=torch.float32)
        self.cached_term = torch.empty(cap, 1, device=device, dtype=torch.float32)
        self.cached_targets = torch.zeros(cap, 1, device=device, dtype=torch.float32)
        self.cached_clip_frac = torch.zeros((), device=device, dtype=torch.float32)
        self.cached_reversal = torch.zeros((), device=device, dtype=torch.float32)
        self.cached_option = torch.zeros((), device=device, dtype=torch.float32)
        self.cached_option_after_clip = torch.zeros((), device=device, dtype=torch.float32)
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
        agent, args = self.agent, self.args
        dt = self.compute_dtype
        enc_t = agent.fixed_encoder_target
        crit_t = agent.critic_target
        state_dim = agent.state_dim
        zs_dim = args.zs_dim

        zsa1_base = F.linear(target_zs_dt, enc_t.zsa1.weight[:, :zs_dim].to(dt), enc_t.zsa1.bias.to(dt))
        no2 = next_obs_dt.unsqueeze(0).expand(2, -1, -1)
        q0_s = torch.bmm(no2, crit_t.q0_w[:, :state_dim, :].to(dt)) + crit_t.q0_b.to(dt)
        tzs2 = target_zs_dt.unsqueeze(0).expand(2, -1, -1)
        q1_zs = torch.bmm(tzs2, crit_t.q1_w[:, 2 * zs_dim :, :].to(dt)) + crit_t.q1_b.to(dt)

        native = Beta(alpha, beta, validate_args=False).sample((args.next_policy_samples,)).clamp(1e-6, 1.0 - 1e-6)
        phys = 2.0 * native - 1.0  # [2, C, act_dim]
        q = eval_twins_batched_from_terms(
            enc_t, crit_t, phys, zsa1_base, q0_s, q1_zs, state_dim=state_dim, zs_dim=zs_dim, dtype=dt
        )  # [2, C, 2]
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
        if not self.buffer.size:
            return
        chunk = self.buffer.batch_size
        n_chunks = self.buffer.size // chunk
        dt = self.compute_dtype
        cf_sum = rev_sum = opt_sum = oac_sum = None
        for start in range(0, self.buffer.size, chunk):
            end = start + chunk
            if refresh_norm:
                obs, act, next_obs, rew, term = normalize_rows(
                    self.buffer.data[start:end], self.buffer.fields, self.obs_means, self.obs_scales, self.reward_scales
                )
                obs_dt, act_dt, nobs_dt = obs.to(dt), act.to(dt), next_obs.to(dt)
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
                    cf_sum, rev_sum, opt_sum, oac_sum = cf_sum + cf, rev_sum + rev, opt_sum + opt, oac_sum + oac
        if self.args.hoist_targets and cf_sum is not None:
            inv = 1.0 / float(n_chunks)
            self.cached_clip_frac.copy_(cf_sum * inv)
            self.cached_reversal.copy_(rev_sum * inv)
            self.cached_option.copy_(opt_sum * inv)
            self.cached_option_after_clip.copy_(oac_sum * inv)
        self.cache_generation += 1

    def _joint_step_loss(self, uniforms):
        B = self.args.critic_batch_size
        cumulative = self.buffer.eff_priority.cumsum(0)
        total = cumulative.gather(0, self.buffer.last).squeeze(0)
        indices = torch.minimum(torch.searchsorted(cumulative, uniforms * total, right=True), self.buffer.last)

        obs = self.cached_obs[indices]
        act = self.cached_act[indices]
        nobs = self.cached_nobs[indices]
        sa = self.cached_sa[indices]
        emb = self.cached_emb[indices]
        if self.args.hoist_targets:
            targets = self.cached_targets[indices]
        else:
            with torch.no_grad():
                al, be = self.cached_alpha[indices], self.cached_beta[indices]
                tzs = self.cached_target_zs[indices]
                rew, term = self.cached_rew[indices], self.cached_term[indices]
                dt = self.compute_dtype
                enc_t, crit_t = self.agent.fixed_encoder_target, self.agent.critic_target
                sd, zd = self.agent.state_dim, self.args.zs_dim
                zsa1_b = F.linear(tzs, enc_t.zsa1.weight[:, :zd].to(dt), enc_t.zsa1.bias.to(dt))
                q0_s = torch.bmm(nobs.unsqueeze(0).expand(2, -1, -1), crit_t.q0_w[:, :sd, :].to(dt)) + crit_t.q0_b.to(dt)
                q1_zs = torch.bmm(tzs.unsqueeze(0).expand(2, -1, -1), crit_t.q1_w[:, 2 * zd :, :].to(dt)) + crit_t.q1_b.to(dt)
                nat = Beta(al, be, validate_args=False).sample((self.args.next_policy_samples,)).clamp(1e-6, 1.0 - 1e-6)
                q_t = eval_twins_batched_from_terms(enc_t, crit_t, 2.0 * nat - 1.0, zsa1_b, q0_s, q1_zs, state_dim=sd, zs_dim=zd, dtype=dt)
                option, _ = rank_option(q_t)
                base = q_t.amin(-1).mean(0)
                next_q = base + option if self.args.rank_credit else base
                clipped = next_q.clamp(self.min_target, self.max_target) if self.args.target_range else next_q
                targets = rew + self.args.gamma * (1.0 - term) * clipped[:, None]

        with torch.autocast("cuda", dtype=self.compute_dtype, enabled=self.use_bf16):
            both_zs = self.agent.encoder.zs(torch.cat((obs, nobs), 0))
            zs_obs, zs_next = both_zs[:B], both_zs[B:].detach()
            enc_pred = self.agent.encoder.zsa(zs_obs, act)
        encoder_loss = F.mse_loss(enc_pred.float(), zs_next.float())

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


def _tanh_product_splitk_safe(
    weights_f32, weights_dt,
    obs_c, joint_c, hidden_f32_c, stem_jac_c, trunk_jac_f32,
    xx_f32, yy_f32, xy_f32, vec64,
):
    """Exact analytic J^T F J v with FP32 head/metric (immune to high-conc yy underflow!) and FP16/BF16 trunk."""
    _, _, w2_f32, _, w3_f32, _ = weights_f32
    _, _, w2_dt, _, _, _ = weights_dt
    dt = w2_dt.dtype
    C, M = obs_c.shape[0], obs_c.shape[1]
    N = C * M
    stem_w_dt = w2_dt[:, :64]

    # Split vector in FP64 -> keep head tangent (v3, b3) in exact FP32; scale-normalize (v1, b1, v2, b2) for dt!
    v1_64, b1_64, v2_64, b2_64, v3_64, b3_64 = split_actor(vec64, weights_f32)
    v12_scale = torch.sqrt(
        (v1_64 * v1_64).sum() + (b1_64 * b1_64).sum() + (v2_64 * v2_64).sum() + (b2_64 * b2_64).sum()
    ).clamp_min(1e-30)
    inv_v12 = 1.0 / v12_scale
    v1_dt = (v1_64 * inv_v12).to(dt)
    b1_dt = (b1_64 * inv_v12).to(dt)
    v2_dt = (v2_64 * inv_v12).to(dt)
    b2_dt = (b2_64 * inv_v12).to(dt)
    v3_f32 = v3_64.float()
    b3_f32 = b3_64.float()

    # Forward tangent through stem & trunk in fast dt, then rescale to exact FP32!
    d1_dt = F.linear(obs_c.view(N, -1), v1_dt, b1_dt) * stem_jac_c.view(N, 64)
    d2_f32 = (F.linear(joint_c.view(N, -1), v2_dt, b2_dt) + F.linear(d1_dt, stem_w_dt)).float() * (
        trunk_jac_f32.view(N, 64) * v12_scale.float()
    )

    # ENTIRE head tangent + Beta logit Fisher + head pullback in EXACT FP32 (zero yy underflow at ANY conc!)
    dx, dy = (F.linear(hidden_f32_c.view(N, 64), v3_f32, b3_f32) + F.linear(d2_f32, w3_f32)).chunk(2, -1)
    inv_n = 1.0 / float(N)
    g3 = torch.cat((
        (xx_f32 * dx + xy_f32 * dy) * inv_n,
        (xy_f32 * dx + yy_f32 * dy) * inv_n,
    ), -1)  # [N, 12] FP32
    gw3 = torch.bmm(g3.view(C, M, -1).transpose(1, 2), hidden_f32_c).sum(0).double()
    gb3 = g3.sum(0).double()

    # Backprop g3 -> g2 in EXACT FP32, then scale-normalize g2 for fast dt trunk/stem BMMs!
    g2_f32 = (g3 @ w3_f32) * trunk_jac_f32.view(N, 64)
    g2_scale = g2_f32.abs().max().clamp_min(1e-30)
    g2_dt = (g2_f32 / g2_scale).to(dt)
    g1_dt = (g2_dt @ stem_w_dt) * stem_jac_c.view(N, 64)

    gw2 = torch.bmm(g2_dt.view(C, M, 64).transpose(1, 2), joint_c).sum(0).double() * g2_scale.double()
    gb2 = g2_f32.sum(0).double()
    gw1 = torch.bmm(g1_dt.view(C, M, 64).transpose(1, 2), obs_c).sum(0).double() * g2_scale.double()
    gb1 = g1_dt.float().sum(0).double() * g2_scale.double()
    return flat_actor((gw1, gb1, gw2, gb2, gw3, gb3))


class FastPolyakActorTrainerV2:
    """v2 Actor Trainer: FP32 K-FAC, compiled PCG step, zero-sync GPU KL bisection, batched multi-draw Q."""

    def __init__(self, agent: FastAgent, args: Args, device):
        if args.actor_arch != "tanh":
            raise ValueError("FastPolyakActorTrainerV2 requires actor_arch='tanh'")
        self.agent, self.args, self.device = agent, args, device
        self.parameters = tuple(agent.actor.parameters())
        self.size = sum(p.numel() for p in self.parameters)
        self.N = args.batch_size
        self.C = args.fisher_chunks
        self.M = self.N // self.C
        self.fv_dtype = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}[args.fisher_dtype]
        self.q_dtype = torch.bfloat16 if args.critic_bf16 else torch.float32
        self.d = agent.action_dim
        self.s_dim = agent.state_dim
        self.w = args.actor_width
        self.zs_dim = args.zs_dim

        self.observations = torch.empty(self.N, self.s_dim, device=device, dtype=torch.float32)
        self.critic_observations = torch.empty_like(self.observations)
        self.native_actions = torch.empty(self.N, self.d, device=device, dtype=torch.float32)
        self.old_logprobs = torch.empty(self.N, device=device, dtype=torch.float32)
        self.actor_zs = torch.empty(self.N, self.zs_dim, device=device, dtype=torch.float32)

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

        C, M = self.C, self.M
        fdt = self.fv_dtype
        self.obs_c = torch.empty(C, M, self.s_dim, device=device, dtype=fdt)
        self.joint_c = torch.empty(C, M, self.w + self.zs_dim, device=device, dtype=fdt)
        self.stem_jac_c = torch.empty(C, M, self.w, device=device, dtype=fdt)

        self.obs_f32_c = torch.empty(C, M, self.s_dim, device=device, dtype=torch.float32)
        self.joint_f32_c = torch.empty(C, M, self.w + self.zs_dim, device=device, dtype=torch.float32)
        self.hidden_f32_c = torch.empty(C, M, self.w, device=device, dtype=torch.float32)
        self.stem_jac_f32_c = torch.empty(C, M, self.w, device=device, dtype=torch.float32)
        self.trunk_jac_f32 = torch.empty(self.N, self.w, device=device, dtype=torch.float32)
        self.xx_f32 = torch.empty(self.N, self.d, device=device, dtype=torch.float32)
        self.yy_f32 = torch.empty(self.N, self.d, device=device, dtype=torch.float32)
        self.xy_f32 = torch.empty(self.N, self.d, device=device, dtype=torch.float32)
        self.basis_alpha = torch.empty(self.N, self.d, device=device, dtype=torch.float64)
        self.basis_beta = torch.empty(self.N, self.d, device=device, dtype=torch.float64)

        # FP32 Kronecker K-FAC preconditioner buffers (20x faster than FP64 on RDNA4!)
        self.UA1 = torch.eye(self.s_dim + 1, device=device, dtype=torch.float32)
        self.UG1 = torch.eye(self.w, device=device, dtype=torch.float32)
        self.inv1 = torch.ones(self.w, self.s_dim + 1, device=device, dtype=torch.float32)
        self.UA2 = torch.eye(self.w + self.zs_dim + 1, device=device, dtype=torch.float32)
        self.UG2 = torch.eye(self.w, device=device, dtype=torch.float32)
        self.inv2 = torch.ones(self.w, self.w + self.zs_dim + 1, device=device, dtype=torch.float32)
        self.UA3 = torch.eye(self.w + 1, device=device, dtype=torch.float32)
        self.UG3 = torch.eye(2 * self.d, device=device, dtype=torch.float32)
        self.inv3 = torch.ones(2 * self.d, self.w + 1, device=device, dtype=torch.float32)
        self._cached_eA1 = None
        self._cached_eA2 = None
        self._ones_bf16 = torch.ones(self.N, 1, device=device, dtype=torch.bfloat16)

        # PCG state tensors (FP64)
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

        # Precomputed old-policy KL terms + GPU bisection state
        self._kl_old_a = torch.empty(self.N, self.d, device=device, dtype=torch.float64)
        self._kl_old_b = torch.empty(self.N, self.d, device=device, dtype=torch.float64)
        self._kl_old_const = torch.empty(self.N, self.d, device=device, dtype=torch.float64)
        self._kl_old_pa = torch.empty(self.N, self.d, device=device, dtype=torch.float64)
        self._kl_old_pb = torch.empty(self.N, self.d, device=device, dtype=torch.float64)
        self._ls_dir = torch.zeros(self.size, device=device, dtype=torch.float32)
        self._ls_lo = torch.zeros((), device=device, dtype=torch.float64)
        self._ls_hi = torch.zeros((), device=device, dtype=torch.float64)
        self._ls_limit = torch.zeros((), device=device, dtype=torch.float64)

        self._pre_zsa1 = None
        self._pre_q0_s = None
        self._pre_q1_zs = None

        self.policy_statistics = graph_compile(agent.policy) if args.compile else agent.policy
        scale_factor = 128.0 / float(self.N)
        damp = float(args.actor_fisher_damping)
        tol_sq = float(args.actor_pcg_tol) ** 2

        def apply_kfac_f32(vec64):
            if not self.args.use_kfac:
                return vec64
            # Scale-normalized FP32 Kronecker K-FAC (20x faster than FP64, zero underflow/overflow!)
            vn = vec64.norm().clamp_min(1e-30)
            v32 = (vec64 / vn).float()
            v1, b1, v2, b2, v3, b3 = split_actor(v32, self.parameters)
            m1 = torch.cat((v1, b1[:, None]), 1)
            m2 = torch.cat((v2, b2[:, None]), 1)
            m3 = torch.cat((v3, b3[:, None]), 1)
            o1 = self.UG1 @ ((self.UG1.T @ m1 @ self.UA1) * self.inv1) @ self.UA1.T
            o2 = self.UG2 @ ((self.UG2.T @ m2 @ self.UA2) * self.inv2) @ self.UA2.T
            o3 = self.UG3 @ ((self.UG3.T @ m3 @ self.UA3) * self.inv3) @ self.UA3.T
            return flat_actor((o1[:, :-1], o1[:, -1], o2[:, :-1], o2[:, -1], o3[:, :-1], o3[:, -1])).double() * vn

        def compiled_pcg_step(cg_x, cg_res, cg_z, cg_dir, cg_rz, cg_init_r2, cg_act, cg_fail, cg_cnt):
            fv = _tanh_product_splitk_safe(
                self.base_weights, self.base_weights_fv,
                self.obs_c, self.joint_c, self.hidden_f32_c, self.stem_jac_c, self.trunk_jac_f32,
                self.xx_f32, self.yy_f32, self.xy_f32, cg_dir,
            )
            product = fv + damp * cg_dir
            curvature = cg_dir @ product
            valid = torch.isfinite(curvature) & (curvature > 0)
            running = cg_act & valid
            denom = torch.where(running, curvature, torch.ones_like(curvature))
            step = torch.where(running, cg_rz / denom, torch.zeros_like(curvature))
            nx = cg_x + torch.where(running, step * cg_dir, torch.zeros_like(cg_dir))
            nres = cg_res - torch.where(running, step * product, torch.zeros_like(product))
            r2 = nres @ nres
            continuing = running & (r2 > tol_sq * cg_init_r2)
            nz = apply_kfac_f32(nres)
            nrz = nres @ nz
            ratio = nrz / cg_rz.clamp_min(1e-300)
            ndir = torch.where(continuing, nz + ratio * cg_dir, torch.zeros_like(cg_dir))
            nfail = cg_fail | (cg_act & ~valid)
            ncnt = cg_cnt + cg_act.long()
            return nx, nres, nz, ndir, nrz, continuing, nfail, ncnt

        def exact_fv(vec):
            return _tanh_product_splitk_safe(
                self.base_weights, self.base_weights,
                self.obs_f32_c, self.joint_f32_c, self.hidden_f32_c, self.stem_jac_f32_c, self.trunk_jac_f32,
                self.xx_f32, self.yy_f32, self.xy_f32, vec,
            )

        def eval_kl_from_flat_delta(delta_f32, scale_scalar):
            parts = split_actor(delta_f32, self.parameters)
            sc = scale_scalar.float()
            w1, b1, w2, b2, w3, b3 = (base + sc * d_p for base, d_p in zip(self.rollback_weights, parts))
            h1 = torch.tanh(F.linear(self.observations, w1, b1))
            h2 = torch.tanh(F.linear(torch.cat((h1, self.actor_zs), -1), w2, b2))
            logits = F.linear(h2, w3, b3)
            alpha, beta = beta_shapes(logits, self.agent.actor.beta_head)
            a, b = alpha.double(), beta.double()
            log_norm = torch.lgamma(a) + torch.lgamma(b) - torch.lgamma(a + b)
            kl = log_norm - self._kl_old_const + (self._kl_old_a - a) * self._kl_old_pa + (self._kl_old_b - b) * self._kl_old_pb
            return kl.sum(-1).mean()

        def gpu_bisect_step(lo, hi, limit, delta_f32):
            mid = 0.5 * (lo + hi)
            measured = eval_kl_from_flat_delta(delta_f32, mid)
            ok = torch.isfinite(measured) & (measured <= limit)
            return torch.where(ok, mid, lo), torch.where(ok, hi, mid)

        def fast_kl_fn(alpha, beta):
            a, b = alpha.double(), beta.double()
            log_norm = torch.lgamma(a) + torch.lgamma(b) - torch.lgamma(a + b)
            kl = log_norm - self._kl_old_const + (self._kl_old_a - a) * self._kl_old_pa + (self._kl_old_b - b) * self._kl_old_pb
            return kl.sum(-1).mean()

        def fast_q_batched_mean(actions_k, zsa1_b, q0_s, q1_zs):
            return eval_twins_batched_from_terms(
                agent.fixed_encoder, agent.critic, actions_k, zsa1_b, q0_s, q1_zs,
                state_dim=self.s_dim, zs_dim=self.zs_dim, dtype=self.q_dtype,
            ).mean(-1)

        def fast_q_batched_twins(actions_k, zsa1_b, q0_s, q1_zs):
            return eval_twins_batched_from_terms(
                agent.fixed_encoder, agent.critic, actions_k, zsa1_b, q0_s, q1_zs,
                state_dim=self.s_dim, zs_dim=self.zs_dim, dtype=self.q_dtype,
            )

        self.apply_kfac_fn = graph_compile(apply_kfac_f32) if args.compile else apply_kfac_f32
        self.compiled_pcg_step = graph_compile(compiled_pcg_step) if args.compile else compiled_pcg_step
        self.exact_fv_fn = graph_compile(exact_fv) if args.compile else exact_fv
        self.eval_kl_delta_fn = graph_compile(eval_kl_from_flat_delta) if args.compile else eval_kl_from_flat_delta
        self.gpu_bisect_step_fn = graph_compile(gpu_bisect_step) if args.compile else gpu_bisect_step
        self.fast_kl_fn = graph_compile(fast_kl_fn) if args.compile else fast_kl_fn
        self.fast_q_2draws_fn = graph_compile(fast_q_batched_mean) if args.compile else fast_q_batched_mean
        self.fast_q_4draws_fn = graph_compile(fast_q_batched_mean) if args.compile else fast_q_batched_mean
        self.fast_q_score_fn = graph_compile(fast_q_batched_twins) if args.compile else fast_q_batched_twins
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

        C, M = self.C, self.M
        sjac = 1.0 - stem.square()
        tjac = 1.0 - hidden.square()
        self.obs_f32_c.copy_(obs.view(C, M, self.s_dim))
        self.joint_f32_c.copy_(joint.view(C, M, self.w + self.zs_dim))
        self.hidden_f32_c.copy_(hidden.view(C, M, self.w))
        self.stem_jac_f32_c.copy_(sjac.view(C, M, self.w))
        self.trunk_jac_f32.copy_(tjac)
        self.xx_f32.copy_(xx.float())
        self.yy_f32.copy_(yy.float())
        self.xy_f32.copy_(xy.float())

        fdt = self.fv_dtype
        self.obs_c.copy_(self.obs_f32_c.to(fdt))
        self.joint_c.copy_(self.joint_f32_c.to(fdt))
        self.stem_jac_c.copy_(self.stem_jac_f32_c.to(fdt))

        if self.args.use_kfac:
            self._build_kfac_preconditioner(obs, joint, hidden, sjac, tjac, xx, yy, xy)

    @torch.no_grad()
    def _build_kfac_preconditioner(self, obs, joint, hidden, sjac, tjac, xx, yy, xy):
        N = self.N
        ones = self._ones_bf16
        if self._cached_eA1 is None:
            a1 = torch.cat((obs.bfloat16(), ones), -1)
            eA1, UA1 = torch.linalg.eigh(((a1.T @ a1).float() / N).cpu())
            self._cached_eA1 = eA1.float()
            self.UA1.copy_(UA1.float(), non_blocking=True)
        if self._cached_eA2 is None:
            a2 = torch.cat((joint.bfloat16(), ones), -1)
            eA2, UA2 = torch.linalg.eigh(((a2.T @ a2).float() / N).cpu())
            self._cached_eA2 = eA2.float()
            self.UA2.copy_(UA2.float(), non_blocking=True)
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
        tjac_bf, sjac_bf = tjac.bfloat16(), sjac.bfloat16()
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
        self.UA3.copy_(UA3.float(), non_blocking=True)
        self.UG1.copy_(UG1.float(), non_blocking=True)
        self.UG2.copy_(UG2.float(), non_blocking=True)
        self.UG3.copy_(UG3.float(), non_blocking=True)
        self.inv1.copy_(1.0 / (eG1.float().clamp_min(0.0)[:, None] * self._cached_eA1.clamp_min(0.0)[None, :] + damp), non_blocking=True)
        self.inv2.copy_(1.0 / (eG2.float().clamp_min(0.0)[:, None] * self._cached_eA2.clamp_min(0.0)[None, :] + damp), non_blocking=True)
        self.inv3.copy_(1.0 / (eG3.float().clamp_min(0.0)[:, None] * eA3.float().clamp_min(0.0)[None, :] + damp), non_blocking=True)

    @torch.no_grad()
    def _kl_descent(self, old_alpha, old_beta):
        a, b = old_alpha.double(), old_beta.double()
        alpha, beta = self.basis_alpha, self.basis_beta
        old_total, total = torch.digamma(a + b), torch.digamma(alpha + beta)
        rows = float(self.N)
        ga = -(torch.digamma(alpha) - total - torch.digamma(a) + old_total) / rows
        gb = -(torch.digamma(beta) - total - torch.digamma(b) + old_total) / rows
        actor = self.agent.actor
        with torch.enable_grad():
            logits = actor(self.observations, self.actor_zs)
            ca, cb = beta_shapes(logits, actor.beta_head)
            grads = torch.autograd.grad((ca, cb), self.parameters, (ga.float(), gb.float()))
        return flat_actor(grads).double()

    def _pcg_block_step(self):
        for _ in range(self.args.actor_pcg_block_size):
            nx, nres, nz, ndir, nrz, nact, nfail, ncnt = self.compiled_pcg_step(
                self.cg_x, self.cg_residual, self.cg_z, self.cg_direction,
                self.cg_rz, self.cg_initial_r2, self.cg_active, self.cg_failed, self.cg_count,
            )
            self.cg_x.copy_(nx)
            self.cg_residual.copy_(nres)
            self.cg_z.copy_(nz)
            self.cg_direction.copy_(ndir)
            self.cg_rz.copy_(nrz)
            self.cg_active.copy_(nact)
            self.cg_failed.copy_(nfail)
            self.cg_count.copy_(ncnt)

    @torch.no_grad()
    def _probe_step(self):
        self.probe_result.copy_(self.exact_fv_fn(self.probe_vector))

    @torch.no_grad()
    def _bisect_8_step(self):
        for _ in range(self.args.actor_kl_refinements):
            nlo, nhi = self.gpu_bisect_step_fn(self._ls_lo, self._ls_hi, self._ls_limit, self._ls_dir)
            self._ls_lo.copy_(nlo)
            self._ls_hi.copy_(nhi)

    def capture(self):
        graphs = capture_steps(
            [self._pcg_block_step, self._probe_step, self._bisect_8_step],
            optimizers=[],
            state_tensors=[
                self.cg_x, self.cg_residual, self.cg_z, self.cg_direction,
                self.cg_rz, self.cg_initial_r2, self.cg_active, self.cg_failed,
                self.cg_count, self.probe_vector, self.probe_result,
                self._ls_dir, self._ls_lo, self._ls_hi, self._ls_limit,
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
    def _candidate_kl(self, direction_f32, scale: float):
        return float(self.eval_kl_delta_fn(direction_f32, torch.tensor(scale, device=self.device, dtype=torch.float64)))

    @torch.no_grad()
    def _distill_switch(self, old_alpha, old_beta, limit):
        for saved, parameter in zip(self.rollback_snapshot, self.snapshot_parameters):
            saved.copy_(parameter)
        distill_limit = min(limit, self.args.zs_distill_budget) if self.args.zs_distill_budget > 0.0 else limit
        all_taus = (1.0, 0.5, 0.25, 0.125, 0.0625) if self.args.zs_polyak_taus else (1.0,)
        if self.args.zs_smart_tau_start and self._last_distill_tau > 0.0:
            start_tau = min(1.0, 2.0 * self._last_distill_tau)
            taus = tuple(t for t in all_taus if t <= start_tau + 1e-9) or all_taus
        else:
            taus = all_taus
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
                dir_f32 = direction.float()
                scale, improved = 1.0, False
                for _ in range(self.args.actor_kl_backtracks):
                    measured = self._candidate_kl(dir_f32, scale)
                    if math.isfinite(measured) and measured < current:
                        self._set_candidate(direction, scale)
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
            # Batch 2 draws per call (32,768 rows, zero .repeat() copy!)
            k_chunk = 2 if total_draws % 2 == 0 else 1
            n_chunks = total_draws // k_chunk
            inv_chunks = 1.0 / float(n_chunks)
            for _ in range(n_chunks):
                native = dist.rsample((k_chunk,)).clamp(1e-6, 1.0 - 1e-6)
                phys = 2.0 * native - 1.0
                q = self.fast_q_2draws_fn(phys, zsa1_b, q0_s, q1_zs)
                ga, gb = torch.autograd.grad(q.mean(), (a_leaf, b_leaf))
                da_acc.add_(ga.double(), alpha=inv_chunks)
                db_acc.add_(gb.double(), alpha=inv_chunks)
            grad = flat_actor(torch.autograd.grad((alpha, beta), self.parameters, (da_acc.float(), db_acc.float())))
            self.gradient_sum.copy_(grad.double())
        else:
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
                    twins = self.fast_q_score_fn(2.0 * draws - 1.0, zsa1_b, q0_s, q1_zs)
                    da, db, metrics = score_cotangent(a_det, b_det, draws, twins, args)
                    da_acc.add_(da.double(), alpha=inv_p)
                    db_acc.add_(db.double(), alpha=inv_p)
                    m_acc.add_(metrics.double(), alpha=inv_p)
            inv_n = 1.0 / float(self.N)
            grad = flat_actor(torch.autograd.grad((alpha, beta), self.parameters, (da_acc.float() * inv_n, db_acc.float() * inv_n)))
            self.gradient_sum.copy_(grad.double())
            self.metrics_history[0].copy_(m_acc)

    @torch.no_grad()
    def expected_q_gain(self, reference_alpha, reference_beta, candidate_alpha, candidate_beta, seed):
        count, n = self.args.actor_validation_samples, self.N
        zsa1_b, q0_s, q1_zs = self._pre_zsa1, self._pre_q0_s, self._pre_q1_zs
        k_chunk = 4 if count % 4 == 0 else (2 if count % 2 == 0 else 1)
        q_fn = self.fast_q_4draws_fn if k_chunk == 4 else self.fast_q_2draws_fn
        values = []
        for alpha, beta in ((reference_alpha, reference_beta), (candidate_alpha, candidate_beta)):
            self.validation_generator.manual_seed(seed)
            concentration = torch.stack((alpha, beta), -1)[None].expand(count, -1, -1, -1)
            native = torch._sample_dirichlet(concentration, generator=self.validation_generator)[..., 0]
            actions = 2.0 * native.clamp(1e-6, 1.0 - 1e-6) - 1.0  # [count, N, d]
            chunks = [q_fn(actions[i : i + k_chunk], zsa1_b, q0_s, q1_zs).double() for i in range(0, count, k_chunk)]
            values.append(torch.cat(chunks, 0))  # [count, N]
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
                dir_f32 = direction.float()
                proposed = math.sqrt(2.0 * budget / quadratic)
                feasible, upper = None, None
                for _ in range(self.args.actor_kl_backtracks):
                    measured = self._candidate_kl(dir_f32, proposed)
                    if math.isfinite(measured) and measured <= limit:
                        feasible = proposed
                        break
                    upper = proposed
                    excess = measured - start_kl
                    proposed *= min(0.9, math.sqrt(budget / excess)) if math.isfinite(measured) and excess > 0 else 0.5
                if feasible is not None and upper is None:
                    for _ in range(4):
                        proposed = feasible * 2.0
                        measured = self._candidate_kl(dir_f32, proposed)
                        if not math.isfinite(measured) or measured > limit:
                            upper = proposed
                            break
                        feasible = proposed
                if feasible is not None and upper is not None:
                    # ZERO-SYNC GPU-side 8-step bisection inside a single CUDA graph replay!
                    self._ls_dir.copy_(dir_f32)
                    self._ls_lo.fill_(feasible)
                    self._ls_hi.fill_(upper)
                    self._ls_limit.fill_(limit)
                    self.graphs[2].replay()
                    feasible = float(self._ls_lo.item())
                if feasible is not None:
                    scale = feasible
                    for _ in range(self.args.actor_gain_trials):
                        measured = self._candidate_kl(dir_f32, scale)
                        if math.isfinite(measured) and measured <= limit:
                            self._set_candidate(direction, scale)
                            alpha, beta = self._policy()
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
def fast_diagnostic_values_v2(agent: FastAgent, q_4draws_fn, b_obs, b_critic_obs, b_trans_obs, b_critic_next_obs,
                              terminations, truncations, *, baseline_samples: int, dtype: torch.dtype):
    """Compiled batched diagnostic values (~3ms vs 147ms)."""
    T, E = terminations.shape
    _, zsa1_b, q0_s, q1_zs = precompute_critic_state_terms(agent.fixed_encoder, agent.critic, b_critic_obs, dtype=dtype)
    alpha, beta = agent.policy(b_obs)
    dist = Beta(alpha, beta, validate_args=False)
    k_chunk = 4 if baseline_samples % 4 == 0 else 1
    acc = torch.zeros(T * E, device=b_obs.device, dtype=torch.float32)
    for _ in range(baseline_samples // k_chunk):
        nat = dist.sample((k_chunk,)).clamp(1e-6, 1.0 - 1e-6)
        acc += q_4draws_fn(2.0 * nat - 1.0, zsa1_b, q0_s, q1_zs).sum(0)
    b_values = acc / float(baseline_samples)

    b_val_2d = b_values.view(T, E)
    next_val_2d = torch.empty_like(b_val_2d)
    next_val_2d[:-1].copy_(b_val_2d[1:])
    need_eval = ((terminations > 0.5) | (truncations > 0.5))
    need_eval[-1] = True
    idx = need_eval.flatten().nonzero(as_tuple=False).squeeze(-1)
    if idx.numel() > 0:
        obs_sub, cobs_sub = b_trans_obs[idx], b_critic_next_obs[idx]
        _, zsa1_s, q0_ss, q1_zss = precompute_critic_state_terms(agent.fixed_encoder, agent.critic, cobs_sub, dtype=dtype)
        a_s, b_s = agent.policy(obs_sub)
        nat = Beta(a_s, b_s, validate_args=False).sample((baseline_samples,)).clamp(1e-6, 1.0 - 1e-6)
        vs = eval_twins_batched_from_terms(
            agent.fixed_encoder, agent.critic, 2.0 * nat - 1.0, zsa1_s, q0_ss, q1_zss,
            state_dim=agent.state_dim, zs_dim=zsa1_s.shape[-1], dtype=dtype,
        ).mean(-1).mean(0)
        next_val_2d.view(-1)[idx] = vs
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
        trainer = FastRankOptionCriticTrainerV2(agent, buffer, args, device)
        actor_trainer = FastPolyakActorTrainerV2(agent, args, device)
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
                b_values, next_values = fast_diagnostic_values_v2(
                    agent, actor_trainer.fast_q_4draws_fn, b_obs, b_critic_obs,
                    batch.transition_observations.flatten(0, 1), b_critic_next_obs,
                    batch.terminations, batch.truncations,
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

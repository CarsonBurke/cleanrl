# qsd_belief_critic_v3: v2 with an online precision and a batch-level implicit step. v1/v2 froze curvature and noise for
#   a 256-update target period; early growth of the output layer raised the true curvature 100x within one, so the
#   steps overshot (v1 TD 23 in rollout 1, v2 diverged). Now precision and noise are filtered every step at rate rho
#   (the online-Newton recursion), and the joint step is scaled by 1 / (1 + D'HD / g'D), its implicit length on the
#   minibatch's Huber majorizer, with D'HD from an exact JVP through all layers. The noise model is also new: v1/v2
#   estimated curvature as the share of rows inside the Huber zone, which is 0 (infinite noise) when none is.
# Base, qsd_belief_critic_v2: v1 with the exact implicit (proximal) Huber step per row. v1 scaled every row by the Gaussian
#   innovation ratio 1 / (1 + r); at r ~ 2.6 that slowed all rows ~3.6x and Q lagged the returns (8k vs 11.7k at 500k).
# Base, qsd_belief_critic_v1: qsd_fast_ens_speed_v1 with a Bayesian belief over the critic's weights in place of Adam.
# - Belief: every head's layer weights W (bias as an extra input row) have a Gaussian posterior that is diagonal
#   in the layer's Kronecker eigenbasis (EKFAC): var_ij = 1 / (N/s2 m_ij + tau). m_ij = E[(U_A'x)_i^2 (U_G'd)_j^2],
#   d = dQ/dpreactivation, measured at the weights the fit runs at. The prior is centred on the initial weights;
#   its variance 1 / tau is re-estimated per layer and head by EM.
# - Evidence: N = sum of the history buffer's recency weights, so each stored row counts once however often it is
#   replayed. The recency decay is the filter's forgetting (process noise); --belief-drift surprise also inflates
#   the covariance by the measured held-out TD excess over the belief's prediction.
# - Observation noise: Huber as a scale mixture of Gaussians. Row precision is proportional to kappa = min(1, c / |td|),
#   so s2 = E[kappa td^2] / E[kappa], and the loss curvature is E[kappa]. The LAP sampling weight cancels.
# - Step (variational online Newton): d mu = -rho Sigma (N/T g + tau (mu - mu_prior)), rho = 2 B / N (the rate whose
#   stationary SGD noise equals the posterior). Each row's
#   score is the implicit one, clamp(td / (1 + r)) with r = J Sigma J' / noise: full steps while the row stays in
#   the loss's linear zone, and none overshoots its own residual. No learning rate, momentum or second moment: a weight's step size is its variance over the noise.
# - --belief-sample: the fit runs at mu +- eps, one posterior draw per head and target period with alternating
#   sign. The bootstrap target of head k uses the same draw: y = r + gamma (base +- dev_k(s')). The actor and all
#   evaluations read the posterior mean (the per-step critic/* metrics are at the draw).
# Hypothesis: Adam's per-weight scale is blind to how much evidence supports each direction. Steps sized by belief
#   fit well-determined directions within a target period and leave undetermined ones near the prior, which gives
#   lower TD and gain error at the same update count, plus a posterior the actor can later act on.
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
import torch.nn.functional as F
import triton
import triton.language as tl
import tyro
from torch.distributions import Beta
from torch.utils.tensorboard import SummaryWriter

from cleanrl.ppo_continuous_action_q_sale_delight_fast_v4 import _base_validate_args, _sample_block_tree_kernel
from cleanrl.ppo_continuous_action_q_sale_delight_v1 import rank_option
from cleanrl.ppo_continuous_action_q_sale_matched_actor_precision_v46 import (
    TrackingObsNorm,
    canonical_observation_pairs,
    exact_beta_kl_dimensions,
    make_gae_fn,
    make_training_env,
    normalize_rows,
    normalized_gae_inputs,
    raw_transition_observations,
)
from cleanrl.ppo_continuous_action_qsd_fast_ens_speed_v1 import (
    CRITIC_KERNEL_LAUNCH,
    PRIORITY_ROWS,
    PRIORITY_WARPS,
    Args as SpeedArgs,
    FastEnsActorV1,
    FastEnsAgent,
    FastEnsCriticV1,
    HindsightTrust,
    _critic_bwd_dx_fused_kernel,
    _ens_critic_fwd_fused_kernel,
    _ens_update_priorities_kernel,
    eval_heads_from_terms,
    fast_diagnostic_values_ens,
    physical_mean_action,
    resolve_rollout_threads,
    sample_centered_gaussian_z,
)
from cleanrl.q_sale_hist.ppo_continuous_action_q_sale_hist_v1 import RecencyLAPBuffer
from cleanrl.shared.fast_fused_rollout import FusedCheetahRollout
from cleanrl.shared.fast_fused_rollout_indexed_v2 import FusedCheetahRolloutIndexed
from cleanrl.shared.fast_zs_host_actor import FastZsHostActor
from cleanrl.shared.ppo_loop import explained_variance, gather_metrics
from cleanrl.shared.rollout_graph import graph_compile
from cleanrl.shared.rollout_transfer import RolloutTransfer
from cleanrl.shared.runtime import configure_runtime
from cleanrl.shared.staggered_envs import compute_phase_offsets, episode_horizon, run_phase_warmup
from cleanrl.shared.timing import PhaseTimer
from cleanrl.shared.vector_norm import VectorRewardNorm


@dataclass
class Args(SpeedArgs):
    exp_name: str = Path(__file__).stem
    critic_belief: bool = True
    """weight-belief filter for the critic; off: speed_v1's Adam critic"""
    belief_sample: bool = True
    """fit at posterior weight draws, with the same draw in the bootstrap target; off: fit at the mean"""
    belief_drift: Literal["window", "surprise"] = "window"
    """window: the recency decay is the only forgetting; surprise: inflate the covariance to match held-out TD"""
    belief_rows: int = 4096
    """LAP-sampled rows per curvature estimate"""
    belief_noise_decay: float = 0.99
    """EMA decay of the observation-noise statistics, per critic step"""
    belief_gain_draws: int = 2
    """antithetic posterior pairs for the predicted std of the actor's policy gain"""


@triton.jit
def _paired_residual_kernel(
    idx_ptr, pred_ptr, tgt_ptr, dev_ptr, step_base_ptr, dpred_ptr, td_ptr, inv_b, min_prio,
    STEP_OFF: tl.constexpr, NH: tl.constexpr, NHP: tl.constexpr, BLOCK_B: tl.constexpr,
):
    """Residual of head k at draw sign s = 1 - 2 (step & 1): pred_k - (y + s dev_k); same clamp as the forward."""
    rows = tl.program_id(0) * BLOCK_B + tl.arange(0, BLOCK_B)
    cols = tl.arange(0, NHP)
    mask = cols[None, :] < NH
    step = tl.load(step_base_ptr) + STEP_OFF
    sign = 1.0 - 2.0 * (step & 1).to(tl.float32)
    idx = tl.load(idx_ptr + rows)
    dev = tl.load(dev_ptr + idx[:, None] * NH + cols[None, :], mask=mask, other=0.0)
    pred = tl.load(pred_ptr + rows[:, None] * NH + cols[None, :], mask=mask, other=0.0)
    diff = pred - tl.load(tgt_ptr + rows)[:, None] - sign * dev
    dpred = (tl.minimum(tl.maximum(diff, -min_prio), min_prio) * inv_b).to(tl.bfloat16)
    tl.store(dpred_ptr + cols[None, :] * 256 + rows[:, None], dpred, mask=mask)
    tl.store(td_ptr + rows[:, None] * NH + cols[None, :], tl.abs(diff), mask=mask)


class BeliefLayer:
    """Gaussian belief over one packed layer [K, n_in + 1, n_out], the bias being the last input row.

    mean = anchor + U_A delta U_G'; `anchor` only re-centres the arithmetic, the prior mean is the initial weights.
    curvature, std, gain, prior_offset and draw live in the eigenbasis; `noise` is the draw in weight space."""

    def __init__(self, name, critic_opt, heads, n_in, n_out, device):
        self.name, self.n_in, self.n_out = name, n_in, n_out
        w, b = critic_opt.offsets[f"{name}_w"], critic_opt.offsets[f"{name}_b"]
        nw, nb = heads * n_in * n_out, heads * n_out
        self.master, self.shadow = (
            (flat[w : w + nw].view(heads, n_in, n_out), flat[b : b + nb].view(heads, 1, n_out))
            for flat in (critic_opt.master, critic_opt.shadow)
        )
        self.anchor = torch.cat(self.master, 1)
        self.prior_mean = self.anchor.clone()
        self.target_mean = self.anchor.clone()
        self.u_in = torch.eye(n_in + 1, device=device).repeat(heads, 1, 1)
        self.u_out = torch.eye(n_out, device=device).repeat(heads, 1, 1)
        self.delta, self.curvature, self.gain, self.prior_offset, self.draw, self.noise = (
            torch.zeros_like(self.anchor) for _ in range(6)
        )
        self.prior_var = self.anchor.square().mean((1, 2), keepdim=True)
        self.std = self.prior_var.sqrt().expand_as(self.anchor).clone()
        self.damping = torch.zeros_like(self.prior_var)
        self.effective_dim = torch.zeros(heads, device=device)

    def project(self, inputs, grads):
        """Rows [K, n, n_in] and [K, n, n_out] in the eigenbasis; the bias input is 1."""
        x = torch.baddbmm(self.u_in[:, -1:, :], inputs, self.u_in[:, :-1, :])
        return x, (torch.bmm(grads, self.u_out) if self.n_out > 1 else grads)

    def rotate(self, coefficients):
        out = torch.bmm(self.u_in, coefficients)
        return torch.bmm(out, self.u_out.mT) if self.n_out > 1 else out

    def unrotate(self, weights):
        out = torch.bmm(self.u_in.mT, weights)
        return torch.bmm(out, self.u_out) if self.n_out > 1 else out

    def filter_precision(self, x, unit, rho, noise_var, curvature_scale, evidence):
        """Online-Newton precision recursion, then the per-direction gain rho Sigma N / (s2 h). [K] noise inputs."""
        self.curvature.lerp_(torch.bmm(x.square().mT, unit.square()) / x.shape[1], rho)
        self.damping.copy_((noise_var / evidence)[:, None, None] / self.prior_var)
        torch.div(rho / curvature_scale[:, None, None], self.curvature + self.damping, out=self.gain)

    def apply(self, direction, curvature_scale, scale):
        """delta += scale (gain (N/T)-weighted loss direction and prior pull); both share the fixed point."""
        pull = self.gain * (self.damping * curvature_scale[:, None, None])
        self.delta.add_(scale * (pull * (self.prior_offset - self.delta) - direction))

    def write_shadow(self, sign=None):
        coefficients = self.delta if sign is None else torch.addcmul(self.delta, self.draw, sign)
        weights = self.anchor + self.rotate(coefficients)
        self.shadow[0].copy_(weights[:, :-1])
        self.shadow[1].copy_(weights[:, -1:])

    def commit(self):
        """Fold delta into the anchor and publish the posterior mean to the master and its shadow. Idempotent."""
        self.anchor.add_(self.rotate(self.delta))
        self.delta.zero_()
        for flat in (self.master, self.shadow):
            flat[0].copy_(self.anchor[:, :-1])
            flat[1].copy_(self.anchor[:, -1:])

    def set_basis(self, inputs, grads):
        rows = inputs.shape[1]
        x = F.pad(inputs, (0, 1), value=1.0)
        self.u_in.copy_(torch.linalg.eigh(x.mT @ x / rows).eigenvectors)
        if self.n_out > 1:
            self.u_out.copy_(torch.linalg.eigh(grads.mT @ grads / rows).eigenvectors)

    def measure(self, inputs, grads):
        x, d = self.project(inputs, grads)
        return torch.bmm(x.square().mT, d.square()) / inputs.shape[1]

    def set_width(self, noise_var, evidence):
        """EM step on the prior variance, then the posterior std from `curvature`. noise_var s2: [K]."""
        self.prior_var.copy_(((self.anchor - self.prior_mean).square() + self.std.square()).mean((1, 2), keepdim=True))
        s2_over_n = (noise_var / evidence)[:, None, None]
        self.damping.copy_(s2_over_n / self.prior_var)
        self.std.copy_((s2_over_n / (self.curvature + self.damping)).sqrt())
        self.effective_dim.copy_((self.curvature / (self.curvature + self.damping)).sum((1, 2)))

    def set_draw(self):
        self.draw.copy_(torch.randn_like(self.std) * self.std)
        self.noise.copy_(self.rotate(self.draw))

    def set_prior_offset(self):
        self.prior_offset.copy_(self.unrotate(self.prior_mean - self.anchor))


class BeliefCritic(FastEnsCriticV1):
    """speed_v1's critic engine with the fused dW + Adam kernel replaced by the weight-belief filter.

    Target period: commit the mean, re-measure curvature and noise, draw the period's deviations, evaluate the
    targets at the same draws. The eigenbasis is recomputed once per rollout; the encoder keeps Adam."""

    def __init__(self, agent, buffer, args, device):
        super().__init__(agent, buffer, args, device)
        K, opt = self.heads, self.critic_opt
        self.layers = [
            BeliefLayer("q0", opt, K, self.sa_dim, 256, device),
            BeliefLayer("q1", opt, K, 768, 256, device),
            BeliefLayer("q2", opt, K, 256, 256, device),
            BeliefLayer("q3", opt, K, 256, 1, device),
        ]
        self.critic_target_minus = copy.deepcopy(agent.critic_target).requires_grad_(False) if args.belief_sample else None
        self.cached_dev = torch.zeros(buffer.capacity, K, device=device)
        self.noise_ema = torch.zeros(3, K, device=device)  # E[kappa], E[kappa td^2], EMA weight
        self.noise_var = torch.ones(K, device=device)
        self.curvature_scale = torch.ones(K, device=device)
        self.evidence = torch.ones((), device=device)
        self.rho = torch.zeros((), device=device)
        self.predictive_var = torch.zeros((), device=device)
        self.window_predictive_var = torch.zeros((), device=device)  # without the surprise inflation
        self.leverage = torch.zeros(4, device=device)  # innovation ratio max, median; mean row weight; min step scale
        self.fresh_td_ms, self.fitted_td_ms, self.drift = (torch.zeros((), device=device) for _ in range(3))
        self.drift_ema = torch.zeros(2, device=device)  # held-out excess, its prediction
        self.dev_rms = torch.zeros((), device=device)
        self.rollouts = 0

    # ---- belief -------------------------------------------------------------------------------------------
    def _forward(self, sa_emb, sign=0.0):
        """fp32 forward at mean + sign * noise: per-layer weights, inputs, (pre-)activations and Q [K, n]."""
        K, sd = self.heads, self.sa_dim
        w = [layer.anchor + sign * layer.noise if sign else layer.anchor for layer in self.layers]
        sa, emb = (part.expand(K, -1, -1) for part in (sa_emb[:, :sd], sa_emb[:, sd:]))

        def affine(x, weight):
            return torch.baddbmm(weight[:, -1:], x, weight[:, :-1])

        p0 = affine(sa, w[0])
        d0 = p0.abs().mean(-1, keepdim=True).clamp_min(1e-8)
        h0 = p0 / d0
        in1 = torch.cat((h0, emb), -1)
        p1 = affine(in1, w[1])
        h1 = F.elu(p1)
        p2 = affine(h1, w[2])
        h2 = F.elu(p2)
        return w, (sa, in1, h1, h2), (p0, d0, h0, p1, p2), affine(h2, w[3]).squeeze(-1)

    def _curvature_rows(self, rows, sign=0.0):
        """Per-row layer inputs and unit-output backprops dQ/dpreactivation at LAP-sampled buffer rows."""
        cumulative = self.buffer.eff_priority.cumsum(0)
        u = torch.rand(rows, device=self.device) * cumulative[-1]
        idx = torch.minimum(torch.searchsorted(cumulative, u, right=True), self.buffer.last)
        (_, w1, w2, w3), inputs, (p0, d0, h0, p1, p2), _ = self._forward(self.cached_sa_emb[idx].float(), sign)
        g2 = w3[:, :-1].mT * torch.where(p2 > 0, 1.0, p2.exp())
        g1 = torch.bmm(g2, w2[:, :-1].mT) * torch.where(p1 > 0, 1.0, p1.exp())
        dh0 = torch.bmm(g1, w1[:, :256].mT)
        g0 = (dh0 - p0.sign() * (dh0 * h0).mean(-1, keepdim=True)) / d0
        return inputs, (g0, g1, g2, torch.ones_like(d0))

    def _fit_rows(self):
        """Curvature rows at the weights the fit visits: both signs of the current draw, or the mean."""
        if not self.args.belief_sample:
            return self._curvature_rows(self.args.belief_rows)
        halves = [self._curvature_rows(self.args.belief_rows // 2, sign) for sign in (1.0, -1.0)]
        return tuple([torch.cat(pair, 1) for pair in zip(*(half[part] for half in halves))] for part in (0, 1))

    def _set_basis(self):
        """New eigenbases, with the width curvature re-expressed in them at the previous draw."""
        precision = torch.get_float32_matmul_precision()
        rows = self._fit_rows()
        torch.set_float32_matmul_precision("highest")  # TF32's 1e-3 error would swamp the small eigenvalues
        for layer, x, g in zip(self.layers, *rows):
            layer.set_basis(x, g)
        torch.set_float32_matmul_precision(precision)
        for layer, x, g in zip(self.layers, *self._fit_rows()):
            layer.curvature.copy_(layer.measure(x, g))

    def _read_noise(self):
        h, v, weight = self.noise_ema
        self.curvature_scale.copy_(torch.where(weight > 0, h / weight.clamp_min(1e-12), 1.0))
        self.noise_var.copy_(torch.where(weight > 0, v / h.clamp_min(1e-12), 1.0))

    def _set_posterior(self):
        """Evidence, posterior width and draw for the coming target period (deltas are zero here).

        The curvature is blended with a fresh measurement at the period's features and draw; the steps then
        filter it online."""
        self._read_noise()
        window = self.buffer.recency_weight.sum()
        inflation = 1.0
        if self.args.belief_drift == "surprise":
            excess, predicted = self.drift_ema
            inflation = torch.where(predicted > 0, excess / predicted.clamp_min(1e-12), 1.0).clamp(0.1, 10.0)
        self.evidence.copy_(window / inflation)
        self.rho.copy_((2.0 * self.args.critic_batch_size / self.evidence).clamp_max(1.0))
        if self.args.belief_sample:
            for layer in self.layers:
                layer.set_width(self.noise_var, self.evidence)
                layer.set_draw()
        for layer, x, g in zip(self.layers, *self._fit_rows()):
            curvature = layer.measure(x, g)
            if self.args.belief_sample:
                layer.curvature.lerp_(curvature, 0.5)
            else:
                layer.curvature.copy_(curvature)
                layer.set_width(self.noise_var, self.evidence)
            layer.set_prior_offset()
        self.predictive_var.copy_((self.noise_var * sum(layer.effective_dim for layer in self.layers)).mean() / self.evidence)
        self.window_predictive_var.copy_(self.predictive_var / inflation)

    def _batch_jvp(self, projected, directions):
        """dQ [K, B] on the minibatch for the joint weight direction of all layers (eigenbasis coefficients)."""
        c = self.agent.critic

        def own(layer, x, direction):
            out = torch.bmm(x, direction)
            return torch.bmm(out, layer.u_out.mT) if layer.n_out > 1 else out

        t0, t1, t2, t3 = (own(layer, x, v) for layer, (x, _), v in zip(self.layers, projected, directions))
        h0 = self.h0_s.float()
        t0 = (t0 - h0 * (self.p0_s.sign() * t0).mean(-1, keepdim=True)) * self.d0i_s.unsqueeze(-1)
        t1 = (t1 + torch.bmm(t0, c.q1_w[:, :256].float())) * torch.where(self.p1_s > 0, 1.0, self.h1_s.float() + 1.0)
        t2 = (t2 + torch.bmm(t1, c.q2_w.float())) * torch.where(self.p2_s > 0, 1.0, self.h2_s.float() + 1.0)
        return (t3 + torch.bmm(t2, c.q3_w.float())).squeeze(-1)

    def _belief_step(self, rows):
        """Joint step of all layers from (inputs, loss gradients) rows, implicit per row and over the batch.

        Row: a step moves its own residual by r psi, so psi = clamp(td - r psi) = clamp(td / (1 + r)).
        Batch: along the direction D, minimizing g'D s + s^2 D'HD / 2 + s^2 g'D / 2 gives s = 1 / (1 + D'HD / g'D),
        H the Huber majorizer (curvature min(1, c / |td|)). s ~ 1 while the filtered curvature is current."""
        batch, c = self.args.critic_batch_size, float(self.args.min_priority)
        dpred, td = self.dpred_s.float(), self.td_s.T.clamp_min(1e-12)
        unit_scale = torch.where(dpred != 0, 1.0 / dpred, 0.0).unsqueeze(-1)
        self._read_noise()
        projected = [layer.project(x, d) for layer, (x, d) in zip(self.layers, rows)]
        ratio = torch.zeros_like(td)
        for layer, (x, d) in zip(self.layers, projected):
            unit = d * unit_scale
            layer.filter_precision(x, unit, self.rho, self.noise_var, self.curvature_scale, self.evidence)
            ratio += (torch.bmm(x.square(), layer.gain) * unit.square()).sum(-1) / batch
        weight = (td / (1.0 + ratio)).clamp_max(c) / td.clamp_max(c)
        directions = [
            torch.bmm(x.mT, d * weight.unsqueeze(-1)) * layer.gain for layer, (x, d) in zip(self.layers, projected)
        ]
        dq = self._batch_jvp(projected, directions)
        slope = (dpred * weight * dq).sum(-1)
        bend = (dq.square() * (c / td).clamp_max(1.0)).mean(-1)
        scale = slope / (slope + bend).clamp_min(1e-30)
        for layer, direction in zip(self.layers, directions):
            layer.apply(direction, self.curvature_scale, scale[:, None, None])
        return ratio, weight, scale

    def _write_target_weights(self):
        """Target critic(s) = last hard-updated mean, displaced by +- the period's draw."""
        for layer in self.layers:
            noise = layer.noise if self.args.belief_sample else 0.0
            for module, sign in ((self.agent.critic_target, 1.0), (self.critic_target_minus, -1.0)):
                if module is not None:
                    weights = layer.target_mean + sign * noise
                    getattr(module, f"{layer.name}_w").copy_(weights[:, :-1])
                    getattr(module, f"{layer.name}_b").copy_(weights[:, -1:])

    def _write_shadow(self, step_off):
        """Fit-time weights of critic step `step_t + step_off`."""
        sign = 1.0 - 2.0 * ((self.critic_opt.step_t + step_off) & 1).float() if self.args.belief_sample else None
        for layer in self.layers:
            layer.write_shadow(sign)

    @torch.no_grad()
    def commit(self):
        for layer in self.layers:
            layer.commit()

    def _newest_td_ms(self):
        start = self.buffer.last_slot_start
        rows = slice(start, start + self.buffer.batch_size)
        q = self._forward(self.cached_sa_emb[rows].float())[-1].T
        q = q + self.agent.critic.prior_scale() * self.cached_prior[rows]
        return (q - self.cached_targets[rows, None]).square().mean()

    def _update_noise(self):
        """Scale-mixture statistics of the LAP-sampled residuals: E[kappa] and E[kappa td^2] per head."""
        td = self.td_s
        kappa = (float(self.args.min_priority) / td.clamp_min(1e-12)).clamp_max(1.0)
        moments = torch.stack((kappa.mean(0), (kappa * td.square()).mean(0), torch.ones_like(kappa[0])))
        self.noise_ema.lerp_(moments, 1.0 - self.args.belief_noise_decay)

    @torch.no_grad()
    def gain_std(self, actor_trainer, old, new, seed):
        """Posterior std of the policy gain old -> new: (within-head weight std, across-head std)."""
        states = actor_trainer.critic_observations[: actor_trainer.N0]
        mean = actor_trainer.predicted_head_gains(old, new, seed).mean(0)
        square = torch.zeros_like(mean)
        for _ in range(self.args.belief_gain_draws):
            for layer in self.layers:
                layer.set_draw()
            for sign in (1.0, -1.0):
                for layer in self.layers:
                    layer.write_shadow(torch.full((), sign, device=self.device))
                terms = actor_trainer.state_terms(states)
                gain = actor_trainer.head_draw_means(states, terms, *new, seed) - actor_trainer.head_draw_means(states, terms, *old, seed)
                square += (gain.mean(0) - mean).square()
        self.commit()
        return (square / (2 * self.args.belief_gain_draws)).mean().sqrt(), mean.std()

    def belief_report(self):
        report = {
            "belief/noise_std": self.noise_var.mean().sqrt(),
            "belief/curvature_scale": self.curvature_scale.mean(),
            "belief/evidence": self.evidence,
            "belief/rho": self.rho,
            "belief/predictive_std": self.predictive_var.sqrt(),
            "belief/draw_dev_rms": self.dev_rms,
            "belief/fresh_td_rms": self.fresh_td_ms.sqrt(),
            "belief/fitted_td_rms": self.fitted_td_ms.sqrt(),
            "belief/drift_ratio": self.drift,
            "belief/max_innovation_ratio": self.leverage[0],
            "belief/median_innovation_ratio": self.leverage[1],
            "belief/implicit_weight": self.leverage[2],
            "belief/min_step_scale": self.leverage[3],
        }
        for layer in self.layers:
            report[f"belief/effective_dim_{layer.name}"] = layer.effective_dim.mean()
            report[f"belief/relative_std_{layer.name}"] = layer.std.square().mean().sqrt() / layer.anchor.square().mean().sqrt()
            report[f"belief/prior_std_{layer.name}"] = layer.prior_var.mean().sqrt()
        return report

    # ---- targets ------------------------------------------------------------------------------------------
    def _target_heads(self, critic, next_obs, target_zs, physical):
        enc, dt, sd, zd = self.agent.fixed_encoder_target, torch.float16, self.s_dim, self.z_dim
        tzs = target_zs.to(dt)
        zsa1_base = F.linear(tzs, enc.zsa1.weight[:, :zd].to(dt), enc.zsa1.bias.to(dt))
        q0_s = torch.bmm(next_obs.to(dt).expand(self.heads, -1, -1), critic.q0_w[:, :sd, :].to(dt)) + critic.q0_b.to(dt)
        q1_zs = torch.bmm(tzs.expand(self.heads, -1, -1), critic.q1_w[:, 2 * zd :, :].to(dt)) + critic.q1_b.to(dt)
        return eval_heads_from_terms(enc, critic, physical, zsa1_base, q0_s, q1_zs, state_dim=sd, zs_dim=zd, dtype=dt)

    def _eval_target_chunk(self, next_obs_bf, target_zs_bf, alpha, beta, rew, term):
        """speed_v1's target on the heads' predictive means, plus each head's own-draw deviation at s'."""
        args, critic = self.args, self.agent.critic_target
        native = Beta(alpha, beta, validate_args=False).sample((args.next_policy_samples,)).clamp(1e-6, 1.0 - 1e-6)
        physical = 2.0 * native - 1.0
        q = self._target_heads(critic, next_obs_bf, target_zs_bf, physical)
        dev = torch.zeros_like(q[0])
        if self.critic_target_minus is not None:
            q_minus = self._target_heads(self.critic_target_minus, next_obs_bf, target_zs_bf, physical)
            dev = (0.5 * (q - q_minus)).mean(0)
            q = 0.5 * (q + q_minus)
        if critic.prior_coef:
            q = q + critic.prior_scale() * critic.prior(next_obs_bf.float().unsqueeze(0), physical)
        twin = q[..., :2]
        option, reversal = rank_option(twin)
        twin_min = twin.amin(-1)
        twin_gap = 0.5 * (twin[..., 0] - twin[..., 1]).abs().mean()
        sigma = q.std(-1)
        if args.target == "ens_pess":
            base = torch.lerp(twin_min, q.mean(-1) - self.pess_beta * sigma, self.pess_gate).mean(0)
        else:
            base = twin_min.mean(0)
        next_q = base + option if args.rank_credit else base
        clipped = next_q.clamp(self.min_target, self.max_target) if args.target_range else next_q
        bounded_base = base.clamp(self.min_target, self.max_target) if args.target_range else base
        discount = args.gamma * (1.0 - term)
        targets = (rew + discount * clipped[:, None]).squeeze(-1)
        option_after_clip = (discount * (clipped - bounded_base)[:, None]).mean()
        stats = torch.stack((
            (clipped != next_q).float().mean(), reversal.float().mean(), option.mean(), option_after_clip, sigma.mean(), twin_gap,
        ))
        return targets, discount * dev, stats

    def _refresh_body(self, *, refresh_policy, refresh_norm, need_features=None):
        """speed_v1's cache refresh with the belief's period update between the features and the targets."""
        if need_features is None:
            need_features = refresh_norm or (self._cached_enc_version != self.target_version)
        chunk = self.buffer.batch_size
        starts = range(0, self.buffer.size, chunk)
        for start in starts:
            rows = slice(start, start + chunk)
            if refresh_norm:
                obs, act, next_obs, rew, term = normalize_rows(
                    self.buffer.data[rows], self.buffer.fields, self.obs_means, self.obs_scales, self.reward_scales
                )
                oano_bf = torch.cat((obs.bfloat16(), act.bfloat16(), next_obs.bfloat16()), -1)
                self.cached_oano[rows].copy_(oano_bf)
                self.cached_sa_emb[rows, : self.sa_dim].copy_(oano_bf[:, : self.sa_dim])
                self.cached_rew[rows].copy_(rew)
                self.cached_term[rows].copy_(term)
                self.cached_prior[rows].copy_(self.agent.critic.prior(obs, act))
            else:
                oano_bf = self.cached_oano[rows]
                next_obs = oano_bf[:, self.sa_dim :].float() if refresh_policy else None
            if need_features:
                emb_bf, tzs_bf = self.cache_feature_fn(oano_bf)
                self.cached_sa_emb[rows, self.sa_dim :].copy_(emb_bf)
                self.cached_target_zs[rows].copy_(tzs_bf)
            if refresh_policy:
                alpha, beta = self.cache_policy_fn(next_obs)
                self.cached_alpha[rows].copy_(alpha)
                self.cached_beta[rows].copy_(beta)

        self.commit()
        if refresh_norm:
            self._set_basis()
        self._set_posterior()
        self._write_target_weights()

        stat_sum = torch.zeros(6, device=self.device)
        for start in starts:
            rows = slice(start, start + chunk)
            targets, dev, stats = self.target_chunk_fn(
                self.cached_oano[rows, self.sa_dim :], self.cached_target_zs[rows], self.cached_alpha[rows],
                self.cached_beta[rows], self.cached_rew[rows], self.cached_term[rows],
            )
            self.cached_targets[rows].copy_(targets)
            self.cached_dev[rows].copy_(dev)
            stat_sum.add_(stats)
        for dst, value in zip(
            (self.cached_clip_frac, self.cached_reversal, self.cached_option, self.cached_option_after_clip,
             self.cached_pess_sigma, self.cached_twin_gap),
            (stat_sum / len(starts)).unbind(0),
        ):
            dst.copy_(value)
        self.dev_rms.copy_(self.cached_dev[: self.buffer.size].square().mean().sqrt())
        self._write_shadow(1)
        if need_features:
            self._cached_enc_version = self.target_version
        self.cache_generation += 1

    @torch.no_grad()
    def hard_update(self, *, refresh_policy=False, refresh_norm=False):
        self.commit()
        for layer in self.layers:
            layer.target_mean.copy_(layer.anchor)
        for module in (self.agent.critic_target, self.critic_target_minus):
            if module is not None:
                module.td_ms.copy_(self.agent.critic.td_ms)
        self.agent.fixed_encoder_target.load_state_dict(self.agent.fixed_encoder.state_dict())
        self.encoder_opt.copy_master_to_module(self.agent.fixed_encoder)
        self.min_target.copy_(self.running_min)
        self.max_target.copy_(self.running_max)
        self.target_version += 1
        self.refresh_feature_cache(refresh_policy=refresh_policy, refresh_norm=refresh_norm)

    # ---- fit ----------------------------------------------------------------------------------------------
    def _crit_step_5k(self, step_off, *, log_metrics):
        c, K = self.agent.critic, self.heads
        u = torch.rand(256, device=self.device)
        _sample_block_tree_kernel[(256,)](
            self.buffer.eff_priority, self.block_sums, u, self.last_scalar, self.crit_idx,
            N_BLK=self.n_blocks, BLK_SZ=256,
        )
        _ens_critic_fwd_fused_kernel[(K, 16)](
            self.cached_sa_emb, self.crit_idx, self.cached_targets, self.cached_prior, c.td_ms,
            c.q0_w, c.q0_b, c.q1_w, c.q1_b, c.q2_w, c.q2_b, c.q3_w, c.q3_b,
            self.sa_s, self.p0_s, self.d0i_s, self.h0_s, self.in1_s,
            self.p1_s, self.h1_s, self.p2_s, self.h2_s,
            self.dpred_s, self.td_s, self.pred_s, self.tgt_s,
            1.0 / 256.0, float(self.args.min_priority), float(c.prior_coef),
            SA_DIM=self.sa_dim, SA_EMB_DIM=self.sa_emb_dim, BLOCK_B=16, NH=K, HAS_PRIOR=bool(c.prior_coef),
            **CRITIC_KERNEL_LAUNCH["crit_fwd"],
        )
        if self.args.belief_sample:
            _paired_residual_kernel[(4,)](
                self.crit_idx, self.pred_s, self.tgt_s, self.cached_dev, self.critic_opt.step_t, self.dpred_s, self.td_s,
                1.0 / 256.0, float(self.args.min_priority),
                STEP_OFF=step_off, NH=K, NHP=triton.next_power_of_2(K), BLOCK_B=64,
            )
        _critic_bwd_dx_fused_kernel[(K, 16)](
            c.q1_w, c.q2_w, c.q3_w,
            self.p0_s, self.d0i_s, self.h0_s, self.p1_s, self.h1_s, self.p2_s, self.h2_s, self.dpred_s,
            self.dp2_s, self.dp1_s, self.dp0_s, BLOCK_B=16, **CRITIC_KERNEL_LAUNCH["crit_bwd"],
        )
        ratio, weight, scale = self._belief_step((
            (self.sa_s.float().expand(K, -1, -1), self.dp0_s.float()),
            (self.in1_s.float(), self.dp1_s.float()),
            (self.h1_s.float(), self.dp2_s.float()),
            (self.h2_s.float(), self.dpred_s.float().unsqueeze(-1)),
        ))
        self._write_shadow(step_off + 1)
        _ens_update_priorities_kernel[(256 // PRIORITY_ROWS,)](
            self.crit_idx, self.td_s, self.tgt_s,
            self.raw_i32, self.eff_i32, self.buffer.recency_weight, self.block_sums,
            self.running_min, self.running_max, c.td_ms,
            float(self.args.min_priority), float(self.args.lap_alpha), 1.0 - float(self.args.td_rms_decay),
            B=256, NH=K, NHP=triton.next_power_of_2(K), ROWS=PRIORITY_ROWS, num_warps=PRIORITY_WARPS,
        )
        self._update_noise()
        if log_metrics:
            self.leverage.copy_(torch.stack((ratio.max(), ratio.median(), weight.mean(), scale.min())))
            self.log_crit_fn()

    @torch.no_grad()
    def capture(self):
        """The base capture's warmup runs real steps; it restores its own state, this restores the belief's."""
        state = [self.noise_ema, *(x for layer in self.layers for x in (layer.anchor, layer.delta, layer.curvature))]
        saved = [x.clone() for x in state]
        super().capture()
        for x, value in zip(state, saved):
            x.copy_(value)

    @torch.no_grad()
    def train_segment(self, num_steps, *, refresh_policy=True, refresh_norm=True):
        out = super().train_segment(num_steps, refresh_policy=refresh_policy, refresh_norm=refresh_norm)
        self.commit()
        self.fitted_td_ms.copy_(self._newest_td_ms())
        return out

    @torch.no_grad()
    def refresh_feature_cache(self, *, refresh_policy, refresh_norm=True):
        if refresh_norm and self.rollouts:
            # The last rollout's rows before (r2 (1 + d/N)) and after (r2 (1 - d/N)) being fitted.
            excess = torch.stack((self.fresh_td_ms - self.fitted_td_ms, 2.0 * self.window_predictive_var))
            self.drift.copy_(excess[0] / excess[1].clamp_min(1e-12))
            self.drift_ema.lerp_(excess, 0.1)
        super().refresh_feature_cache(refresh_policy=refresh_policy, refresh_norm=refresh_norm)
        if refresh_norm:
            self.rollouts += 1
            self.fresh_td_ms.copy_(self._newest_td_ms())


def main():
    args = _base_validate_args(tyro.cli(Args))
    if args.estimator != "pathwise_fisher":
        raise ValueError("qsd_belief_critic_v3 implements the pathwise_fisher estimator only")
    if args.ensemble_heads < 2:
        raise ValueError("ensemble_heads must be >= 2")
    if not (0 < args.trust_min_kl <= args.actor_kl_target <= args.trust_max_kl and args.trust_growth >= 1.0):
        raise ValueError("need 0 < trust_min_kl <= actor_kl_target <= trust_max_kl and trust_growth >= 1")
    if not args.critic_feature_cache or args.next_policy_samples != 2:
        raise ValueError("Rank option requires cached features and exactly two next-policy samples")
    if args.batch_size % args.fisher_chunks != 0 or args.fisher_chunks % 2:
        raise ValueError("batch_size must be divisible by an even fisher_chunks (2N rows split at chunk C/2)")
    if args.indexed and not (args.use_fused_c_rollout and args.env_id == "HalfCheetah-v4"):
        raise ValueError("qsd_fast_ens_v4's indexed behavior runs in the fused C rollout (HalfCheetah-v4 only)")

    if args.rollout_threads <= 0:
        args.rollout_threads = resolve_rollout_threads(args.num_envs)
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
        agent = FastEnsAgent(envs, args).to(device)
        buffer = RecencyLAPBuffer(args.history_span, args.batch_size, args.history_decay, agent.state_dim, agent.action_dim, device)
        trainer = (BeliefCritic if args.critic_belief else FastEnsCriticV1)(agent, buffer, args, device)
        actor_trainer = FastEnsActorV1(agent, args, device)
        pess_sigma_index = trainer.metric_names.index("pess_sigma")
        trust = HindsightTrust(args)
        predicted_gain_std = {}
        policy_statistics = graph_compile(agent.policy) if args.compile else agent.policy
        diagnostic_generator = torch.Generator(device=device).manual_seed(args.seed + 7919)

        gae_fn = make_gae_fn(args)
        obs_shape = envs.single_observation_space.shape
        d = agent.action_dim
        low, high = (value.cpu().numpy() for value in (agent.action_low, agent.action_high))
        host_actor = FastZsHostActor(
            agent.actor, agent.actor_encoder, args.num_envs, low, high,
            beta_head=args.beta_head, seed=args.seed, num_threads=args.host_actor_threads,
        )
        resources.callback(host_actor.close)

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

        # Bind 16-core zero-Python fused C rollout for HalfCheetah-v4 after staggered warmup!
        # The index head's output weight starts at zero, so the warmup's base-actor host draws are the
        # indexed policy's exactly. From here every env acts with its own sphere z, redrawn at each reset in C.
        if args.indexed:
            if not hasattr(envs, "_models"):
                raise ValueError("the indexed fused rollout needs the native MuJoCo vector env")
            fused_rollout = FusedCheetahRolloutIndexed(
                envs, agent.actor, agent.actor_encoder, obs_norm, rew_norm, transfer,
                next_obs_np, suppress, low, high,
                beta_head=args.beta_head, seed=args.seed + 9973, num_threads=args.rollout_threads,
                heads=args.ensemble_heads, index_width=args.index_width, z_seed=args.seed + 31,
            )
            resources.callback(fused_rollout.close)
        else:  # ens_v3's engine (the base stem/trunk/head; the actor's index head is never read)
            fused_rollout = None
            if args.use_fused_c_rollout and args.env_id == "HalfCheetah-v4" and hasattr(envs, "_models"):
                fused_rollout = FusedCheetahRollout(
                    envs, agent.actor, agent.actor_encoder, obs_norm, rew_norm, transfer,
                    next_obs_np, suppress, low, high,
                    beta_head=args.beta_head, seed=args.seed + 9973, num_threads=args.rollout_threads,
                )
                resources.callback(fused_rollout.close)

        previous_gain_std = {}
        interval_start, interval_step = time.perf_counter(), global_step
        steps_per_round = args.critic_updates_per_rollout // args.num_rounds

        @torch.no_grad()
        def trust_record(rnd, b_obs, b_critic_obs, batch):
            """Keep the accepted last-round move's old/half/new laws (lerp of rollback -> current weights, exact
            restore) plus G_hat and the seed of the step-time paired-gain draws. No host sync."""
            policy_obs = b_critic_obs if rnd else b_obs
            current = tuple(p.detach().clone() for p in actor_trainer.parameters)
            points = []
            for weight in (0.0, 0.5, 1.0):
                for parameter, base, moved in zip(actor_trainer.parameters, actor_trainer.rollback_weights, current):
                    parameter.copy_(torch.lerp(base, moved, weight))
                points.append(tuple(x.clone() for x in policy_statistics(policy_obs)))
            for parameter, moved in zip(actor_trainer.parameters, current):
                parameter.copy_(moved)
            seed = args.seed + 1700003 + 1009 * (actor_trainer.burst_number - 1)  # train_rollout's last draw seed
            trust.record(
                batch.fields["raw_observations"].flatten(0, 1).clone(),
                batch.fields["env_ids"].flatten(0, 1).clone(),
                *points,
                actor_trainer.last_report.get("estimated_q_gain", math.nan),
                seed,
                actor_trainer.predicted_head_gains(points[0], points[2], seed),
                actor_trainer.last_report.get("joint_kl", math.nan),
            )
            if args.critic_belief:
                within, across = trainer.gain_std(actor_trainer, points[0], points[2], seed)
                predicted_gain_std.update(within=within, across=across)

        for iteration in range(1, args.num_iterations + 1):
            if stopping["signal"] is not None:
                break
            if fused_rollout is not None:
                with timer.span("rollout", use_cuda=False):
                    fused_rollout.refresh_weights()
                with timer.span("env", use_cuda=False):
                    n_eps, ep_steps, ep_envs, ep_rets, ep_lens = fused_rollout.run(args.num_steps)
                base_step = global_step
                global_step += args.num_steps * args.num_envs
                for k in range(n_eps):
                    ep_gstep = base_step + (int(ep_steps[k]) + 1) * args.num_envs
                    val = float(ep_rets[k])
                    writer.add_scalar("charts/episodic_return", val, ep_gstep)
                    writer.add_scalar("charts/episodic_length", float(ep_lens[k]), ep_gstep)
                    print(f"global_step={ep_gstep}, episodic_return={val}")
            else:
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
                b_values, next_values = fast_diagnostic_values_ens(
                    agent, actor_trainer.q_diag_fn, actor_trainer.diag_chunk, b_obs, b_critic_obs,
                    batch.transition_observations.flatten(0, 1), b_critic_next_obs,
                    batch.terminations, batch.truncations,
                    baseline_samples=args.baseline_samples, dtype=actor_trainer.q_dtype,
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

            with torch.no_grad():  # behavior (per-env z) vs the mean head at the same, pre-update weights
                behavior_kl_from_mean = exact_beta_kl_dimensions(b_alpha, b_beta, *policy_statistics(b_obs)).sum(-1).mean()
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
                    last_round = rnd == args.num_rounds - 1
                    if last_round:
                        trust.update(actor_trainer, trainer, seg_metrics[pess_sigma_index])
                        if args.target == "ens_pess":
                            pess_beta, pess_gate = trust.pessimism()
                            trainer.pess_beta.fill_(pess_beta)
                            trainer.pess_gate.fill_(pess_gate)
                    if actor_ready:
                        actor_trainer.c_cal = trust.c_cal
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
                        if last_round and acc:
                            trust_record(rnd, b_obs, b_critic_obs, batch)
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
                latent = agent.encoder.zs(selection.bfloat16()).float()
                fixed_latent = agent.fixed_encoder.zs(selection)
                actor_latent = agent.actor_encoder.zs(selection)
                centered = latent - latent.mean(0)
                gram = centered.T @ centered / max(1, latent.shape[0] - 1)
                latent_rank = gram.trace().square() / gram.square().sum().clamp_min(1e-12)
                eff_p = buffer.eff_priority[: buffer.size]
                priority_ess = eff_p.sum().square() / eff_p.square().sum().clamp_min(1e-12)
                index_z = sample_centered_gaussian_z(
                    (selection.shape[0],), args.ensemble_heads, device=device, generator=diagnostic_generator
                )
                index_alpha, index_beta = agent.policy(selection, None, index_z)
                mean_alpha, mean_beta = policy_statistics(selection)
                index_shift = (physical_mean_action(index_alpha, index_beta) - physical_mean_action(mean_alpha, mean_beta)).abs().mean()
                logged = gather_metrics({
                    "policy/index_mean_shift": index_shift,
                    "policy/behavior_kl_from_mean": behavior_kl_from_mean,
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
                    **(trainer.belief_report() if args.critic_belief else {}),
                    **{f"belief/next_gain_std_{name}": value for name, value in predicted_gain_std.items()},
                })
            for name, value in logged.items():
                if name != "losses/explained_variance" and not np.isfinite(value):
                    raise FloatingPointError(f"nonfinite metric {name}")
                writer.add_scalar(name, value, global_step)
            writer.add_scalar("trust/eps", args.actor_kl_target, global_step)
            writer.add_scalar("trust/zs_distill_budget", args.zs_distill_budget, global_step)
            for name, value in trust.report.items():
                if math.isfinite(value):
                    writer.add_scalar(name, value, global_step)
            if trust.report and previous_gain_std:
                within, across = previous_gain_std["within"], previous_gain_std["across"]
                error = trust.report["trust/g_real"] - trust.report["trust/g_hat"]
                writer.add_scalar("belief/gain_std_within", within, global_step)
                writer.add_scalar("belief/gain_std_across", across, global_step)
                writer.add_scalar("belief/gain_error", error, global_step)
                spread = math.hypot(within, across)  # one head's gain; the mean of K independent heads has 1/sqrt(K)
                writer.add_scalar("belief/gain_z_head", error / spread, global_step)
                writer.add_scalar("belief/gain_z_mean", error / (spread / math.sqrt(args.ensemble_heads)), global_step)
            previous_gain_std = {name: logged[f"belief/next_gain_std_{name}"] for name in predicted_gain_std}
            trust.report = {}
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

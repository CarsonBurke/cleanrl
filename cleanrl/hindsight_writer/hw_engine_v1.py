"""Engine pieces of qsd_fast_ens_speed_v1, copied for the hindsight writer (no indexed heads, no trust adaptation).

Verbatim copies: the packed K-head critic, its Triton forward / backward / Adam / priority kernels, the target
refresh, the encoder kernels and the fp64 Beta KL kernel. Trimmed: the actor keeps only the zs-distill switch, the
KL line search and the Fisher basis. Its update direction is supplied from outside (hw_core_v1).
TD7 components retain the Scott Fujimoto MIT notice in the root LICENSE."""
import copy
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl
from torch.distributions import Beta
from triton.language.extra import libdevice

from cleanrl.ppo_continuous_action_q_sale_matched_actor_precision_v46 import (
    Agent as BaseAgent,
    avg_l1_norm,
    beta_shapes,
    flat_actor,
    lap_huber,
    normalize_rows,
    split_actor,
)
from cleanrl.ppo_continuous_action_q_sale_stream_v1 import PacedGraph
from cleanrl.q_sale_hist.ppo_continuous_action_q_sale_hist_v1 import RecencyLAPBuffer
from cleanrl.shared.graph_step import capture_steps
from cleanrl.shared.q_sale_fast_actor import _logit_metric
from cleanrl.shared.rollout_graph import graph_compile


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



def rank_option(q: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Two draws x batch x two twins. E[max Q] - max E[Q] for the two actions."""
    gaps = q[0] - q[1]
    left, right = gaps.unbind(-1)
    reversal = ((left > 0) & (right < 0)) | ((left < 0) & (right > 0))
    # The posterior-mean winner loses under one hypothesis by the smaller gap.
    regret = torch.minimum(left.abs(), right.abs())
    return torch.where(reversal, 0.5 * regret, 0.0), reversal



class PackedEnsembleCritic(nn.Module):
    """K TD7 heads packed [K, in, out], so the twin kernels address head k by grid row.

    Heads 0 and 1 copy the twin; heads >= 2 and the frozen prior come from qsd_opt_v2's RNG
    stream (seed + 100043) in its order, so the init equals qsd_opt_v2's EnsembleCritic."""

    def __init__(self, twin: PackedTwinCritic, state_dim, action_dim, zs_dim, hdim, heads, prior_coef, prior_width, seed):
        super().__init__()
        if heads < 2:
            raise ValueError("ensemble_heads must be >= 2 (heads 0 and 1 are the twin)")
        self.heads, self.prior_coef = int(heads), float(prior_coef)
        with torch.random.fork_rng(devices=[]), torch.no_grad():
            torch.random.default_generator.manual_seed(seed + 100043)
            extra = [
                (nn.Linear(state_dim + action_dim, hdim), nn.Linear(2 * zs_dim + hdim, hdim), nn.Linear(hdim, hdim), nn.Linear(hdim, 1))
                for _ in range(heads - 2)
            ]

            def stack(twin_param, index, fn):
                rows = [twin_param.detach()[:heads]] + [fn(layer[index]).unsqueeze(0).to(twin_param) for layer in extra]
                return nn.Parameter(torch.cat(rows).contiguous())

            for i, name in enumerate(("q0", "q1", "q2", "q3")):
                setattr(self, f"{name}_w", stack(getattr(twin, f"{name}_w"), i, lambda layer: layer.weight.T))
                setattr(self, f"{name}_b", stack(getattr(twin, f"{name}_b"), i, lambda layer: layer.bias.unsqueeze(0)))
            device = self.q0_w.device
            width = prior_width
            self.register_buffer("prior_s", (torch.randn(width, state_dim) / math.sqrt(state_dim)).to(device))
            self.register_buffer("prior_a", (torch.randn(width, action_dim) / math.sqrt(action_dim)).to(device))
            self.register_buffer("prior_ms", (torch.randn(width, state_dim) / math.sqrt(state_dim)).to(device))
            self.register_buffer("prior_ma", (torch.randn(width, action_dim) / math.sqrt(action_dim)).to(device))
            readout = torch.randn(heads, width)
            readout -= readout.mean(0)  # sum_k p_k = 0 for every (s, a)
            self.register_buffer("prior_readout", readout.to(device))
            probe = self.prior(torch.randn(4096, state_dim).to(device), (2 * torch.rand(4096, action_dim) - 1).to(device))
            self.prior_readout /= probe.square().mean().sqrt().clamp_min(1e-12)
        self.register_buffer("td_ms", torch.zeros((), device=device))

    def prior(self, state, action):
        """Unit-RMS frozen zero-sum p_k(s, a) on shared (broadcastable) inputs: (..., K)."""
        mixed = (state @ self.prior_s.T + action @ self.prior_a.T) * 2**-0.5 + (state @ self.prior_ms.T) * (action @ self.prior_ma.T)
        p = torch.tanh(mixed) @ self.prior_readout.T
        return p - p.mean(-1, keepdim=True)  # exact zero sum despite readout rounding

    def prior_scale(self):
        return self.prior_coef * self.td_ms.sqrt()

    def forward(self, state, action, zsa, zs):
        """Plain fp32 reference: (N, K) including the prior."""
        k = self.heads
        sa = torch.cat((state, action), -1).expand(k, -1, -1)
        emb = torch.cat((zsa, zs), -1).expand(k, -1, -1)
        h0 = avg_l1_norm(torch.baddbmm(self.q0_b, sa, self.q0_w))
        h1 = F.elu(torch.baddbmm(self.q1_b, torch.cat((h0, emb), -1), self.q1_w))
        h2 = F.elu(torch.baddbmm(self.q2_b, h1, self.q2_w))
        q = torch.baddbmm(self.q3_b, h2, self.q3_w).squeeze(-1).T
        if self.prior_coef:
            q = q + self.prior_scale() * self.prior(state, action)
        return q


class HWAgent(BaseAgent):
    """v46's agent with the critic packed and widened to K independently initialised heads (plain ZsActor)."""

    def __init__(self, envs, args):
        super().__init__(envs, args)
        self.critic = PackedEnsembleCritic(
            PackedTwinCritic(self.critic), self.state_dim, self.action_dim, args.zs_dim, args.hidden_dim,
            args.ensemble_heads, args.prior_coef, args.prior_width, args.seed,
        )
        self.critic_target = copy.deepcopy(self.critic).requires_grad_(False)


def precompute_ensemble_state_terms(encoder, critic, states: torch.Tensor, *, dtype: torch.dtype):
    """State-only projections for all K heads: zs, zsa1 base [N, h], q0_s / q1_zs [K, N, h]."""
    heads, state_dim = critic.q0_w.shape[0], states.shape[-1]
    zs_dim = encoder.zs3.out_features
    with torch.no_grad():
        s_dt = states.to(dtype)
        with torch.autocast("cuda", dtype=dtype, enabled=(dtype != torch.float32)):
            zs = encoder.zs(states).to(dtype)
        zsa1_base = F.linear(zs, encoder.zsa1.weight[:, :zs_dim].to(dtype), encoder.zsa1.bias.to(dtype))
        q0_s = torch.bmm(s_dt.unsqueeze(0).expand(heads, -1, -1), critic.q0_w[:, :state_dim, :].to(dtype)) + critic.q0_b.to(dtype)
        q1_zs = torch.bmm(zs.unsqueeze(0).expand(heads, -1, -1), critic.q1_w[:, 2 * zs_dim :, :].to(dtype)) + critic.q1_b.to(dtype)
    return zs, zsa1_base, q0_s, q1_zs


def eval_heads_from_terms(
    encoder,
    critic,
    actions_k: torch.Tensor,
    zsa1_base: torch.Tensor,
    q0_s: torch.Tensor,
    q1_zs: torch.Tensor,
    *,
    state_dim: int,
    zs_dim: int,
    dtype: torch.dtype,
) -> torch.Tensor:
    """All K heads [D, N, K] at D action draws (no prior), as one bmm chain over the head axis."""
    D, N, d = actions_k.shape
    H = q0_s.shape[0]
    a_dt = actions_k.to(dtype)
    zsa1_w_a = encoder.zsa1.weight[:, zs_dim:].to(dtype)
    hz1 = F.elu(zsa1_base.unsqueeze(0) + F.linear(a_dt, zsa1_w_a)).reshape(D * N, -1)
    hz2 = F.elu(F.linear(hz1, encoder.zsa2.weight.to(dtype), encoder.zsa2.bias.to(dtype)))
    zsa = F.linear(hz2, encoder.zsa3.weight.to(dtype), encoder.zsa3.bias.to(dtype))  # [D*N, zs_dim]

    aH = a_dt.reshape(D * N, d).unsqueeze(0).expand(H, -1, -1)
    h0_a = torch.bmm(aH, critic.q0_w[:, state_dim:, :].to(dtype)).view(H, D, N, -1)
    h0_f = (q0_s.unsqueeze(1) + h0_a).reshape(H, D * N, -1).float()
    h0 = (h0_f / h0_f.abs().mean(-1, keepdim=True).clamp_min(1e-8)).to(dtype)
    q1_w = critic.q1_w
    h1_part = (
        torch.bmm(h0, q1_w[:, :zs_dim, :].to(dtype))
        + torch.bmm(zsa.unsqueeze(0).expand(H, -1, -1), q1_w[:, zs_dim : 2 * zs_dim, :].to(dtype))
    ).view(H, D, N, -1)
    h1 = F.elu(q1_zs.unsqueeze(1) + h1_part).reshape(H, D * N, -1)
    h2 = F.elu(torch.bmm(h1, critic.q2_w.to(dtype)) + critic.q2_b.to(dtype))
    # fp32 readout: an fp16 Q has ULP 1 at |Q| >= 1024, which erases paired per-head gains.
    # speed_v1: a fused fp32 multiply-sum instead of v7's bmm on a materialized fp32 copy of h2 (an fp32
    # gemv); the same fp32 dot product up to summation order.
    out = ((h2.float() * critic.q3_w.float().transpose(1, 2)).sum(-1, keepdim=True) + critic.q3_b.float()).squeeze(-1)
    return out.view(H, D, N).permute(1, 2, 0)


@triton.jit
def _add_step_kernel(step_ptr, delta: tl.constexpr):
    tl.store(step_ptr, tl.load(step_ptr) + delta)


@triton.jit
def _recompute_block_sums_kernel(eff_ptr, bsum_ptr, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    tl.store(bsum_ptr + pid, tl.sum(tl.load(eff_ptr + offs), axis=0))


@triton.jit
def _sample_block_tree_kernel(
    eff_ptr,
    bsum_ptr,
    u_ptr,
    last_ptr,
    out_idx_ptr,
    N_BLK: tl.constexpr,
    BLK_SZ: tl.constexpr,
):
    pid = tl.program_id(0)
    u = tl.load(u_ptr + pid)
    last = tl.load(last_ptr)
    offs = tl.arange(0, N_BLK)
    bsums = tl.load(bsum_ptr + offs)
    total = tl.sum(bsums, axis=0)
    target = u * total
    cum_b = tl.cumsum(bsums, axis=0)
    blk = tl.minimum(tl.sum((cum_b <= target).to(tl.int32), axis=0), (last // BLK_SZ).to(tl.int32))
    prev = tl.sum(tl.where(offs < blk, bsums, 0.0), axis=0)
    rem = target - prev
    in_offs = tl.arange(0, BLK_SZ)
    vals = tl.load(eff_ptr + blk * BLK_SZ + in_offs)
    in_idx = tl.minimum(tl.sum((tl.cumsum(vals, axis=0) <= rem).to(tl.int32), axis=0), BLK_SZ - 1)
    idx = tl.minimum(blk.to(tl.int64) * BLK_SZ + in_idx.to(tl.int64), last)
    tl.store(out_idx_ptr + pid, idx)



@triton.jit
def _enc_zsa_fwd_fused_kernel(
    zain_ptr,
    zsnext_ptr,
    zsa1w_ptr,
    zsa1b_ptr,
    zsa2w_ptr,
    zsa2b_ptr,
    zsa3w_ptr,
    zsa3b_ptr,
    zp1_out_ptr,
    zh1_out_ptr,
    zp2_out_ptr,
    zh2_out_ptr,
    dpred_out_ptr,
    loss_acc_ptr,
    LOG_LOSS: tl.constexpr,
    A_DIM: tl.constexpr,
    ZSA_IN_DIM: tl.constexpr,
    BLOCK_B: tl.constexpr,
):
    blk = tl.program_id(0)
    rb = blk * BLOCK_B + tl.arange(0, BLOCK_B)
    r256 = tl.arange(0, 256)
    r64 = tl.arange(0, 64)
    r16 = tl.arange(0, 16)
    base256 = rb[:, None] * 256 + r256[None, :]

    b1 = tl.load(zsa1b_ptr + r256).to(tl.float32)
    p1 = b1[None, :] + tl.zeros((BLOCK_B, 256), dtype=tl.float32)
    for k in tl.static_range(0, 4):
        ko = k * 64
        xk = tl.load(zain_ptr + rb[:, None] * ZSA_IN_DIM + (ko + r64[None, :]))
        wk_t = tl.load(zsa1w_ptr + r256[None, :] * ZSA_IN_DIM + (ko + r64[:, None]))
        p1 += tl.dot(xk, wk_t)
    x_tail = tl.load(zain_ptr + rb[:, None] * ZSA_IN_DIM + (256 + r16[None, :]), mask=r16[None, :] < A_DIM, other=0.0)
    w_tail_t = tl.load(zsa1w_ptr + r256[None, :] * ZSA_IN_DIM + (256 + r16[:, None]), mask=r16[:, None] < A_DIM, other=0.0)
    p1 += tl.dot(x_tail, w_tail_t)

    h1 = tl.where(p1 > 0.0, p1, tl.exp(p1) - 1.0).to(tl.bfloat16)
    tl.store(zp1_out_ptr + base256, p1.to(tl.bfloat16))
    tl.store(zh1_out_ptr + base256, h1)
    tl.debug_barrier()

    b2 = tl.load(zsa2b_ptr + r256).to(tl.float32)
    p2 = b2[None, :] + tl.zeros((BLOCK_B, 256), dtype=tl.float32)
    for k in tl.static_range(0, 4):
        ko = k * 64
        hk = tl.load(zh1_out_ptr + rb[:, None] * 256 + (ko + r64[None, :]))
        wk_t = tl.load(zsa2w_ptr + r256[None, :] * 256 + (ko + r64[:, None]))
        p2 += tl.dot(hk, wk_t)
    h2 = tl.where(p2 > 0.0, p2, tl.exp(p2) - 1.0).to(tl.bfloat16)
    tl.store(zp2_out_ptr + base256, p2.to(tl.bfloat16))
    tl.store(zh2_out_ptr + base256, h2)
    tl.debug_barrier()

    b3 = tl.load(zsa3b_ptr + r256).to(tl.float32)
    pred = b3[None, :] + tl.zeros((BLOCK_B, 256), dtype=tl.float32)
    for k in tl.static_range(0, 4):
        ko = k * 64
        hk = tl.load(zh2_out_ptr + rb[:, None] * 256 + (ko + r64[None, :]))
        wk_t = tl.load(zsa3w_ptr + r256[None, :] * 256 + (ko + r64[:, None]))
        pred += tl.dot(hk, wk_t)

    tgt = tl.load(zsnext_ptr + base256)
    diff = pred - tgt
    dpred = (diff * (2.0 / 65536.0)).to(tl.bfloat16)
    tl.store(dpred_out_ptr + base256, dpred)
    if LOG_LOSS:
        tl.atomic_add(loss_acc_ptr, tl.sum(diff * diff) * (1.0 / 65536.0))



@triton.jit
def _critic_bwd_dx_fused_kernel(
    q1w_ptr,
    q2w_ptr,
    q3w_ptr,
    p0_ptr,
    d0inv_ptr,
    h0_ptr,
    p1_ptr,
    h1_ptr,
    p2_ptr,
    h2_ptr,
    dpred_ptr,
    dp2_out_ptr,
    dp1_out_ptr,
    dp0_out_ptr,
    BLOCK_B: tl.constexpr,
):
    twin = tl.program_id(0)
    blk = tl.program_id(1)
    rb = blk * BLOCK_B + tl.arange(0, BLOCK_B)
    r256 = tl.arange(0, 256)
    r64 = tl.arange(0, 64)
    base256 = twin * (256 * 256) + rb[:, None] * 256 + r256[None, :]

    dpred = tl.load(dpred_ptr + twin * 256 + rb).to(tl.float32)
    q3w = tl.load(q3w_ptr + twin * 256 + r256).to(tl.float32)
    dh2 = dpred[:, None] * q3w[None, :]
    p2 = tl.load(p2_ptr + base256).to(tl.float32)
    h2 = tl.load(h2_ptr + base256).to(tl.float32)
    dp2 = (dh2 * tl.where(p2 > 0.0, 1.0, h2 + 1.0)).to(tl.bfloat16)
    tl.store(dp2_out_ptr + base256, dp2)
    tl.debug_barrier()

    dh1 = tl.zeros((BLOCK_B, 256), dtype=tl.float32)
    q2_twin = q2w_ptr + twin * (256 * 256)
    for k in tl.range(0, 4):
        ko = k * 64
        dp2_k = tl.load(dp2_out_ptr + twin * (256 * 256) + rb[:, None] * 256 + (ko + r64[None, :]))
        w_t = tl.load(q2_twin + r256[None, :] * 256 + (ko + r64[:, None]))
        dh1 += tl.dot(dp2_k, w_t)
    p1 = tl.load(p1_ptr + base256).to(tl.float32)
    h1 = tl.load(h1_ptr + base256).to(tl.float32)
    dp1 = (dh1 * tl.where(p1 > 0.0, 1.0, h1 + 1.0)).to(tl.bfloat16)
    tl.store(dp1_out_ptr + base256, dp1)
    tl.debug_barrier()

    dh0 = tl.zeros((BLOCK_B, 256), dtype=tl.float32)
    q1_twin = q1w_ptr + twin * (768 * 256)
    for k in tl.range(0, 4):
        ko = k * 64
        dp1_k = tl.load(dp1_out_ptr + twin * (256 * 256) + rb[:, None] * 256 + (ko + r64[None, :]))
        w_t = tl.load(q1_twin + r256[None, :] * 256 + (ko + r64[:, None]))
        dh0 += tl.dot(dp1_k, w_t)

    p0 = tl.load(p0_ptr + base256)
    h0 = tl.load(h0_ptr + base256).to(tl.float32)
    d0inv = tl.load(d0inv_ptr + twin * 256 + rb)
    dot_gh = tl.sum(dh0 * h0, axis=1) * (1.0 / 256.0)
    sgn = tl.where(p0 > 0.0, 1.0, tl.where(p0 < 0.0, -1.0, 0.0))
    dp0 = ((dh0 - sgn * dot_gh[:, None]) * d0inv[:, None]).to(tl.bfloat16)
    tl.store(dp0_out_ptr + base256, dp0)


@triton.jit
def _enc_zs_fwd_fused_kernel(
    oano_ptr,
    seg_idx_ptr,
    cursor_ptr,
    zs1w_ptr,
    zs1b_ptr,
    zs2w_ptr,
    zs2b_ptr,
    zs3w_ptr,
    zs3b_ptr,
    obs_out_ptr,
    p1_out_ptr,
    h1_out_ptr,
    p2_out_ptr,
    h2_out_ptr,
    p3_out_ptr,
    dinv_out_ptr,
    zso_out_ptr,
    zain_out_ptr,
    zsnext_out_ptr,
    STEP_OFF: tl.constexpr,
    S_DIM: tl.constexpr,
    A_DIM: tl.constexpr,
    OANO_DIM: tl.constexpr,
    ZSA_IN_DIM: tl.constexpr,
    BLOCK_B: tl.constexpr,
):
    pid = tl.program_id(0)
    is_next = pid >= 16
    blk = pid - 16 if is_next else pid
    rb = blk * BLOCK_B + tl.arange(0, BLOCK_B)
    step_idx = tl.load(cursor_ptr) + STEP_OFF
    idx = tl.load(seg_idx_ptr + step_idx * 256 + rb)
    r256 = tl.arange(0, 256)
    r32 = tl.arange(0, 32)
    r64 = tl.arange(0, 64)

    in_col_off = (S_DIM + A_DIM) if is_next else 0
    x_mask = r32[None, :] < S_DIM
    x = tl.load(oano_ptr + idx[:, None] * OANO_DIM + (in_col_off + r32[None, :]), mask=x_mask, other=0.0)
    if not is_next:
        tl.store(obs_out_ptr + rb[:, None] * S_DIM + r32[None, :], x, mask=x_mask)

    w1_t = tl.load(zs1w_ptr + r256[None, :] * S_DIM + r32[:, None], mask=r32[:, None] < S_DIM, other=0.0)
    b1 = tl.load(zs1b_ptr + r256).to(tl.float32)
    p1 = tl.dot(x, w1_t) + b1[None, :]
    h1 = tl.where(p1 > 0.0, p1, tl.exp(p1) - 1.0).to(tl.bfloat16)

    row512 = pid * BLOCK_B + tl.arange(0, BLOCK_B)
    base512 = row512[:, None] * 256 + r256[None, :]
    tl.store(h1_out_ptr + base512, h1)
    if not is_next:
        tl.store(p1_out_ptr + rb[:, None] * 256 + r256[None, :], p1.to(tl.bfloat16))
    tl.debug_barrier()

    b2 = tl.load(zs2b_ptr + r256).to(tl.float32)
    p2 = b2[None, :] + tl.zeros((BLOCK_B, 256), dtype=tl.float32)
    for k in tl.range(0, 4):
        ko = k * 64
        hk = tl.load(h1_out_ptr + row512[:, None] * 256 + (ko + r64[None, :]))
        wk_t = tl.load(zs2w_ptr + r256[None, :] * 256 + (ko + r64[:, None]))
        p2 += tl.dot(hk, wk_t)
    h2 = tl.where(p2 > 0.0, p2, tl.exp(p2) - 1.0).to(tl.bfloat16)
    tl.store(h2_out_ptr + base512, h2)
    if not is_next:
        tl.store(p2_out_ptr + rb[:, None] * 256 + r256[None, :], p2.to(tl.bfloat16))
    tl.debug_barrier()

    b3 = tl.load(zs3b_ptr + r256).to(tl.float32)
    p3 = b3[None, :] + tl.zeros((BLOCK_B, 256), dtype=tl.float32)
    for k in tl.range(0, 4):
        ko = k * 64
        hk = tl.load(h2_out_ptr + row512[:, None] * 256 + (ko + r64[None, :]))
        wk_t = tl.load(zs3w_ptr + r256[None, :] * 256 + (ko + r64[:, None]))
        p3 += tl.dot(hk, wk_t)
    d = tl.maximum(tl.sum(tl.abs(p3), axis=1) * (1.0 / 256.0), 1e-8)
    dinv = 1.0 / d
    zs_f = p3 * dinv[:, None]

    if is_next:
        tl.store(zsnext_out_ptr + rb[:, None] * 256 + r256[None, :], zs_f)
    else:
        zs_bf = zs_f.to(tl.bfloat16)
        tl.store(p3_out_ptr + rb[:, None] * 256 + r256[None, :], p3)
        tl.store(dinv_out_ptr + rb, dinv)
        tl.store(zso_out_ptr + rb[:, None] * 256 + r256[None, :], zs_bf)
        tl.store(zain_out_ptr + rb[:, None] * ZSA_IN_DIM + r256[None, :], zs_bf)
        r8 = tl.arange(0, 8)
        amask = r8[None, :] < A_DIM
        act = tl.load(oano_ptr + idx[:, None] * OANO_DIM + (S_DIM + r8[None, :]), mask=amask, other=0.0)
        tl.store(zain_out_ptr + rb[:, None] * ZSA_IN_DIM + (256 + r8[None, :]), act, mask=amask)


@triton.jit
def _enc_bwd_dx_fused_kernel(
    zsa3w_ptr,
    zsa2w_ptr,
    zsa1w_ptr,
    zs3w_ptr,
    zs2w_ptr,
    zp2_ptr,
    zh2_ptr,
    zp1_ptr,
    zh1_ptr,
    p3_ptr,
    dinv_ptr,
    zso_ptr,
    p2_ptr,
    h2_ptr,
    p1_ptr,
    h1_ptr,
    dpred_ptr,
    dzp2_out_ptr,
    dzp1_out_ptr,
    dp3_out_ptr,
    dp2_out_ptr,
    dp1_out_ptr,
    ZSA_IN_DIM: tl.constexpr,
    BLOCK_B: tl.constexpr,
):
    blk = tl.program_id(0)
    rb = blk * BLOCK_B + tl.arange(0, BLOCK_B)
    r256 = tl.arange(0, 256)
    r64 = tl.arange(0, 64)
    base256 = rb[:, None] * 256 + r256[None, :]

    dzh2 = tl.zeros((BLOCK_B, 256), dtype=tl.float32)
    for k in tl.range(0, 4):
        ko = k * 64
        dk = tl.load(dpred_ptr + rb[:, None] * 256 + (ko + r64[None, :]))
        wk = tl.load(zsa3w_ptr + (ko + r64[:, None]) * 256 + r256[None, :])
        dzh2 += tl.dot(dk, wk)
    zp2 = tl.load(zp2_ptr + base256).to(tl.float32)
    zh2 = tl.load(zh2_ptr + base256).to(tl.float32)
    dzp2 = (dzh2 * tl.where(zp2 > 0.0, 1.0, zh2 + 1.0)).to(tl.bfloat16)
    tl.store(dzp2_out_ptr + base256, dzp2)
    tl.debug_barrier()

    dzh1 = tl.zeros((BLOCK_B, 256), dtype=tl.float32)
    for k in tl.range(0, 4):
        ko = k * 64
        dk = tl.load(dzp2_out_ptr + rb[:, None] * 256 + (ko + r64[None, :]))
        wk = tl.load(zsa2w_ptr + (ko + r64[:, None]) * 256 + r256[None, :])
        dzh1 += tl.dot(dk, wk)
    zp1 = tl.load(zp1_ptr + base256).to(tl.float32)
    zh1 = tl.load(zh1_ptr + base256).to(tl.float32)
    dzp1 = (dzh1 * tl.where(zp1 > 0.0, 1.0, zh1 + 1.0)).to(tl.bfloat16)
    tl.store(dzp1_out_ptr + base256, dzp1)
    tl.debug_barrier()

    dzs = tl.zeros((BLOCK_B, 256), dtype=tl.float32)
    for k in tl.range(0, 4):
        ko = k * 64
        dk = tl.load(dzp1_out_ptr + rb[:, None] * 256 + (ko + r64[None, :]))
        wk = tl.load(zsa1w_ptr + (ko + r64[:, None]) * ZSA_IN_DIM + r256[None, :])
        dzs += tl.dot(dk, wk)

    p3 = tl.load(p3_ptr + base256)
    zso = tl.load(zso_ptr + base256).to(tl.float32)
    dinv = tl.load(dinv_ptr + rb)
    dot_gz = tl.sum(dzs * zso, axis=1) * (1.0 / 256.0)
    sgn = tl.where(p3 > 0.0, 1.0, tl.where(p3 < 0.0, -1.0, 0.0))
    dp3 = ((dzs - sgn * dot_gz[:, None]) * dinv[:, None]).to(tl.bfloat16)
    tl.store(dp3_out_ptr + base256, dp3)
    tl.debug_barrier()

    dh2 = tl.zeros((BLOCK_B, 256), dtype=tl.float32)
    for k in tl.range(0, 4):
        ko = k * 64
        dk = tl.load(dp3_out_ptr + rb[:, None] * 256 + (ko + r64[None, :]))
        wk = tl.load(zs3w_ptr + (ko + r64[:, None]) * 256 + r256[None, :])
        dh2 += tl.dot(dk, wk)
    p2 = tl.load(p2_ptr + base256).to(tl.float32)
    h2 = tl.load(h2_ptr + base256).to(tl.float32)
    dp2 = (dh2 * tl.where(p2 > 0.0, 1.0, h2 + 1.0)).to(tl.bfloat16)
    tl.store(dp2_out_ptr + base256, dp2)
    tl.debug_barrier()

    dh1 = tl.zeros((BLOCK_B, 256), dtype=tl.float32)
    for k in tl.range(0, 4):
        ko = k * 64
        dk = tl.load(dp2_out_ptr + rb[:, None] * 256 + (ko + r64[None, :]))
        wk = tl.load(zs2w_ptr + (ko + r64[:, None]) * 256 + r256[None, :])
        dh1 += tl.dot(dk, wk)
    p1 = tl.load(p1_ptr + base256).to(tl.float32)
    h1 = tl.load(h1_ptr + base256).to(tl.float32)
    dp1 = (dh1 * tl.where(p1 > 0.0, 1.0, h1 + 1.0)).to(tl.bfloat16)
    tl.store(dp1_out_ptr + base256, dp1)


# Measured on sm_120 under contention (CUDA-graph medians): num_warps=8 hides the per-CTA weight-stream latency
# of these 16-row tiles; the dW+Adam kernels are bandwidth-bound and stay at the defaults.
CRITIC_KERNEL_LAUNCH = {
    "crit_fwd": dict(num_warps=8, num_stages=2),
    "crit_bwd": dict(num_warps=8, num_stages=3),
    "enc_zs": dict(num_warps=8, num_stages=3),
    "enc_zsa": dict(num_warps=8),
    "enc_bwd": dict(num_warps=8, num_stages=3),
}


# =============================================================================
# FUSED dW + FP32-MASTER ADAM + BF16 SHADOW KERNELS (ZERO grad_buf!)
# =============================================================================
@triton.jit
def _adam_inline(p_ptr, s_ptr, m_ptr, v_ptr, g, step_f, lr, beta1, beta2, eps, offs, mask):
    p = tl.load(p_ptr + offs, mask=mask, other=0.0)
    m = tl.load(m_ptr + offs, mask=mask, other=0.0)
    v = tl.load(v_ptr + offs, mask=mask, other=0.0)
    m = beta1 * m + (1.0 - beta1) * g
    v = beta2 * v + (1.0 - beta2) * (g * g)
    bc1 = 1.0 - tl.exp(step_f * tl.log(beta1))
    bc2 = 1.0 - tl.exp(step_f * tl.log(beta2))
    p = p - (lr / bc1) * (m / (tl.sqrt(v / bc2) + eps))
    tl.store(p_ptr + offs, p, mask=mask)
    tl.store(s_ptr + offs, p.to(tl.bfloat16), mask=mask)
    tl.store(m_ptr + offs, m, mask=mask)
    tl.store(v_ptr + offs, v, mask=mask)


@triton.jit
def _critic_dw_adam_fused_kernel(
    sa_ptr,
    in1_ptr,
    h1_ptr,
    h2_ptr,
    dp0_ptr,
    dp1_ptr,
    dp2_ptr,
    dpred_ptr,
    master_ptr,
    shadow_ptr,
    m_ptr,
    v_ptr,
    step_base_ptr,
    step_off: tl.constexpr,
    lr,
    beta1,
    beta2,
    eps,
    OFF_Q0W: tl.constexpr,
    OFF_Q0B: tl.constexpr,
    OFF_Q1W: tl.constexpr,
    OFF_Q1B: tl.constexpr,
    OFF_Q2W: tl.constexpr,
    OFF_Q2B: tl.constexpr,
    OFF_Q3W: tl.constexpr,
    OFF_Q3B: tl.constexpr,
    SA_DIM: tl.constexpr,
):
    twin = tl.program_id(0)
    tid = tl.program_id(1)
    r64 = tl.arange(0, 64)
    r32 = tl.arange(0, 32)
    step_f = (tl.load(step_base_ptr) + step_off).to(tl.float32)

    if tid < 48:
        tm, tn = tid // 4, tid % 4
        mo, no = tm * 64 + r64, tn * 64 + r64
        acc = tl.zeros((64, 64), dtype=tl.float32)
        b_acc = tl.zeros((64,), dtype=tl.float32)
        in1_t = in1_ptr + twin * (256 * 768)
        dp1_t = dp1_ptr + twin * (256 * 256)
        for k in tl.static_range(0, 4):
            ko = k * 64 + r64
            a_t = tl.load(in1_t + ko[None, :] * 768 + mo[:, None])
            b = tl.load(dp1_t + ko[:, None] * 256 + no[None, :])
            acc += tl.dot(a_t, b)
            if tm == 0:
                b_acc += tl.sum(b.to(tl.float32), axis=0)
        w_offs = OFF_Q1W + twin * (768 * 256) + mo[:, None] * 256 + no[None, :]
        _adam_inline(master_ptr, shadow_ptr, m_ptr, v_ptr, acc, step_f, lr, beta1, beta2, eps, w_offs, True)
        if tm == 0:
            b_offs = OFF_Q1B + twin * 256 + no
            _adam_inline(master_ptr, shadow_ptr, m_ptr, v_ptr, b_acc, step_f, lr, beta1, beta2, eps, b_offs, True)
    elif tid < 64:
        lt = tid - 48
        tm, tn = lt // 4, lt % 4
        mo, no = tm * 64 + r64, tn * 64 + r64
        acc = tl.zeros((64, 64), dtype=tl.float32)
        b_acc = tl.zeros((64,), dtype=tl.float32)
        h1_t = h1_ptr + twin * (256 * 256)
        dp2_t = dp2_ptr + twin * (256 * 256)
        for k in tl.static_range(0, 4):
            ko = k * 64 + r64
            a_t = tl.load(h1_t + ko[None, :] * 256 + mo[:, None])
            b = tl.load(dp2_t + ko[:, None] * 256 + no[None, :])
            acc += tl.dot(a_t, b)
            if tm == 0:
                b_acc += tl.sum(b.to(tl.float32), axis=0)
        w_offs = OFF_Q2W + twin * (256 * 256) + mo[:, None] * 256 + no[None, :]
        _adam_inline(master_ptr, shadow_ptr, m_ptr, v_ptr, acc, step_f, lr, beta1, beta2, eps, w_offs, True)
        if tm == 0:
            b_offs = OFF_Q2B + twin * 256 + no
            _adam_inline(master_ptr, shadow_ptr, m_ptr, v_ptr, b_acc, step_f, lr, beta1, beta2, eps, b_offs, True)
    elif tid < 68:
        tn0 = tid - 64
        no0 = tn0 * 64 + r64
        acc0 = tl.zeros((32, 64), dtype=tl.float32)
        b_acc0 = tl.zeros((64,), dtype=tl.float32)
        dp0_t = dp0_ptr + twin * (256 * 256)
        m_mask = r32[:, None] < SA_DIM
        for k in tl.static_range(0, 4):
            ko0 = k * 64 + r64
            a_t0 = tl.load(sa_ptr + ko0[None, :] * SA_DIM + r32[:, None], mask=m_mask, other=0.0)
            b0 = tl.load(dp0_t + ko0[:, None] * 256 + no0[None, :])
            acc0 += tl.dot(a_t0, b0)
            b_acc0 += tl.sum(b0.to(tl.float32), axis=0)
        w_offs0 = OFF_Q0W + twin * (SA_DIM * 256) + r32[:, None] * 256 + no0[None, :]
        _adam_inline(master_ptr, shadow_ptr, m_ptr, v_ptr, acc0, step_f, lr, beta1, beta2, eps, w_offs0, m_mask)
        b_offs0 = OFF_Q0B + twin * 256 + no0
        _adam_inline(master_ptr, shadow_ptr, m_ptr, v_ptr, b_acc0, step_f, lr, beta1, beta2, eps, b_offs0, True)
    else:
        tm3 = tid - 68
        mo3 = tm3 * 64 + r64
        r256 = tl.arange(0, 256)
        h2_t = h2_ptr + twin * (256 * 256)
        dp = tl.load(dpred_ptr + twin * 256 + r256).to(tl.float32)
        h2_slice = tl.load(h2_t + r256[:, None] * 256 + mo3[None, :]).to(tl.float32)
        dq3 = tl.sum(h2_slice * dp[:, None], axis=0)
        w_offs3 = OFF_Q3W + twin * 256 + mo3
        _adam_inline(master_ptr, shadow_ptr, m_ptr, v_ptr, dq3, step_f, lr, beta1, beta2, eps, w_offs3, True)
        if tm3 == 0:
            dq3b = tl.sum(dp, axis=0)
            b_off3 = OFF_Q3B + twin
            p = tl.load(master_ptr + b_off3)
            m = tl.load(m_ptr + b_off3)
            v = tl.load(v_ptr + b_off3)
            m = beta1 * m + (1.0 - beta1) * dq3b
            v = beta2 * v + (1.0 - beta2) * (dq3b * dq3b)
            bc1 = 1.0 - tl.exp(step_f * tl.log(beta1))
            bc2 = 1.0 - tl.exp(step_f * tl.log(beta2))
            p = p - (lr / bc1) * (m / (tl.sqrt(v / bc2) + eps))
            tl.store(master_ptr + b_off3, p)
            tl.store(shadow_ptr + b_off3, p.to(tl.bfloat16))
            tl.store(m_ptr + b_off3, m)
            tl.store(v_ptr + b_off3, v)


@triton.jit
def _enc_dw_adam_fused_kernel(
    obs_ptr,
    h1_ptr,
    h2_ptr,
    zain_ptr,
    zh1_ptr,
    zh2_ptr,
    dp1_ptr,
    dp2_ptr,
    dp3_ptr,
    dzp1_ptr,
    dzp2_ptr,
    dpred_ptr,
    master_ptr,
    shadow_ptr,
    m_ptr,
    v_ptr,
    step_base_ptr,
    step_off: tl.constexpr,
    lr,
    beta1,
    beta2,
    eps,
    OFF_ZS1W: tl.constexpr,
    OFF_ZS1B: tl.constexpr,
    OFF_ZS2W: tl.constexpr,
    OFF_ZS2B: tl.constexpr,
    OFF_ZS3W: tl.constexpr,
    OFF_ZS3B: tl.constexpr,
    OFF_ZSA1W: tl.constexpr,
    OFF_ZSA1B: tl.constexpr,
    OFF_ZSA2W: tl.constexpr,
    OFF_ZSA2B: tl.constexpr,
    OFF_ZSA3W: tl.constexpr,
    OFF_ZSA3B: tl.constexpr,
    S_DIM: tl.constexpr,
    ZSA_IN_DIM: tl.constexpr,
):
    tid = tl.program_id(0)
    r64 = tl.arange(0, 64)
    r32 = tl.arange(0, 32)
    step_f = (tl.load(step_base_ptr) + step_off).to(tl.float32)

    if tid < 16:
        tm, tn = tid // 4, tid % 4
        mo, no = tm * 64 + r64, tn * 64 + r64
        acc = tl.zeros((64, 64), dtype=tl.float32)
        b_acc = tl.zeros((64,), dtype=tl.float32)
        for k in tl.static_range(0, 4):
            ko = k * 64 + r64
            g_t = tl.load(dpred_ptr + ko[None, :] * 256 + mo[:, None])
            x = tl.load(zh2_ptr + ko[:, None] * 256 + no[None, :])
            acc += tl.dot(g_t, x)
            if tn == 0:
                b_acc += tl.sum(g_t.to(tl.float32), axis=1)
        _adam_inline(master_ptr, shadow_ptr, m_ptr, v_ptr, acc, step_f, lr, beta1, beta2, eps, OFF_ZSA3W + mo[:, None] * 256 + no[None, :], True)
        if tn == 0:
            _adam_inline(master_ptr, shadow_ptr, m_ptr, v_ptr, b_acc, step_f, lr, beta1, beta2, eps, OFF_ZSA3B + mo, True)
    elif tid < 32:
        lt = tid - 16
        tm, tn = lt // 4, lt % 4
        mo, no = tm * 64 + r64, tn * 64 + r64
        acc = tl.zeros((64, 64), dtype=tl.float32)
        b_acc = tl.zeros((64,), dtype=tl.float32)
        for k in tl.static_range(0, 4):
            ko = k * 64 + r64
            g_t = tl.load(dzp2_ptr + ko[None, :] * 256 + mo[:, None])
            x = tl.load(zh1_ptr + ko[:, None] * 256 + no[None, :])
            acc += tl.dot(g_t, x)
            if tn == 0:
                b_acc += tl.sum(g_t.to(tl.float32), axis=1)
        _adam_inline(master_ptr, shadow_ptr, m_ptr, v_ptr, acc, step_f, lr, beta1, beta2, eps, OFF_ZSA2W + mo[:, None] * 256 + no[None, :], True)
        if tn == 0:
            _adam_inline(master_ptr, shadow_ptr, m_ptr, v_ptr, b_acc, step_f, lr, beta1, beta2, eps, OFF_ZSA2B + mo, True)
    elif tid < 52:
        lt = tid - 32
        tm, tn = lt // 5, lt % 5
        mo, no = tm * 64 + r64, tn * 64 + r64
        n_mask = no[None, :] < ZSA_IN_DIM
        acc = tl.zeros((64, 64), dtype=tl.float32)
        b_acc = tl.zeros((64,), dtype=tl.float32)
        for k in tl.static_range(0, 4):
            ko = k * 64 + r64
            g_t = tl.load(dzp1_ptr + ko[None, :] * 256 + mo[:, None])
            x = tl.load(zain_ptr + ko[:, None] * ZSA_IN_DIM + no[None, :], mask=n_mask, other=0.0)
            acc += tl.dot(g_t, x)
            if tn == 0:
                b_acc += tl.sum(g_t.to(tl.float32), axis=1)
        _adam_inline(master_ptr, shadow_ptr, m_ptr, v_ptr, acc, step_f, lr, beta1, beta2, eps, OFF_ZSA1W + mo[:, None] * ZSA_IN_DIM + no[None, :], n_mask)
        if tn == 0:
            _adam_inline(master_ptr, shadow_ptr, m_ptr, v_ptr, b_acc, step_f, lr, beta1, beta2, eps, OFF_ZSA1B + mo, True)
    elif tid < 68:
        lt = tid - 52
        tm, tn = lt // 4, lt % 4
        mo, no = tm * 64 + r64, tn * 64 + r64
        acc = tl.zeros((64, 64), dtype=tl.float32)
        b_acc = tl.zeros((64,), dtype=tl.float32)
        for k in tl.static_range(0, 4):
            ko = k * 64 + r64
            g_t = tl.load(dp3_ptr + ko[None, :] * 256 + mo[:, None])
            x = tl.load(h2_ptr + ko[:, None] * 256 + no[None, :])
            acc += tl.dot(g_t, x)
            if tn == 0:
                b_acc += tl.sum(g_t.to(tl.float32), axis=1)
        _adam_inline(master_ptr, shadow_ptr, m_ptr, v_ptr, acc, step_f, lr, beta1, beta2, eps, OFF_ZS3W + mo[:, None] * 256 + no[None, :], True)
        if tn == 0:
            _adam_inline(master_ptr, shadow_ptr, m_ptr, v_ptr, b_acc, step_f, lr, beta1, beta2, eps, OFF_ZS3B + mo, True)
    elif tid < 84:
        lt = tid - 68
        tm, tn = lt // 4, lt % 4
        mo, no = tm * 64 + r64, tn * 64 + r64
        acc = tl.zeros((64, 64), dtype=tl.float32)
        b_acc = tl.zeros((64,), dtype=tl.float32)
        for k in tl.static_range(0, 4):
            ko = k * 64 + r64
            g_t = tl.load(dp2_ptr + ko[None, :] * 256 + mo[:, None])
            x = tl.load(h1_ptr + ko[:, None] * 256 + no[None, :])
            acc += tl.dot(g_t, x)
            if tn == 0:
                b_acc += tl.sum(g_t.to(tl.float32), axis=1)
        _adam_inline(master_ptr, shadow_ptr, m_ptr, v_ptr, acc, step_f, lr, beta1, beta2, eps, OFF_ZS2W + mo[:, None] * 256 + no[None, :], True)
        if tn == 0:
            _adam_inline(master_ptr, shadow_ptr, m_ptr, v_ptr, b_acc, step_f, lr, beta1, beta2, eps, OFF_ZS2B + mo, True)
    else:
        tm1 = tid - 84
        mo1 = tm1 * 64 + r64
        n_mask1 = r32[None, :] < S_DIM
        acc1 = tl.zeros((64, 32), dtype=tl.float32)
        b_acc1 = tl.zeros((64,), dtype=tl.float32)
        for k in tl.static_range(0, 4):
            ko1 = k * 64 + r64
            g_t1 = tl.load(dp1_ptr + ko1[None, :] * 256 + mo1[:, None])
            x1 = tl.load(obs_ptr + ko1[:, None] * S_DIM + r32[None, :], mask=n_mask1, other=0.0)
            acc1 += tl.dot(g_t1, x1)
            b_acc1 += tl.sum(g_t1.to(tl.float32), axis=1)
        _adam_inline(master_ptr, shadow_ptr, m_ptr, v_ptr, acc1, step_f, lr, beta1, beta2, eps, OFF_ZS1W + mo1[:, None] * S_DIM + r32[None, :], n_mask1)
        _adam_inline(master_ptr, shadow_ptr, m_ptr, v_ptr, b_acc1, step_f, lr, beta1, beta2, eps, OFF_ZS1B + mo1, True)


@triton.jit
def _ens_update_priorities_kernel(
    idx_ptr,
    td_ptr,
    tgt_ptr,
    raw_i32_ptr,
    eff_i32_ptr,
    rec_ptr,
    bsum_ptr,
    rmin_ptr,
    rmax_ptr,
    td_ms_ptr,
    min_prio,
    lap_alpha,
    td_ms_weight,
    B: tl.constexpr,
    NH: tl.constexpr,
    NHP: tl.constexpr,
    ROWS: tl.constexpr,
):
    """v7's LAP priority OVERWRITE (heads 0/1) + td_ms EMA, parallel over rows: grid (B // ROWS,).

    Each program owns ROWS lanes and compares them against all B indices ([ROWS, B] tiles instead of v7's
    single-CTA [B, B], which spilled). Duplicate max and the lowest-lane leader are global, so exactly one
    lane per distinct index (in exactly one program) loads the old eff, writes and adds the block-sum delta;
    only program 0 folds the running target min/max and the td_ms EMA. Bitwise v7 math per element."""
    pid = tl.program_id(0)
    offs = tl.arange(0, B)
    idx = tl.load(idx_ptr + offs)
    abs_td = tl.maximum(tl.load(td_ptr + offs * NH), tl.load(td_ptr + offs * NH + 1))
    p_all = tl.exp(tl.log(tl.maximum(abs_td, min_prio)) * lap_alpha)  # > 0
    rows = pid * ROWS + tl.arange(0, ROWS)
    idx_r = tl.load(idx_ptr + rows)
    same = idx_r[:, None] == idx[None, :]
    p = tl.max(tl.where(same, p_all[None, :], 0.0), axis=1)
    leader = tl.min(tl.where(same, offs[None, :], B), axis=1) == rows
    eff = p * tl.load(rec_ptr + idx_r, mask=leader, other=0.0)
    old_eff = tl.load(eff_i32_ptr + idx_r, mask=leader, other=0).to(tl.float32, bitcast=True)
    tl.store(raw_i32_ptr + idx_r, p.to(tl.int32, bitcast=True), mask=leader)
    tl.store(eff_i32_ptr + idx_r, eff.to(tl.int32, bitcast=True), mask=leader)
    tl.atomic_add(bsum_ptr + (idx_r >> 8), eff - old_eff, mask=leader)
    if pid == 0:
        tgts = tl.load(tgt_ptr + offs)
        tl.store(rmin_ptr, tl.minimum(tl.load(rmin_ptr), tl.min(tgts, axis=0)))
        tl.store(rmax_ptr, tl.maximum(tl.load(rmax_ptr), tl.max(tgts, axis=0)))
        rh = tl.arange(0, NHP)
        tile = tl.load(td_ptr + offs[:, None] * NH + rh[None, :], mask=rh[None, :] < NH, other=0.0)
        msq = tl.sum(tl.sum(tile * tile, axis=1), axis=0) * (1.0 / (B * NH))
        old = tl.load(td_ms_ptr)
        tl.store(td_ms_ptr, old + td_ms_weight * (msq - old))  # td_ms.lerp_(mean td^2, 1 - decay)


PRIORITY_ROWS = 8
PRIORITY_WARPS = 2


@triton.jit
def _ens_critic_fwd_fused_kernel(
    sa_emb_ptr,
    idx_ptr,
    tgt_ptr,
    prior_ptr,
    td_ms_ptr,
    q0w_ptr,
    q0b_ptr,
    q1w_ptr,
    q1b_ptr,
    q2w_ptr,
    q2b_ptr,
    q3w_ptr,
    q3b_ptr,
    sa_out_ptr,
    p0_out_ptr,
    d0inv_out_ptr,
    h0_out_ptr,
    in1_out_ptr,
    p1_out_ptr,
    h1_out_ptr,
    p2_out_ptr,
    h2_out_ptr,
    dpred_out_ptr,
    td_out_ptr,
    pred_out_ptr,
    tgt_out_ptr,
    inv_b,
    min_prio,
    prior_coef,
    SA_DIM: tl.constexpr,
    SA_EMB_DIM: tl.constexpr,
    BLOCK_B: tl.constexpr,
    NH: tl.constexpr,
    HAS_PRIOR: tl.constexpr,
):
    """fast_v4's twin forward with the head axis in grid dim 0 (NH heads) and the frozen prior:
    pred_k += prior_coef sqrt(td_ms) p_k(s, a), p_k read from the per-row prior cache [cap, NH]."""
    twin = tl.program_id(0)
    blk = tl.program_id(1)
    rb = blk * BLOCK_B + tl.arange(0, BLOCK_B)
    idx = tl.load(idx_ptr + rb)
    r256 = tl.arange(0, 256)
    r32 = tl.arange(0, 32)
    r64 = tl.arange(0, 64)

    sa_mask = r32[None, :] < SA_DIM
    sa = tl.load(sa_emb_ptr + idx[:, None] * SA_EMB_DIM + r32[None, :], mask=sa_mask, other=0.0)
    if twin == 0:
        tl.store(sa_out_ptr + rb[:, None] * SA_DIM + r32[None, :], sa, mask=sa_mask)

    q0w = tl.load(q0w_ptr + twin * (SA_DIM * 256) + r32[:, None] * 256 + r256[None, :], mask=r32[:, None] < SA_DIM, other=0.0)
    q0b = tl.load(q0b_ptr + twin * 256 + r256).to(tl.float32)
    p0 = tl.dot(sa, q0w) + q0b[None, :]
    d0 = tl.maximum(tl.sum(tl.abs(p0), axis=1) * (1.0 / 256.0), 1e-8)
    d0inv = 1.0 / d0
    h0 = (p0 * d0inv[:, None]).to(tl.bfloat16)

    base256 = twin * (256 * 256) + rb[:, None] * 256 + r256[None, :]
    tl.store(p0_out_ptr + base256, p0)
    tl.store(d0inv_out_ptr + twin * 256 + rb, d0inv)
    tl.store(h0_out_ptr + base256, h0)
    base768 = twin * (256 * 768) + rb[:, None] * 768
    tl.store(in1_out_ptr + base768 + r256[None, :], h0)
    tl.debug_barrier()

    q1b = tl.load(q1b_ptr + twin * 256 + r256).to(tl.float32)
    p1_acc = q1b[None, :] + tl.zeros((BLOCK_B, 256), dtype=tl.float32)
    q1_twin = q1w_ptr + twin * (768 * 256)
    for k in tl.range(0, 4):
        ko = k * 64
        hk = tl.load(h0_out_ptr + twin * (256 * 256) + rb[:, None] * 256 + (ko + r64[None, :]))
        wk = tl.load(q1_twin + (ko + r64[:, None]) * 256 + r256[None, :])
        p1_acc += tl.dot(hk, wk)
    for k in tl.range(0, 8):
        ko = k * 64
        ek = tl.load(sa_emb_ptr + idx[:, None] * SA_EMB_DIM + (SA_DIM + ko + r64[None, :]))
        tl.store(in1_out_ptr + base768 + (256 + ko + r64[None, :]), ek)
        wk = tl.load(q1_twin + (256 + ko + r64[:, None]) * 256 + r256[None, :])
        p1_acc += tl.dot(ek, wk)

    h1 = tl.where(p1_acc > 0.0, p1_acc, tl.exp(p1_acc) - 1.0).to(tl.bfloat16)
    tl.store(p1_out_ptr + base256, p1_acc.to(tl.bfloat16))
    tl.store(h1_out_ptr + base256, h1)
    tl.debug_barrier()

    q2b = tl.load(q2b_ptr + twin * 256 + r256).to(tl.float32)
    p2_acc = q2b[None, :] + tl.zeros((BLOCK_B, 256), dtype=tl.float32)
    q2_twin = q2w_ptr + twin * (256 * 256)
    for k in tl.range(0, 4):
        ko = k * 64
        hk = tl.load(h1_out_ptr + twin * (256 * 256) + rb[:, None] * 256 + (ko + r64[None, :]))
        wk = tl.load(q2_twin + (ko + r64[:, None]) * 256 + r256[None, :])
        p2_acc += tl.dot(hk, wk)

    h2 = tl.where(p2_acc > 0.0, p2_acc, tl.exp(p2_acc) - 1.0).to(tl.bfloat16)
    tl.store(p2_out_ptr + base256, p2_acc.to(tl.bfloat16))
    tl.store(h2_out_ptr + base256, h2)

    q3w = tl.load(q3w_ptr + twin * 256 + r256).to(tl.float32)
    q3b = tl.load(q3b_ptr + twin).to(tl.float32)
    pred = tl.sum(h2.to(tl.float32) * q3w[None, :], axis=1) + q3b
    if HAS_PRIOR:
        pred += (prior_coef * tl.sqrt(tl.load(td_ms_ptr))) * tl.load(prior_ptr + idx * NH + twin)
    tgt = tl.load(tgt_ptr + idx)
    if twin == 0:
        tl.store(tgt_out_ptr + rb, tgt)
    diff = pred - tgt
    abs_td = tl.abs(diff)
    dpred = (tl.minimum(tl.maximum(diff, -min_prio), min_prio) * inv_b).to(tl.bfloat16)
    tl.store(dpred_out_ptr + twin * 256 + rb, dpred)
    tl.store(td_out_ptr + rb * NH + twin, abs_td)
    tl.store(pred_out_ptr + rb * NH + twin, pred)


KL_BLOCK_ROWS = 64


@triton.jit
def _beta_kl_partial_kernel(
    a_ptr, b_ptr, oa_ptr, ob_ptr, oc_ptr, opa_ptr, opb_ptr, out_ptr,
    n_rows, a_stride, b_stride,
    D: tl.constexpr, DP: tl.constexpr, BLOCK_R: tl.constexpr,
):
    """fp64 KL(old || new) of Beta laws, summed over D then over this program's BLOCK_R rows.

    Same per-element formula as v7 (libdevice fp64 lgamma, like Inductor's and eager torch's); the row
    partials are summed by the caller, so only the summation order differs from v7."""
    rows = tl.program_id(0) * BLOCK_R + tl.arange(0, BLOCK_R)
    cols = tl.arange(0, DP)
    m = (rows[:, None] < n_rows) & (cols[None, :] < D)
    ref = rows[:, None] * D + cols[None, :]
    a = tl.load(a_ptr + rows[:, None] * a_stride + cols[None, :], mask=m, other=1.0).to(tl.float64)
    b = tl.load(b_ptr + rows[:, None] * b_stride + cols[None, :], mask=m, other=1.0).to(tl.float64)
    log_norm = libdevice.lgamma(a) + libdevice.lgamma(b) - libdevice.lgamma(a + b)
    oc = tl.load(oc_ptr + ref, mask=m, other=0.0)
    oa = tl.load(oa_ptr + ref, mask=m, other=0.0)
    ob = tl.load(ob_ptr + ref, mask=m, other=0.0)
    opa = tl.load(opa_ptr + ref, mask=m, other=0.0)
    opb = tl.load(opb_ptr + ref, mask=m, other=0.0)
    kl = log_norm - oc + (oa - a) * opa + (ob - b) * opb
    kl = tl.where(m, kl, 0.0)
    tl.store(out_ptr + tl.program_id(0), tl.sum(tl.sum(kl, axis=1), axis=0))


def beta_kl_mean(alpha, beta, old_a, old_b, old_const, old_pa, old_pb, partials):
    """mean over rows of sum over dims of KL(old || Beta(alpha, beta)), fp64 (v7's eval_*_kl value).

    alpha/beta: fp32 [N, D] with unit column stride (beta_shapes' chunk views); refs: contiguous fp64 [N, D]."""
    n, d = alpha.shape
    if alpha.stride(1) != 1 or beta.stride(1) != 1:
        alpha, beta = alpha.contiguous(), beta.contiguous()
    grid = triton.cdiv(n, KL_BLOCK_ROWS)
    out = partials[:grid]
    _beta_kl_partial_kernel[(grid,)](
        alpha, beta, old_a, old_b, old_const, old_pa, old_pb, out, n, alpha.stride(0), beta.stride(0),
        D=d, DP=triton.next_power_of_2(d), BLOCK_R=KL_BLOCK_ROWS, num_warps=4,
    )
    return out.sum() * (1.0 / n)


class FlatMasterShadowState:
    """Packs module params into flat FP32 master + BF16 shadow + Adam moments (NO grad_buf!)."""

    def __init__(self, module: nn.Module, lr: float, beta1: float = 0.9, beta2: float = 0.999, eps: float = 1e-8):
        self.module = module
        self.lr, self.beta1, self.beta2, self.eps = float(lr), float(beta1), float(beta2), float(eps)
        self.params = list(module.parameters())
        device = self.params[0].device
        self.total = sum(p.numel() for p in self.params)
        self.master = torch.empty(self.total, device=device, dtype=torch.float32)
        self.shadow = torch.empty(self.total, device=device, dtype=torch.bfloat16)
        self.m = torch.zeros(self.total, device=device, dtype=torch.float32)
        self.v = torch.zeros(self.total, device=device, dtype=torch.float32)
        self.step_t = torch.zeros((), device=device, dtype=torch.int64)
        self.offsets = {}
        self._slices = []
        off = 0
        with torch.no_grad():
            for name, p in module.named_parameters():
                n = p.numel()
                self.master[off : off + n].copy_(p.detach().float().reshape(-1))
                self.shadow[off : off + n].copy_(self.master[off : off + n].bfloat16())
                p.data = self.shadow[off : off + n].view_as(p)
                self.offsets[name] = off
                self._slices.append((off, off + n, p.shape))
                off += n

    def advance_step(self, delta: int):
        _add_step_kernel[(1,)](self.step_t, delta)

    @torch.no_grad()
    def copy_master_to_module(self, target_module: nn.Module):
        for p_tgt, (s, e, shape) in zip(target_module.parameters(), self._slices):
            p_tgt.copy_(self.master[s:e].view(shape).to(p_tgt.dtype))

    @torch.no_grad()
    def snapshot_state(self):
        return (self.master.clone(), self.shadow.clone(), self.m.clone(), self.v.clone(), self.step_t.clone())

    @torch.no_grad()
    def restore_state(self, snap):
        master, shadow, m, v, step_t = snap
        self.master.copy_(master)
        self.shadow.copy_(shadow)
        self.m.copy_(m)
        self.v.copy_(v)
        self.step_t.copy_(step_t)


# =============================================================================
# K-HEAD CRITIC + ENCODER TRAINER: fast_v6's fused engine with the head axis in the grid
# =============================================================================
class FastEnsCriticV1:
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
        "pess_sigma",
        "pess_beta",
        "pess_gate",
        "td_rms",
        "head_pred_std",
        "twin_gap",
    )

    def __init__(self, agent: HWAgent, buffer: RecencyLAPBuffer, args, device):
        if args.critic_batch_size != 256 or args.zs_dim != 256 or agent.critic.q0_w.shape[-1] != 256:
            raise ValueError("FastEnsCriticV1 requires critic_batch_size=256, zs_dim=256, critic_width=256")
        cap = buffer.capacity
        if cap % 256 != 0 or ((cap // 256) & ((cap // 256) - 1)) != 0:
            raise ValueError("FastEnsCriticV1 block-sum tree requires buffer.capacity = 256 * power_of_2")
        K = self.heads = agent.critic.q0_w.shape[0]

        self.agent, self.buffer, self.args, self.device = agent, buffer, args, device
        self.s_dim, self.a_dim, self.z_dim = agent.state_dim, agent.action_dim, args.zs_dim
        self.sa_dim = self.s_dim + self.a_dim
        self.sa_emb_dim = self.sa_dim + 2 * self.z_dim
        self.oano_dim = 2 * self.s_dim + self.a_dim
        self.zsa_in_dim = self.z_dim + self.a_dim
        self.n_blocks = cap // 256

        self.critic_opt = FlatMasterShadowState(
            agent.critic, lr=args.critic_lr, beta1=args.critic_adam_beta1, beta2=args.critic_adam_beta2, eps=1e-8
        )
        self.encoder_opt = FlatMasterShadowState(
            agent.encoder, lr=args.encoder_lr, beta1=args.critic_adam_beta1, beta2=args.critic_adam_beta2, eps=1e-8
        )

        self.obs_means = torch.zeros(args.num_envs, self.s_dim, device=device)
        self.obs_scales = torch.ones_like(self.obs_means)
        self.reward_scales = torch.ones(args.num_envs, device=device)
        self.min_target = torch.zeros((), device=device)
        self.max_target = torch.zeros((), device=device)
        self.running_min = torch.full((), 1e8, device=device)
        self.running_max = torch.full((), -1e8, device=device)

        self.metrics = torch.zeros(len(self.metric_names), device=device)
        self.metrics_accumulator = torch.zeros_like(self.metrics)
        self.enc_loss_acc = torch.zeros((), device=device)
        self.enc_loss_count = 0
        self.last_enc_norm = torch.zeros((), device=device)
        self.last_crit_norm = torch.zeros((), device=device)

        self.sampled_examples = 0
        self.updates = 0
        self.target_version = 0
        self._cached_enc_version = -1
        self.next_target_update = args.target_update_samples
        self.cache_generation = 0

        self.cached_sa_emb = torch.empty(cap, self.sa_emb_dim, device=device, dtype=torch.bfloat16)
        self.cached_oano = torch.empty(cap, self.oano_dim, device=device, dtype=torch.bfloat16)
        self.cached_target_zs = torch.empty(cap, self.z_dim, device=device, dtype=torch.bfloat16)
        self.cached_alpha = torch.empty(cap, self.a_dim, device=device, dtype=torch.float32)
        self.cached_beta = torch.empty(cap, self.a_dim, device=device, dtype=torch.float32)
        self.cached_rew = torch.empty(cap, 1, device=device, dtype=torch.float32)
        self.cached_term = torch.empty(cap, 1, device=device, dtype=torch.float32)
        self.cached_targets = torch.zeros(cap, device=device, dtype=torch.float32)
        self.cached_prior = torch.zeros(cap, K, device=device, dtype=torch.float32)
        # ens_pess: base = lerp(twin_min, Qbar - beta sigma_ens, gate); beta/gate set from hindsight.
        self.pess_beta = torch.zeros((), device=device)
        self.pess_gate = torch.zeros((), device=device)

        self.block_sums = torch.zeros(self.n_blocks, device=device, dtype=torch.float32)
        self.raw_i32 = buffer.raw_priority.view(torch.int32)
        self.eff_i32 = buffer.eff_priority.view(torch.int32)
        self.last_scalar = buffer.last.view(())
        self.enc_priority = torch.ones(cap, device=device, dtype=torch.float32)
        self.enc_seg_steps = max(256, args.target_update_samples // args.critic_batch_size)
        self.enc_seg_idx = torch.zeros(self.enc_seg_steps, 256, device=device, dtype=torch.int64)
        self.enc_cursor = torch.zeros((), device=device, dtype=torch.int64)

        self.cached_clip_frac = torch.zeros((), device=device, dtype=torch.float32)
        self.cached_reversal = torch.zeros((), device=device, dtype=torch.float32)
        self.cached_option = torch.zeros((), device=device, dtype=torch.float32)
        self.cached_option_after_clip = torch.zeros((), device=device, dtype=torch.float32)
        self.cached_pess_sigma = torch.zeros((), device=device, dtype=torch.float32)
        self.cached_twin_gap = torch.zeros((), device=device, dtype=torch.float32)

        # Private scratch buffers
        self.crit_idx = torch.zeros(256, device=device, dtype=torch.int64)
        self.sa_s = torch.zeros(256, self.sa_dim, device=device, dtype=torch.bfloat16)
        self.p0_s = torch.zeros(K, 256, 256, device=device, dtype=torch.float32)
        self.d0i_s = torch.zeros(K, 256, device=device, dtype=torch.float32)
        self.h0_s = torch.zeros(K, 256, 256, device=device, dtype=torch.bfloat16)
        self.in1_s = torch.zeros(K, 256, 768, device=device, dtype=torch.bfloat16)
        self.p1_s = torch.zeros(K, 256, 256, device=device, dtype=torch.bfloat16)
        self.h1_s = torch.zeros(K, 256, 256, device=device, dtype=torch.bfloat16)
        self.p2_s = torch.zeros(K, 256, 256, device=device, dtype=torch.bfloat16)
        self.h2_s = torch.zeros(K, 256, 256, device=device, dtype=torch.bfloat16)
        self.dpred_s = torch.zeros(K, 256, device=device, dtype=torch.bfloat16)
        self.td_s = torch.zeros(256, K, device=device, dtype=torch.float32)
        self.pred_s = torch.zeros(256, K, device=device, dtype=torch.float32)
        self.tgt_s = torch.zeros(256, device=device, dtype=torch.float32)
        self.dp2_s = torch.zeros(K, 256, 256, device=device, dtype=torch.bfloat16)
        self.dp1_s = torch.zeros(K, 256, 256, device=device, dtype=torch.bfloat16)
        self.dp0_s = torch.zeros(K, 256, 256, device=device, dtype=torch.bfloat16)

        self.obs_s = torch.zeros(256, self.s_dim, device=device, dtype=torch.bfloat16)
        self.ep1_s = torch.zeros(256, 256, device=device, dtype=torch.bfloat16)
        self.eh1_s = torch.zeros(512, 256, device=device, dtype=torch.bfloat16)
        self.ep2_s = torch.zeros(256, 256, device=device, dtype=torch.bfloat16)
        self.eh2_s = torch.zeros(512, 256, device=device, dtype=torch.bfloat16)
        self.ep3_s = torch.zeros(256, 256, device=device, dtype=torch.float32)
        self.edinv_s = torch.zeros(256, device=device, dtype=torch.float32)
        self.ezso_s = torch.zeros(256, 256, device=device, dtype=torch.bfloat16)
        self.ezain_s = torch.zeros(256, self.zsa_in_dim, device=device, dtype=torch.bfloat16)
        self.ezsn_s = torch.zeros(256, 256, device=device, dtype=torch.float32)
        self.ezp1_s = torch.zeros(256, 256, device=device, dtype=torch.bfloat16)
        self.ezh1_s = torch.zeros(256, 256, device=device, dtype=torch.bfloat16)
        self.ezp2_s = torch.zeros(256, 256, device=device, dtype=torch.bfloat16)
        self.ezh2_s = torch.zeros(256, 256, device=device, dtype=torch.bfloat16)
        self.edpred_s = torch.zeros(256, 256, device=device, dtype=torch.bfloat16)
        self.edzp2_s = torch.zeros(256, 256, device=device, dtype=torch.bfloat16)
        self.edzp1_s = torch.zeros(256, 256, device=device, dtype=torch.bfloat16)
        self.edp3_s = torch.zeros(256, 256, device=device, dtype=torch.bfloat16)
        self.edp2_s = torch.zeros(256, 256, device=device, dtype=torch.bfloat16)
        self.edp1_s = torch.zeros(256, 256, device=device, dtype=torch.bfloat16)

        # speed_v1: high-priority encoder stream (its 16-CTA kernels otherwise starve behind crit_dw's 576 CTAs)
        self.enc_stream = torch.cuda.Stream(device=device, priority=-1) if args.encoder_dual_stream else None
        self.joint_single_graph = None
        self.joint_block_graph = None

        self.cache_feature_fn = graph_compile(self._cache_features) if args.compile else self._cache_features
        self.cache_policy_fn = graph_compile(agent.policy) if args.compile else agent.policy
        self.target_chunk_fn = graph_compile(self._eval_target_chunk) if args.compile else self._eval_target_chunk
        self.log_crit_fn = graph_compile(self._log_critic_metrics) if args.compile else self._log_critic_metrics
        self._refresh_graph_enabled = bool(args.compile) and args.capture_target_refresh
        self._refresh_graph, self._refresh_graph_size = None, -1
        self._refresh_pool = torch.cuda.graph_pool_handle() if self._refresh_graph_enabled else None

    def set_normalizers(self, observations, rewards):
        self.obs_means.copy_(torch.as_tensor(observations.means, device=self.device, dtype=torch.float32))
        self.obs_scales.copy_(torch.as_tensor(np.sqrt(observations.variances + observations.epsilon), device=self.device, dtype=torch.float32))
        self.reward_scales.copy_(torch.as_tensor(np.sqrt(rewards.variances + rewards.epsilon), device=self.device, dtype=torch.float32))

    def _cache_features(self, oano_bf):
        obs = oano_bf[:, : self.s_dim]
        act = oano_bf[:, self.s_dim : self.sa_dim]
        nobs = oano_bf[:, self.sa_dim :]
        with torch.autocast("cuda", dtype=torch.float16):
            zs = self.agent.fixed_encoder.zs(obs)
            zsa = self.agent.fixed_encoder.zsa(zs, act)
            target_zs = self.agent.fixed_encoder_target.zs(nobs)
        return torch.cat((zsa, zs), -1).bfloat16(), target_zs.bfloat16()

    def _eval_target_chunk(self, next_obs_bf, target_zs_bf, alpha, beta, rew, term):
        agent, args = self.agent, self.args
        dt = torch.float16
        enc_t, crit_t = agent.fixed_encoder_target, agent.critic_target
        sd, zd = self.s_dim, self.z_dim
        no_dt = next_obs_bf.to(dt)
        tzs_dt = target_zs_bf.to(dt)
        zsa1_base = F.linear(tzs_dt, enc_t.zsa1.weight[:, :zd].to(dt), enc_t.zsa1.bias.to(dt))
        noK = no_dt.unsqueeze(0).expand(self.heads, -1, -1)
        q0_s = torch.bmm(noK, crit_t.q0_w[:, :sd, :].to(dt)) + crit_t.q0_b.to(dt)
        tzsK = tzs_dt.unsqueeze(0).expand(self.heads, -1, -1)
        q1_zs = torch.bmm(tzsK, crit_t.q1_w[:, 2 * zd :, :].to(dt)) + crit_t.q1_b.to(dt)

        native = Beta(alpha, beta, validate_args=False).sample((args.next_policy_samples,)).clamp(1e-6, 1.0 - 1e-6)
        physical = 2.0 * native - 1.0
        q = eval_heads_from_terms(enc_t, crit_t, physical, zsa1_base, q0_s, q1_zs, state_dim=sd, zs_dim=zd, dtype=dt)
        if crit_t.prior_coef:
            q = q + crit_t.prior_scale() * crit_t.prior(next_obs_bf.float().unsqueeze(0), physical)
        twin = q[..., :2]
        option, reversal = rank_option(twin)
        twin_min = twin.amin(-1)
        twin_gap = 0.5 * (twin[..., 0] - twin[..., 1]).abs().mean()
        if args.target == "ens_pess":
            sigma = q.std(-1)
            lcb = q.mean(-1) - self.pess_beta * sigma
            base = torch.lerp(twin_min, lcb, self.pess_gate).mean(0)
            pess_sigma = sigma.mean()
        else:
            base = twin_min.mean(0)
            pess_sigma = torch.zeros((), device=q.device)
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
        targets = (rew + discount * clipped[:, None]).squeeze(-1)
        opt_after_clip = (discount * (clipped - bounded_base)[:, None]).mean()
        stats = torch.stack((clip_frac, reversal.float().mean(), option.mean(), opt_after_clip, pess_sigma, twin_gap))
        return targets, stats

    @torch.no_grad()
    def refresh_feature_cache(self, *, refresh_policy: bool, refresh_norm: bool = True):
        if not self.buffer.size:
            return
        if (self._refresh_graph_enabled and not refresh_policy and not refresh_norm
                and self._cached_enc_version != self.target_version):
            # speed_v1: the in-segment hard-update refresh (6 of 8 per utd4 iteration) replays one CUDA graph
            # of the identical chunk loop, captured per buffer size (the size only grows, so one graph lives).
            if self._refresh_graph_size != self.buffer.size:
                self._capture_target_refresh()
            self._refresh_graph.replay()
            self._cached_enc_version = self.target_version
            self.cache_generation += 1
            return
        self._refresh_body(refresh_policy=refresh_policy, refresh_norm=refresh_norm)

    def _capture_target_refresh(self):
        self._refresh_graph = None
        caller = torch.cuda.current_stream(self.device)
        side = torch.cuda.Stream(device=self.device)
        side.wait_stream(caller)
        version = self._cached_enc_version
        with torch.cuda.stream(side):
            self._refresh_body(refresh_policy=False, refresh_norm=False)  # warmup: compiles, same work
        self._cached_enc_version = version
        side.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, pool=self._refresh_pool, stream=side):
            self._refresh_body(refresh_policy=False, refresh_norm=False, need_features=True)
        caller.wait_stream(side)
        self._cached_enc_version = version
        self._refresh_graph, self._refresh_graph_size = graph, self.buffer.size

    def _refresh_body(self, *, refresh_policy: bool, refresh_norm: bool, need_features: bool | None = None):
        if need_features is None:
            need_features = refresh_norm or (self._cached_enc_version != self.target_version)
        chunk = self.buffer.batch_size
        n_chunks = self.buffer.size // chunk
        stat_sum = None
        for start in range(0, self.buffer.size, chunk):
            end = start + chunk
            if refresh_norm:
                obs, act, next_obs, rew, term = normalize_rows(
                    self.buffer.data[start:end], self.buffer.fields, self.obs_means, self.obs_scales, self.reward_scales
                )
                obs_bf, act_bf, nobs_bf = obs.bfloat16(), act.bfloat16(), next_obs.bfloat16()
                oano_bf = torch.cat((obs_bf, act_bf, nobs_bf), -1)
                self.cached_oano[start:end].copy_(oano_bf)
                self.cached_sa_emb[start:end, : self.sa_dim].copy_(oano_bf[:, : self.sa_dim])
                self.cached_rew[start:end].copy_(rew)
                self.cached_term[start:end].copy_(term)
                self.cached_prior[start:end].copy_(self.agent.critic.prior(obs, act))
                next_obs_f32 = next_obs
            else:
                oano_bf = self.cached_oano[start:end]
                next_obs_f32 = oano_bf[:, self.sa_dim :].float() if refresh_policy else None
            if need_features:
                emb_bf, tzs_bf = self.cache_feature_fn(oano_bf)
                self.cached_sa_emb[start:end, self.sa_dim :].copy_(emb_bf)
                self.cached_target_zs[start:end].copy_(tzs_bf)
            if refresh_policy:
                alpha, beta = self.cache_policy_fn(next_obs_f32)
                self.cached_alpha[start:end].copy_(alpha)
                self.cached_beta[start:end].copy_(beta)
            tgt, stats = self.target_chunk_fn(
                oano_bf[:, self.sa_dim :],
                self.cached_target_zs[start:end],
                self.cached_alpha[start:end],
                self.cached_beta[start:end],
                self.cached_rew[start:end],
                self.cached_term[start:end],
            )
            self.cached_targets[start:end].copy_(tgt)
            stat_sum = stats if stat_sum is None else stat_sum + stats
        if stat_sum is not None:
            stat_sum = stat_sum * (1.0 / float(n_chunks))
            for dst, value in zip(
                (self.cached_clip_frac, self.cached_reversal, self.cached_option, self.cached_option_after_clip,
                 self.cached_pess_sigma, self.cached_twin_gap),
                stat_sum.unbind(0),
            ):
                dst.copy_(value)
        if need_features:
            self._cached_enc_version = self.target_version
        self.cache_generation += 1

    @torch.no_grad()
    def _log_critic_metrics(self):
        td = self.td_s
        abs_td = td[:, :2].max(1).values
        c_loss = lap_huber(td, self.args.min_priority)  # sums heads: each head's gradient is independent of K
        self.metrics.copy_(
            torch.stack((
                torch.zeros_like(c_loss),
                c_loss,
                self.pred_s.mean(),
                self.tgt_s.mean(),
                td.mean(),
                (abs_td <= self.args.min_priority).float().mean(),
                (td >= self.args.min_priority).float().mean(),
                self.cached_clip_frac,
                self.last_enc_norm,
                self.last_crit_norm,
                self.cached_reversal,
                self.cached_option,
                self.cached_option_after_clip,
                self.cached_pess_sigma,
                self.pess_beta,
                self.pess_gate,
                self.agent.critic.td_ms.sqrt(),
                self.pred_s.std(-1).mean(),
                self.cached_twin_gap,
            ))
        )
        self.metrics_accumulator.add_(self.metrics)

    def _crit_step_5k(self, step_off: int, *, log_metrics: bool):
        c = self.agent.critic
        oc = self.critic_opt
        om = oc.offsets
        u = torch.rand(256, device=self.device)
        _sample_block_tree_kernel[(256,)](
            self.buffer.eff_priority, self.block_sums, u, self.last_scalar, self.crit_idx,
            N_BLK=self.n_blocks, BLK_SZ=256,
        )
        K = self.heads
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
        _critic_bwd_dx_fused_kernel[(K, 16)](
            c.q1_w, c.q2_w, c.q3_w,
            self.p0_s, self.d0i_s, self.h0_s, self.p1_s, self.h1_s, self.p2_s, self.h2_s, self.dpred_s,
            self.dp2_s, self.dp1_s, self.dp0_s, BLOCK_B=16, **CRITIC_KERNEL_LAUNCH["crit_bwd"],
        )
        _critic_dw_adam_fused_kernel[(K, 72)](
            self.sa_s, self.in1_s, self.h1_s, self.h2_s,
            self.dp0_s, self.dp1_s, self.dp2_s, self.dpred_s,
            oc.master, oc.shadow, oc.m, oc.v, oc.step_t,
            step_off, oc.lr, oc.beta1, oc.beta2, oc.eps,
            OFF_Q0W=om["q0_w"], OFF_Q0B=om["q0_b"],
            OFF_Q1W=om["q1_w"], OFF_Q1B=om["q1_b"],
            OFF_Q2W=om["q2_w"], OFF_Q2B=om["q2_b"],
            OFF_Q3W=om["q3_w"], OFF_Q3B=om["q3_b"],
            SA_DIM=self.sa_dim,
        )
        _ens_update_priorities_kernel[(256 // PRIORITY_ROWS,)](
            self.crit_idx, self.td_s, self.tgt_s,
            self.raw_i32, self.eff_i32, self.buffer.recency_weight, self.block_sums,
            self.running_min, self.running_max, c.td_ms,
            float(self.args.min_priority), float(self.args.lap_alpha), 1.0 - float(self.args.td_rms_decay),
            B=256, NH=K, NHP=triton.next_power_of_2(K), ROWS=PRIORITY_ROWS, num_warps=PRIORITY_WARPS,
        )
        if log_metrics:
            self.log_crit_fn()

    def _enc_step_4k(self, step_off: int, *, log_loss: bool):
        e = self.agent.encoder
        oe = self.encoder_opt
        om = oe.offsets
        _enc_zs_fwd_fused_kernel[(32,)](
            self.cached_oano, self.enc_seg_idx, self.enc_cursor,
            e.zs1.weight, e.zs1.bias, e.zs2.weight, e.zs2.bias, e.zs3.weight, e.zs3.bias,
            self.obs_s, self.ep1_s, self.eh1_s, self.ep2_s, self.eh2_s,
            self.ep3_s, self.edinv_s, self.ezso_s, self.ezain_s, self.ezsn_s,
            STEP_OFF=step_off - 1, S_DIM=self.s_dim, A_DIM=self.a_dim,
            OANO_DIM=self.oano_dim, ZSA_IN_DIM=self.zsa_in_dim, BLOCK_B=16, **CRITIC_KERNEL_LAUNCH["enc_zs"],
        )
        _enc_zsa_fwd_fused_kernel[(16,)](
            self.ezain_s, self.ezsn_s,
            e.zsa1.weight, e.zsa1.bias, e.zsa2.weight, e.zsa2.bias, e.zsa3.weight, e.zsa3.bias,
            self.ezp1_s, self.ezh1_s, self.ezp2_s, self.ezh2_s, self.edpred_s, self.enc_loss_acc,
            LOG_LOSS=log_loss, A_DIM=self.a_dim, ZSA_IN_DIM=self.zsa_in_dim, BLOCK_B=16, **CRITIC_KERNEL_LAUNCH["enc_zsa"],
        )
        _enc_bwd_dx_fused_kernel[(16,)](
            e.zsa3.weight, e.zsa2.weight, e.zsa1.weight, e.zs3.weight, e.zs2.weight,
            self.ezp2_s, self.ezh2_s, self.ezp1_s, self.ezh1_s,
            self.ep3_s, self.edinv_s, self.ezso_s, self.ep2_s, self.eh2_s, self.ep1_s, self.eh1_s,
            self.edpred_s, self.edzp2_s, self.edzp1_s, self.edp3_s, self.edp2_s, self.edp1_s,
            ZSA_IN_DIM=self.zsa_in_dim, BLOCK_B=16, **CRITIC_KERNEL_LAUNCH["enc_bwd"],
        )
        _enc_dw_adam_fused_kernel[(88,)](
            self.obs_s, self.eh1_s, self.eh2_s, self.ezain_s, self.ezh1_s, self.ezh2_s,
            self.edp1_s, self.edp2_s, self.edp3_s, self.edzp1_s, self.edzp2_s, self.edpred_s,
            oe.master, oe.shadow, oe.m, oe.v, oe.step_t,
            step_off, oe.lr, oe.beta1, oe.beta2, oe.eps,
            OFF_ZS1W=om["zs1.weight"], OFF_ZS1B=om["zs1.bias"],
            OFF_ZS2W=om["zs2.weight"], OFF_ZS2B=om["zs2.bias"],
            OFF_ZS3W=om["zs3.weight"], OFF_ZS3B=om["zs3.bias"],
            OFF_ZSA1W=om["zsa1.weight"], OFF_ZSA1B=om["zsa1.bias"],
            OFF_ZSA2W=om["zsa2.weight"], OFF_ZSA2B=om["zsa2.bias"],
            OFF_ZSA3W=om["zsa3.weight"], OFF_ZSA3B=om["zsa3.bias"],
            S_DIM=self.s_dim, ZSA_IN_DIM=self.zsa_in_dim,
        )

    def _run_joint_steps(self, count: int):
        """Run `count` critic steps + `count` encoder steps inside ONE captured graph via internal stream fork/join."""
        main_s = torch.cuda.current_stream(self.device)
        with torch.no_grad():
            if self.enc_stream is not None:
                ev_fork = torch.cuda.Event()
                ev_fork.record(main_s)
                self.enc_stream.wait_event(ev_fork)
                with torch.cuda.stream(self.enc_stream):
                    for i in range(count):
                        self._enc_step_4k(i + 1, log_loss=(i == count - 1))
                    self.encoder_opt.advance_step(count)
                    _add_step_kernel[(1,)](self.enc_cursor, count)
                for i in range(count):
                    self._crit_step_5k(i + 1, log_metrics=(i == count - 1))
                self.critic_opt.advance_step(count)
                ev_join = torch.cuda.Event()
                ev_join.record(self.enc_stream)
                main_s.wait_event(ev_join)
            else:
                for i in range(count):
                    self._crit_step_5k(i + 1, log_metrics=(i == count - 1))
                self.critic_opt.advance_step(count)
                for i in range(count):
                    self._enc_step_4k(i + 1, log_loss=(i == count - 1))
                self.encoder_opt.advance_step(count)
                _add_step_kernel[(1,)](self.enc_cursor, count)

    @torch.no_grad()
    def _prepare_enc_segment(self):
        self.enc_priority.copy_(self.buffer.eff_priority)
        cum = self.enc_priority.cumsum(0)
        tot = cum.gather(0, self.buffer.last).squeeze(0)
        u = torch.rand(self.enc_seg_steps * 256, device=self.device)
        idx = torch.minimum(torch.searchsorted(cum, u * tot, right=True), self.buffer.last)
        self.enc_seg_idx.view(-1).copy_(idx)
        self.enc_cursor.zero_()

    def capture(self):
        if self.cache_generation == 0:
            self.refresh_feature_cache(refresh_policy=True, refresh_norm=True)
        _recompute_block_sums_kernel[(self.n_blocks,)](self.buffer.eff_priority, self.block_sums, BLOCK=256)
        self._prepare_enc_segment()
        state = [
            self.buffer.raw_priority,
            self.buffer.recency_weight,
            self.buffer.eff_priority,
            self.block_sums,
            self.enc_priority,
            self.enc_cursor,
            self.running_min,
            self.running_max,
            self.agent.critic.td_ms,
            self.metrics,
            self.metrics_accumulator,
            self.enc_loss_acc,
        ]
        # Capture on private stream (with internal fork/join to self.enc_stream!)
        device = self.device
        opt_snaps = [o.snapshot_state() for o in (self.critic_opt, self.encoder_opt)]
        t_snaps = [t.detach().clone() for t in state]
        rng = torch.cuda.get_rng_state(device)
        caller = torch.cuda.current_stream(device)
        cap_s = torch.cuda.Stream(device=device)
        cap_s.wait_stream(caller)
        fns = [lambda: self._run_joint_steps(1), lambda: self._run_joint_steps(self.args.critic_graph_block_size)]
        graphs = []
        try:
            with torch.cuda.stream(cap_s):
                for _ in range(3):
                    for fn in fns:
                        fn()
            cap_s.synchronize()
            if self.enc_stream is not None:
                self.enc_stream.synchronize()
            with torch.no_grad():
                for o, snap in zip((self.critic_opt, self.encoder_opt), opt_snaps):
                    o.restore_state(snap)
                for t, s in zip(state, t_snaps):
                    t.copy_(s)
            torch.cuda.set_rng_state(rng, device)
            cap_s.synchronize()
            for fn in fns:
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g, stream=cap_s):
                    fn()
                graphs.append(g)
        finally:
            cap_s.synchronize()
            if self.enc_stream is not None:
                self.enc_stream.synchronize()
            caller.wait_stream(cap_s)
        self.joint_single_graph = PacedGraph(graphs[0]) if torch.version.hip else graphs[0]
        self.joint_block_graph = PacedGraph(graphs[1]) if torch.version.hip else graphs[1]

    @torch.no_grad()
    def hard_update(self, *, refresh_policy: bool = False, refresh_norm: bool = False):
        self.critic_opt.copy_master_to_module(self.agent.critic_target)
        self.agent.critic_target.td_ms.copy_(self.agent.critic.td_ms)
        self.agent.fixed_encoder_target.load_state_dict(self.agent.fixed_encoder.state_dict())
        self.encoder_opt.copy_master_to_module(self.agent.fixed_encoder)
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
        _recompute_block_sums_kernel[(self.n_blocks,)](self.buffer.eff_priority, self.block_sums, BLOCK=256)
        if self.joint_single_graph is None:
            self.capture()
        self.metrics_accumulator.zero_()
        self.enc_loss_acc.zero_()
        logged_samples = 0
        remaining = num_steps
        block = self.args.critic_graph_block_size
        need_enc_snapshot = True

        while remaining > 0:
            if self.updates > 0 and self.sampled_examples >= self.next_target_update:
                self.hard_update(refresh_policy=False, refresh_norm=False)
                self.next_target_update += self.args.target_update_samples
                # Re-sync exact block_sums once per 256-step segment to prevent FP32 delta drift!
                _recompute_block_sums_kernel[(self.n_blocks,)](self.buffer.eff_priority, self.block_sums, BLOCK=256)
                need_enc_snapshot = True
            if need_enc_snapshot:
                self._prepare_enc_segment()
                need_enc_snapshot = False
            until_target = (self.next_target_update - self.sampled_examples) // self.args.critic_batch_size
            if until_target < 1:
                raise ValueError("target cadence counters must point to a future full critic update")
            count = block if min(remaining, until_target) >= block else 1
            if count > 1:
                self.joint_block_graph.replay()
            else:
                self.joint_single_graph.replay()
            logged_samples += 1
            remaining -= count
            self.updates += count
            self.sampled_examples += count * self.args.critic_batch_size

        out = self.metrics_accumulator / float(max(1, logged_samples))
        out[0] = self.enc_loss_acc / float(max(1, logged_samples))
        return out


# =============================================================================
# ACTOR: the engine's zs-distill switch and KL line search. The step direction comes from the caller.
# =============================================================================
def _fisher_product_fp16(w3_f32, stem_w_f16, obs_c, joint_c, hidden_f32_c, stem_jac_c, trunk_jac_f32, xx, yy, xy, vec64, templates):
    """speed_v1's scale-normalized FP16-trunk J'FJv without the index head (used by the distill CG only)."""
    C, M, w = obs_c.shape[0], obs_c.shape[1], stem_jac_c.shape[-1]
    S = C * M
    scale = vec64.abs().amax().clamp_min(1e-30)
    v1, b1, v2, b2, v3, b3 = split_actor(vec64 * (1.0 / scale), templates)
    d1 = F.linear(obs_c.view(S, -1), v1.half(), b1.half()) * stem_jac_c.view(S, w)
    d2 = (F.linear(joint_c.view(S, -1), v2.half(), b2.half()) + F.linear(d1, stem_w_f16)).float() * trunk_jac_f32
    dx, dy = (F.linear(hidden_f32_c.view(S, w), v3.float(), b3.float()) + F.linear(d2, w3_f32)).chunk(2, -1)
    g3 = torch.cat(((xx * dx + xy * dy) / S, (xy * dx + yy * dy) / S), -1)
    gw3 = torch.bmm(g3.view(C, M, -1).transpose(1, 2), hidden_f32_c).sum(0).double()
    g2 = (g3 @ w3_f32) * trunk_jac_f32
    g2_scale = g2.abs().amax().clamp_min(1e-30)
    g2_h = (g2 * (1.0 / g2_scale)).half()
    g1 = (g2_h @ stem_w_f16).float() * g2_scale * stem_jac_c.view(S, w).float()
    g1_scale = g1.abs().amax().clamp_min(1e-30)
    g1_h = (g1 * (1.0 / g1_scale)).half()
    gw2 = torch.bmm(g2_h.view(C, M, w).transpose(1, 2), joint_c).sum(0).double() * g2_scale.double()
    gw1 = torch.bmm(g1_h.view(C, M, w).transpose(1, 2), obs_c).sum(0).double() * g1_scale.double()
    return flat_actor((gw1, g1.sum(0).double(), gw2, g2.sum(0).double(), gw3, g3.sum(0).double())) * scale


class HWActorStep:
    """One deployed policy step per rollout: adopt the critic's encoder (KL-budgeted distill), then move along an
    externally supplied direction until the exact KL from the behavior law meets actor_kl_target."""

    def __init__(self, agent, args, device):
        self.agent, self.args, self.device = agent, args, device
        self.switch_fractions = (1.0, 0.5, 0.25, 0.125, 0.0625)
        self.parameters = tuple(agent.actor.parameters())
        self.size = sum(p.numel() for p in self.parameters)
        self.N, self.C = args.batch_size, args.fisher_chunks
        self.M, self.d, self.s_dim = self.N // self.C, agent.action_dim, agent.state_dim
        self.w, self.zs_dim = args.actor_width, args.zs_dim
        N, C, M, w, d = self.N, self.C, self.M, self.w, self.d

        def f32(*shape):
            return torch.empty(*shape, device=device, dtype=torch.float32)

        def f64(*shape):
            return torch.zeros(*shape, device=device, dtype=torch.float64)

        self.observations, self.actor_zs = f32(N, self.s_dim), f32(N, self.zs_dim)
        self.base_weights, self.rollback_weights, self.behavior_weights = (
            tuple(p.detach().clone() for p in self.parameters) for _ in range(3)
        )
        self.snapshot_parameters = tuple(agent.actor_encoder.parameters())
        self.rollback_snapshot = tuple(p.detach().clone() for p in self.snapshot_parameters)
        self.snapshot_version, self.report = 0, {}
        self.stem_w_f16, self.w3_f32 = f32(w, w).half(), f32(2 * d, w)
        self.obs_c, self.joint_c = f32(C, M, self.s_dim).half(), f32(C, M, w + self.zs_dim).half()
        self.stem_jac_c, self.hidden_f32_c, self.trunk_jac_f32 = f32(C, M, w).half(), f32(C, M, w), f32(N, w)
        self.xx_f32, self.yy_f32, self.xy_f32 = f32(N, d), f32(N, d), f32(N, d)
        self.basis_alpha, self.basis_beta = f64(N, d), f64(N, d)
        self.cg_x, self.cg_r, self.cg_p = f64(self.size), f64(self.size), f64(self.size)
        self.cg_rs, self.cg_init = f64(()), f64(())
        self.cg_active = torch.zeros((), device=device, dtype=torch.bool)
        self._kl_refs = tuple(f64(N, d) for _ in range(5))
        self._ls_dir = f32(self.size).zero_()
        self._ls_lo, self._ls_hi, self._ls_limit, self._ls_scale, self._ls_kl, self._cur_kl = (f64(()) for _ in range(6))
        self._kl_partials = f64(triton.cdiv(N, KL_BLOCK_ROWS))
        damp, tol_sq = float(args.actor_fisher_damping), float(args.actor_cg_tolerance) ** 2

        def cg_step(x, r, p, rs, init, active):
            fv = _fisher_product_fp16(
                self.w3_f32, self.stem_w_f16, self.obs_c, self.joint_c, self.hidden_f32_c, self.stem_jac_c,
                self.trunk_jac_f32, self.xx_f32, self.yy_f32, self.xy_f32, p, self.base_weights,
            )
            product = fv + damp * p
            curvature = p @ product
            run = active & torch.isfinite(curvature) & (curvature > 0)
            step = torch.where(run, rs / torch.where(run, curvature, 1.0), 0.0)
            nx = x + torch.where(run, step * p, 0.0)
            nr = r - torch.where(run, step * product, 0.0)
            nrs = nr @ nr
            keep = run & (nrs > tol_sq * init)
            return nx, nr, torch.where(keep, nr + (nrs / rs.clamp_min(1e-300)) * p, 0.0), nrs, keep

        def candidate_shapes(delta, scale):
            parts = split_actor(delta, self.parameters)
            w1, b1, w2, b2, w3, b3 = (base + scale.float() * part for base, part in zip(self.rollback_weights, parts))
            joint = torch.cat((torch.tanh(F.linear(self.observations, w1, b1)), self.actor_zs), -1)
            return beta_shapes(F.linear(torch.tanh(F.linear(joint, w2, b2)), w3, b3), agent.actor.beta_head)

        def current_shapes():
            return agent.policy(self.observations, self.actor_zs)

        wrap = graph_compile if args.compile else (lambda fn: fn)
        self.cg_step_fn, self.candidate_shapes_fn, self.current_shapes_fn = wrap(cg_step), wrap(candidate_shapes), wrap(current_shapes)
        self.graphs = None

    # -- basis and references -------------------------------------------------
    @torch.no_grad()
    def _set_kl_reference(self, old_alpha, old_beta):
        a, b = old_alpha.double(), old_beta.double()
        total = torch.digamma(a + b)
        values = (a, b, torch.lgamma(a) + torch.lgamma(b) - torch.lgamma(a + b), torch.digamma(a) - total, torch.digamma(b) - total)
        for buffer, value in zip(self._kl_refs, values):
            buffer.copy_(value)

    @torch.no_grad()
    def _load_basis(self, *, encoder=True):
        if encoder:
            self.actor_zs.copy_(self.agent.actor_encoder.zs(self.observations))
        actor, C, M = self.agent.actor, self.C, self.M
        for saved, p in zip(self.base_weights, self.parameters):
            saved.copy_(p)
        self.stem_w_f16.copy_(self.base_weights[2][:, : self.w])
        self.w3_f32.copy_(self.base_weights[4])
        stem = actor.stem(self.observations)
        joint = torch.cat((stem, self.actor_zs), -1)
        hidden = actor.trunk(joint)
        logits = actor.head(hidden)
        alpha, beta = (x.double() for x in beta_shapes(logits, actor.beta_head))
        self.basis_alpha.copy_(alpha)
        self.basis_beta.copy_(beta)
        common = -torch.polygamma(1, alpha + beta)
        metric = _logit_metric(logits, actor.beta_head, torch.polygamma(1, alpha) + common, torch.polygamma(1, beta) + common, common)
        for buffer, value in zip((self.xx_f32, self.yy_f32, self.xy_f32), metric):
            buffer.copy_(value)
        self.hidden_f32_c.copy_(hidden.view(C, M, self.w))
        self.trunk_jac_f32.copy_(1.0 - hidden.square())
        self.joint_c.copy_(joint.view(C, M, -1))
        self.stem_jac_c.copy_((1.0 - stem.square()).view(C, M, self.w))

    @torch.no_grad()
    def _kl_descent(self):
        a, b = self._kl_refs[:2]
        alpha, beta = self.basis_alpha, self.basis_beta
        old_total, total = torch.digamma(a + b), torch.digamma(alpha + beta)
        ga = -(torch.digamma(alpha) - total - torch.digamma(a) + old_total) / self.N
        gb = -(torch.digamma(beta) - total - torch.digamma(b) + old_total) / self.N
        with torch.enable_grad():
            shapes = beta_shapes(self.agent.actor(self.observations, self.actor_zs), self.agent.actor.beta_head)
            grads = torch.autograd.grad(shapes, self.parameters, (ga.float(), gb.float()))
        return flat_actor(grads).double()

    # -- captured graphs ------------------------------------------------------
    @torch.no_grad()
    def _cg_block(self):
        for _ in range(self.args.actor_cg_block_size):
            state = (self.cg_x, self.cg_r, self.cg_p, self.cg_rs)
            *new, keep = self.cg_step_fn(*state, self.cg_init, self.cg_active)
            for buffer, value in zip(state, new):
                buffer.copy_(value)
            self.cg_active.copy_(keep)

    @torch.no_grad()
    def _candidate(self, scale):
        return beta_kl_mean(*self.candidate_shapes_fn(self._ls_dir, scale), *self._kl_refs, self._kl_partials)

    @torch.no_grad()
    def _bisect(self):
        for _ in range(self.args.actor_kl_refinements):
            middle = 0.5 * (self._ls_lo + self._ls_hi)
            measured = self._candidate(middle)
            ok = torch.isfinite(measured) & (measured <= self._ls_limit)
            low, high = torch.where(ok, middle, self._ls_lo), torch.where(ok, self._ls_hi, middle)
            self._ls_lo.copy_(low)
            self._ls_hi.copy_(high)

    @torch.no_grad()
    def _probe(self):
        self._ls_kl.copy_(self._candidate(self._ls_scale))

    @torch.no_grad()
    def _current(self):
        self._cur_kl.copy_(beta_kl_mean(*self.current_shapes_fn(), *self._kl_refs, self._kl_partials))

    def capture(self):
        self.graphs = capture_steps(
            [self._cg_block, self._bisect, self._probe, self._current], optimizers=[],
            state_tensors=[self.cg_x, self.cg_r, self.cg_p, self.cg_rs, self.cg_init, self.cg_active,
                           self._ls_dir, self._ls_lo, self._ls_hi, self._ls_limit, self._ls_scale, self._ls_kl, self._cur_kl],
        )

    def current_kl(self):
        self.graphs[3].replay()
        return float(self._cur_kl.item())

    def candidate_kl(self, scale):
        self._ls_scale.fill_(scale)
        self.graphs[2].replay()
        return float(self._ls_kl.item())

    @torch.no_grad()
    def _solve_distill(self, gradient):
        self.cg_x.zero_()
        self.cg_r.copy_(gradient)
        self.cg_p.copy_(gradient)
        self.cg_init.copy_(gradient @ gradient)
        self.cg_rs.copy_(self.cg_init)
        self.cg_active.copy_(self.cg_init > 0)
        block = self.args.actor_cg_block_size
        for _ in range(max(1, (self.args.zs_distill_cg_iterations + block - 1) // block)):
            self.graphs[0].replay()
        return self.cg_x

    # -- phases ---------------------------------------------------------------
    @torch.no_grad()
    def begin(self, observations, old_alpha, old_beta, encoder_version):
        """Anchor at the behavior law and switch the actor's encoder. Returns the KL already spent."""
        self.observations.copy_(observations)
        self.obs_c.copy_(self.observations.view(self.C, self.M, self.s_dim))
        self._load_basis()
        self._set_kl_reference(old_alpha, old_beta)
        if self.graphs is None:
            self.capture()
        limit = self.args.actor_kl_target - self.args.actor_kl_margin
        initial = self.current_kl()
        if not math.isfinite(initial) or initial > limit:
            raise ValueError(f"stored behavior law outside KL budget at init: {initial:.6f} > {limit:.6f}")
        for saved, p in zip(self.behavior_weights, self.parameters):
            saved.copy_(p)
        before, after, steps, tau = self._distill_switch(min(limit, self.args.zs_distill_budget))
        if tau:
            self.snapshot_version = encoder_version
        for saved, p in zip(self.rollback_weights, self.parameters):
            saved.copy_(p)
        self.start_kl = after if tau else 0.0
        self.report = {
            "zs_distill_kl_before": before, "zs_distill_kl_after": after, "zs_distill_steps": steps, "zs_distill_tau": tau,
            "zs_snapshot_lag": encoder_version - self.snapshot_version,
        }

    @torch.no_grad()
    def _distill_switch(self, limit):
        for saved, p in zip(self.rollback_snapshot, self.snapshot_parameters):
            saved.copy_(p)
        first, last = math.nan, math.nan
        for tau in self.switch_fractions:
            for p, saved in zip(self.parameters, self.behavior_weights):
                p.copy_(saved)
            for p, old, new in zip(self.snapshot_parameters, self.rollback_snapshot, self.agent.fixed_encoder.parameters()):
                p.copy_(new if tau == 1.0 else torch.lerp(old, new, tau))
            self._load_basis()
            current = last = self.current_kl()
            first = current if math.isnan(first) else first
            if not math.isfinite(current) or current > self.args.zs_distill_max_kl:
                continue
            steps = 0
            for index in range(self.args.zs_distill_steps):
                if current <= limit * 0.25:
                    break
                for saved, p in zip(self.rollback_weights, self.parameters):
                    saved.copy_(p)
                if index:
                    self._load_basis(encoder=False)
                direction = self._solve_distill(self._kl_descent())
                self._ls_dir.copy_(direction)
                scale = 1.0
                for _ in range(self.args.actor_kl_backtracks):
                    measured = self.candidate_kl(scale)
                    if math.isfinite(measured) and measured < current:
                        break
                    scale *= 0.5
                else:
                    break
                self._set_candidate(direction, scale)
                current = measured
                steps += 1
            last = current
            if math.isfinite(current) and current <= limit:
                self._load_basis(encoder=False)
                return first, current, steps, tau
        for p, saved in zip(self.parameters, self.behavior_weights):
            p.copy_(saved)
        for p, saved in zip(self.snapshot_parameters, self.rollback_snapshot):
            p.copy_(saved)
        self._load_basis()
        return first, last, 0, 0.0

    @torch.no_grad()
    def _set_candidate(self, direction, scale):
        for p, base, tangent in zip(self.parameters, self.rollback_weights, split_actor(direction, self.parameters)):
            p.copy_(base + scale * tangent.to(p.dtype))

    @torch.no_grad()
    def finish(self, direction, quadratic):
        """Move along ``direction`` (flat, parameter order) until KL(behavior || new) reaches the target."""
        limit = self.args.actor_kl_target - self.args.actor_kl_margin
        budget = limit - self.start_kl
        if not (math.isfinite(quadratic) and quadratic > 0 and budget > 0):
            raise FloatingPointError(f"invalid policy step: quadratic {quadratic}, budget {budget}")
        self._ls_dir.copy_(direction)
        proposed, feasible, upper = math.sqrt(2.0 * budget / quadratic), None, None
        for _ in range(self.args.actor_kl_backtracks):
            measured = self.candidate_kl(proposed)
            if math.isfinite(measured) and measured <= limit:
                feasible = proposed
                break
            upper = proposed
            excess = measured - self.start_kl
            proposed *= min(0.9, math.sqrt(budget / excess)) if math.isfinite(measured) and excess > 0 else 0.5
        if feasible is not None and upper is None:
            for _ in range(4):
                proposed = feasible * 2.0
                measured = self.candidate_kl(proposed)
                if not math.isfinite(measured) or measured > limit:
                    upper = proposed
                    break
                feasible = proposed
        if feasible is not None and upper is not None:
            self._ls_lo.fill_(feasible)
            self._ls_hi.fill_(upper)
            self._ls_limit.fill_(limit)
            self.graphs[1].replay()
            feasible = float(self._ls_lo.item())
        self._set_candidate(direction, feasible or 0.0)
        self.report.update(accepted_scale=feasible or 0.0, joint_kl=self.current_kl(), start_kl=self.start_kl)

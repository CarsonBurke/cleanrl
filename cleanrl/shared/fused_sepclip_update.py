"""Fused Triton forward+backward of the SepClip PPO loss for residual SiTU-GLU trunks.

Why
---
The SepClip control update (two residual SiTU-GLU trunks, width 64, Beta head,
16k-row batches) is ~150 kernels per optimizer step: 14 forward GEMMs, ~26
backward GEMMs, and Inductor's elementwise/normalization/reduction kernels
between them. On the ROCm R9700 the step is bound by kernel count and by the
skinny K=16384 weight-gradient GEMMs, not by FLOPs (~1.4 GFLOP per step).
Here one program owns ``BLOCK`` rows of one trunk and carries them through the
whole forward, the per-row loss gradient and the whole backward in registers,
then writes its partial weight gradients; a fixed-order sum over programs
finishes the reduction. That is 2 trunk kernels + a handful of torch reductions
per step instead of ~150 kernels.

Semantics
---------
Computes exactly the loss of ``ppo_loss`` in the SepClip trainers (clipped
asymmetric PPO on native Beta samples, optional advantage normalization and
value clipping, ``ent_coef == 0``) and its gradient with respect to every trunk
parameter. FP32 throughout (``tl.dot`` with IEEE precision); rounding order
differs from autograd/BLAS, so results match to FP32 tolerance, not bitwise
(``tests/test_fused_sepclip_update.py``). Deterministic: no atomics, partial
gradients are summed in a fixed order.

Contract: trunks are ``ResidualMLP``s with SiTU-GLU stages
(``first[0]``/``second[0]`` with bias-free ``gate``/``up``/``down``), a biased
``head[0]`` Linear and ``readout_gain``; hidden width 64, gate width <= 64,
observation dim <= 32, actor output 2 * action_dim with action_dim <= 16.
"""

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

# Per-trunk flat gradient layout (kernel order, not ``trunk.parameters()`` order).
_PARAM_NAMES = ("first.0.gate.weight", "first.0.up.weight", "first.0.down.weight",
                "second.0.gate.weight", "second.0.up.weight", "second.0.down.weight",
                "head.0.weight", "head.0.bias", "readout_gain")


@triton.jit
def _digamma(x):
    """psi(x) for x >= 1: six recurrence steps, then the asymptotic series."""
    acc = tl.zeros_like(x)
    for _ in tl.static_range(6):
        acc -= 1.0 / x
        x += 1.0
    inv = 1.0 / x
    inv2 = inv * inv
    series = inv2 * (1.0 / 12 - inv2 * (1.0 / 120 - inv2 * (1.0 / 252 - inv2 * (1.0 / 240 - inv2 * (1.0 / 132)))))
    return acc + tl.log(x) - 0.5 * inv - series


@triton.jit
def _load_t(ptr, n_out, n_in, IN: tl.constexpr, OUT: tl.constexpr):
    """[IN, OUT] tile of W^T for row-major W[n_out, n_in], zero padded."""
    k = tl.arange(0, IN)[:, None]
    n = tl.arange(0, OUT)[None, :]
    return tl.load(ptr + n * n_in + k, mask=(k < n_in) & (n < n_out), other=0.0)


@triton.jit
def _load(ptr, n_out, n_in, OUT: tl.constexpr, IN: tl.constexpr):
    """[OUT, IN] tile of row-major W[n_out, n_in], zero padded."""
    n = tl.arange(0, OUT)[:, None]
    k = tl.arange(0, IN)[None, :]
    return tl.load(ptr + n * n_in + k, mask=(n < n_out) & (k < n_in), other=0.0)


@triton.jit
def _store_grad(ptr, grad, n_out, n_in, OUT: tl.constexpr, IN: tl.constexpr):
    n = tl.arange(0, OUT)[:, None]
    k = tl.arange(0, IN)[None, :]
    tl.store(ptr + n * n_in + k, grad, mask=(n < n_out) & (k < n_in))


@triton.jit
def _situ(g, u):
    """SiTU-GLU product and its partial derivatives in g and u."""
    tg = libdevice.tanh(g / 4.0)
    tu = libdevice.tanh(u / 25.0)
    sig = tl.sigmoid(g)
    cg = 4.0 * tg
    cu = 25.0 * tu
    s = cg * sig * cu
    ds_dg = cu * ((1.0 - tg * tg) * sig + cg * sig * (1.0 - sig))
    ds_du = cg * sig * (1.0 - tu * tu)
    return s, ds_dg, ds_du


@triton.jit
def _unit(y):
    """F.normalize(y, dim=-1): y / max(||y||, 1e-12); returns (unit, clamped norm, unclamped mask)."""
    norm = tl.sqrt(tl.sum(y * y, axis=1))[:, None]
    clamped = tl.maximum(norm, 1e-12)
    return y / clamped, clamped, norm > 1e-12


@triton.jit
def _unit_backward(unit, clamped, live, d_unit):
    proj = tl.sum(unit * d_unit, axis=1)[:, None]
    return tl.where(live, d_unit - unit * proj, d_unit) / clamped


@triton.jit
def _dot(a, b):
    return tl.dot(a, b, input_precision="ieee")


@triton.jit
def _trunk_forward(x, w_ptrs, obs_dim, gate_dim,
                   OBS: tl.constexpr, GATE: tl.constexpr, WIDTH: tl.constexpr):
    g1w, u1w, d1w, g2w, u2w, d2w = w_ptrs
    g1 = _dot(x, _load_t(g1w, gate_dim, obs_dim, OBS, GATE))
    u1 = _dot(x, _load_t(u1w, gate_dim, obs_dim, OBS, GATE))
    s1, _, _ = _situ(g1, u1)
    h, n1, live1 = _unit(_dot(s1, _load_t(d1w, WIDTH, gate_dim, GATE, WIDTH)))
    z = 8.0 * h
    g2 = _dot(z, _load_t(g2w, gate_dim, WIDTH, WIDTH, GATE))
    u2 = _dot(z, _load_t(u2w, gate_dim, WIDTH, WIDTH, GATE))
    s2, _, _ = _situ(g2, u2)
    b, n2, live2 = _unit(_dot(s2, _load_t(d2w, WIDTH, gate_dim, GATE, WIDTH)))
    m, nr, liver = _unit(h + b)
    return g1, u1, s1, h, n1, live1, z, g2, u2, s2, b, n2, live2, m, nr, liver


@triton.jit
def _trunk_backward(x, fwd, dq, w_ptrs, g_ptrs, obs_dim, gate_dim,
                    OBS: tl.constexpr, GATE: tl.constexpr, WIDTH: tl.constexpr):
    """Backpropagate dL/dq (q = 8 m) and store this block's weight gradients."""
    g1, u1, s1, h, n1, live1, z, g2, u2, s2, b, n2, live2, m, nr, liver = fwd
    g1w, u1w, d1w, g2w, u2w, d2w = w_ptrs
    g1g, u1g, d1g, g2g, u2g, d2g = g_ptrs
    dr = _unit_backward(m, nr, liver, 8.0 * dq)
    dy2 = _unit_backward(b, n2, live2, dr)
    _store_grad(d2g, _dot(tl.trans(dy2), s2), WIDTH, gate_dim, WIDTH, GATE)
    ds2 = _dot(dy2, _load(d2w, WIDTH, gate_dim, WIDTH, GATE))
    _, dsg2, dsu2 = _situ(g2, u2)
    dg2 = ds2 * dsg2
    du2 = ds2 * dsu2
    _store_grad(g2g, _dot(tl.trans(dg2), z), gate_dim, WIDTH, GATE, WIDTH)
    _store_grad(u2g, _dot(tl.trans(du2), z), gate_dim, WIDTH, GATE, WIDTH)
    dz = _dot(dg2, _load(g2w, gate_dim, WIDTH, GATE, WIDTH)) + _dot(du2, _load(u2w, gate_dim, WIDTH, GATE, WIDTH))
    dh = dr + 8.0 * dz
    dy1 = _unit_backward(h, n1, live1, dh)
    _store_grad(d1g, _dot(tl.trans(dy1), s1), WIDTH, gate_dim, WIDTH, GATE)
    ds1 = _dot(dy1, _load(d1w, WIDTH, gate_dim, WIDTH, GATE))
    _, dsg1, dsu1 = _situ(g1, u1)
    _store_grad(g1g, _dot(tl.trans(ds1 * dsg1), x), gate_dim, obs_dim, GATE, OBS)
    _store_grad(u1g, _dot(tl.trans(ds1 * dsu1), x), gate_dim, obs_dim, GATE, OBS)


@triton.jit
def _head(q, w_ptr, b_ptr, gain_ptr, row0, rows, width, HEAD: tl.constexpr, WIDTH: tl.constexpr):
    """Rows [row0, row0 + rows) of the readout: gain * (q W^T + bias), as an [M, HEAD] tile."""
    col = tl.arange(0, HEAD)
    live = col < rows
    pre = _dot(q, _load_t(w_ptr + row0 * width, rows, width, WIDTH, HEAD))
    pre += tl.load(b_ptr + row0 + col, mask=live, other=0.0)[None, :]
    gain = tl.load(gain_ptr + row0 + col, mask=live, other=0.0)[None, :]
    return pre, gain


@triton.jit
def _head_backward(d_out, pre, gain, q, wg_ptr, bg_ptr, gg_ptr, row0, rows, width,
                   HEAD: tl.constexpr, WIDTH: tl.constexpr):
    """Store head/gain gradients for these output rows; return d_out's contribution to dq."""
    col = tl.arange(0, HEAD)
    live = col < rows
    tl.store(gg_ptr + row0 + col, tl.sum(d_out * pre, axis=0), mask=live)
    d_pre = d_out * gain
    tl.store(bg_ptr + row0 + col, tl.sum(d_pre, axis=0), mask=live)
    _store_grad(wg_ptr + row0 * width, _dot(tl.trans(d_pre), q), rows, width, HEAD, WIDTH)
    return d_pre


@triton.jit
def _softplus(x):
    return tl.where(x > 20.0, x, libdevice.log1p(tl.exp(x)))


@triton.jit
def _actor_kernel(
    obs_ptr, native_ptr, old_logp_ptr, adv_ptr, index_ptr, log_scale_ptr, adv_stats_ptr,
    g1w, u1w, d1w, g2w, u2w, d2w, hw, hb, gain,
    grad_ptr, metric_ptr,
    obs_dim, gate_dim, act_dim, param_count, inv_rows, clip_low, clip_high,
    NORM_ADV: tl.constexpr, BLOCK: tl.constexpr, OBS: tl.constexpr, GATE: tl.constexpr,
    WIDTH: tl.constexpr, ACT: tl.constexpr,
):
    pid = tl.program_id(0)
    rows = pid * BLOCK + tl.arange(0, BLOCK)
    index = tl.load(index_ptr + rows)
    obs_col = tl.arange(0, OBS)[None, :]
    x = tl.load(obs_ptr + index[:, None] * obs_dim + obs_col, mask=obs_col < obs_dim, other=0.0)
    w_ptrs = (g1w, u1w, d1w, g2w, u2w, d2w)
    fwd = _trunk_forward(x, w_ptrs, obs_dim, gate_dim, OBS, GATE, WIDTH)
    q = 8.0 * fwd[13]
    pre_a, gain_a = _head(q, hw, hb, gain, 0, act_dim, WIDTH, ACT, WIDTH)
    pre_b, gain_b = _head(q, hw, hb, gain, act_dim, act_dim, WIDTH, ACT, WIDTH)
    logit_a = gain_a * pre_a
    logit_b = gain_b * pre_b
    alpha = _softplus(logit_a) + 1.0
    beta = _softplus(logit_b) + 1.0
    act_col = tl.arange(0, ACT)[None, :]
    act_live = act_col < act_dim
    a = tl.load(native_ptr + index[:, None] * act_dim + act_col, mask=act_live, other=0.5)
    total = alpha + beta
    lg_ab = libdevice.lgamma(alpha) + libdevice.lgamma(beta) - libdevice.lgamma(total)
    log_a = tl.log(a)
    log_b = tl.log(1.0 - a)
    log_scale = tl.load(log_scale_ptr + act_col, mask=act_live, other=0.0)
    logp_terms = (alpha - 1.0) * log_a + (beta - 1.0) * log_b - lg_ab - log_scale
    logp = tl.sum(tl.where(act_live, logp_terms, 0.0), axis=1)
    psi_a, psi_b, psi_t = _digamma(alpha), _digamma(beta), _digamma(total)
    entropy_terms = lg_ab - (alpha - 1.0) * psi_a - (beta - 1.0) * psi_b + (total - 2.0) * psi_t + log_scale
    entropy = tl.sum(tl.where(act_live, entropy_terms, 0.0), axis=1)

    logratio = logp - tl.load(old_logp_ptr + index)
    ratio = tl.exp(logratio)
    adv = tl.load(adv_ptr + index)
    if NORM_ADV:
        adv = (adv - tl.load(adv_stats_ptr)) / (tl.load(adv_stats_ptr + 1) + 1e-8)
    in_bounds = (ratio >= 1.0 - clip_low) & (ratio <= 1.0 + clip_high)
    clipped_ratio = tl.minimum(tl.maximum(ratio, 1.0 - clip_low), 1.0 + clip_high)
    loss1 = -adv * ratio
    loss2 = -adv * clipped_ratio
    # torch.max splits the gradient evenly at ties.
    d1 = -adv
    d2 = tl.where(in_bounds, -adv, 0.0)
    d_ratio = tl.where(loss1 > loss2, d1, tl.where(loss1 < loss2, d2, 0.5 * (d1 + d2)))
    d_logp = (d_ratio * ratio * inv_rows)[:, None]

    # softplus'(x) = sigmoid(x); torch's threshold branch has derivative 1.
    d_logit_a = d_logp * (log_a - psi_a + psi_t) * tl.where(logit_a > 20.0, 1.0, tl.sigmoid(logit_a))
    d_logit_b = d_logp * (log_b - psi_b + psi_t) * tl.where(logit_b > 20.0, 1.0, tl.sigmoid(logit_b))
    d_logit_a = tl.where(act_live, d_logit_a, 0.0)
    d_logit_b = tl.where(act_live, d_logit_b, 0.0)
    grads = grad_ptr + pid * param_count
    o1 = gate_dim * obs_dim
    o2 = 2 * o1
    o3 = o2 + WIDTH * gate_dim
    o4 = o3 + gate_dim * WIDTH
    o5 = o4 + gate_dim * WIDTH
    o6 = o5 + WIDTH * gate_dim
    o7 = o6 + 2 * act_dim * WIDTH
    o8 = o7 + 2 * act_dim
    d_pre_a = _head_backward(d_logit_a, pre_a, gain_a, q, grads + o6, grads + o7, grads + o8,
                             0, act_dim, WIDTH, ACT, WIDTH)
    d_pre_b = _head_backward(d_logit_b, pre_b, gain_b, q, grads + o6, grads + o7, grads + o8,
                             act_dim, act_dim, WIDTH, ACT, WIDTH)
    dq = (_dot(d_pre_a, _load(hw, act_dim, WIDTH, ACT, WIDTH))
          + _dot(d_pre_b, _load(hw + act_dim * WIDTH, act_dim, WIDTH, ACT, WIDTH)))
    g_ptrs = (grads, grads + o1, grads + o2, grads + o3, grads + o4, grads + o5)
    _trunk_backward(x, fwd, dq, w_ptrs, g_ptrs, obs_dim, gate_dim, OBS, GATE, WIDTH)

    out = metric_ptr + pid * 5
    tl.store(out, tl.sum(tl.maximum(loss1, loss2), axis=0))
    tl.store(out + 1, tl.sum(entropy, axis=0))
    tl.store(out + 2, tl.sum(-logratio, axis=0))
    tl.store(out + 3, tl.sum((ratio - 1.0) - logratio, axis=0))
    tl.store(out + 4, tl.sum(((ratio < 1.0 - clip_low) | (ratio > 1.0 + clip_high)).to(tl.float32), axis=0))


@triton.jit
def _critic_kernel(
    obs_ptr, return_ptr, old_value_ptr, index_ptr,
    g1w, u1w, d1w, g2w, u2w, d2w, hw, hb, gain,
    grad_ptr, metric_ptr,
    obs_dim, gate_dim, param_count, value_scale, clip_coef,
    CLIP_VLOSS: tl.constexpr, BLOCK: tl.constexpr, OBS: tl.constexpr, GATE: tl.constexpr,
    WIDTH: tl.constexpr, HEAD: tl.constexpr,
):
    pid = tl.program_id(0)
    rows = pid * BLOCK + tl.arange(0, BLOCK)
    index = tl.load(index_ptr + rows)
    obs_col = tl.arange(0, OBS)[None, :]
    x = tl.load(obs_ptr + index[:, None] * obs_dim + obs_col, mask=obs_col < obs_dim, other=0.0)
    w_ptrs = (g1w, u1w, d1w, g2w, u2w, d2w)
    fwd = _trunk_forward(x, w_ptrs, obs_dim, gate_dim, OBS, GATE, WIDTH)
    q = 8.0 * fwd[13]
    pre, gain_v = _head(q, hw, hb, gain, 0, 1, WIDTH, HEAD, WIDTH)
    value = tl.sum(gain_v * pre, axis=1)  # padded columns have zero gain
    returns = tl.load(return_ptr + index)
    error = value - returns
    unclipped = error * error
    if CLIP_VLOSS:
        old = tl.load(old_value_ptr + index)
        delta = value - old
        clipped_value = old + tl.minimum(tl.maximum(delta, -clip_coef), clip_coef)
        clipped = (clipped_value - returns) * (clipped_value - returns)
        d_unclipped = 2.0 * error
        d_clipped = tl.where((delta >= -clip_coef) & (delta <= clip_coef), 2.0 * (clipped_value - returns), 0.0)
        d_value = tl.where(unclipped > clipped, d_unclipped,
                           tl.where(unclipped < clipped, d_clipped, 0.5 * (d_unclipped + d_clipped)))
        row_loss = tl.maximum(unclipped, clipped)
    else:
        d_value = 2.0 * error
        row_loss = unclipped
    col = tl.arange(0, HEAD)[None, :]
    d_out = tl.where(col < 1, (value_scale * d_value)[:, None], 0.0)
    grads = grad_ptr + pid * param_count
    o1 = gate_dim * obs_dim
    o2 = 2 * o1
    o3 = o2 + WIDTH * gate_dim
    o4 = o3 + gate_dim * WIDTH
    o5 = o4 + gate_dim * WIDTH
    o6 = o5 + WIDTH * gate_dim
    o7 = o6 + WIDTH
    o8 = o7 + 1
    d_pre = _head_backward(d_out, pre, gain_v, q, grads + o6, grads + o7, grads + o8, 0, 1, WIDTH, HEAD, WIDTH)
    dq = _dot(d_pre, _load(hw, 1, WIDTH, HEAD, WIDTH))
    g_ptrs = (grads, grads + o1, grads + o2, grads + o3, grads + o4, grads + o5)
    _trunk_backward(x, fwd, dq, w_ptrs, g_ptrs, obs_dim, gate_dim, OBS, GATE, WIDTH)
    tl.store(metric_ptr + pid, tl.sum(row_loss, axis=0))


def _trunk_tensors(trunk):
    named = dict(trunk.named_parameters())
    if set(named) != set(_PARAM_NAMES):
        raise ValueError(f"unsupported trunk parameters {tuple(named)}")
    return tuple(named[name] for name in _PARAM_NAMES)


class FusedSepClipLoss:
    """Callable ``(observations, native, old_logprobs, advantages, returns, old_values, indices)
    -> (loss, metrics)`` matching ``ppo_loss`` of the SepClip trainers.

    The data tensors are full rollout buffers; ``indices`` selects the minibatch
    rows (length a multiple of ``block``). ``loss.backward()`` deposits the fused
    gradients into the trunk parameters, so it slots into the usual
    ``backward`` / clip / ``optimizer.step`` sequence (and into
    :class:`cleanrl.shared.cuda_update.CudaGraphUpdate`). ``metrics`` is the
    trainers' ``(pg_loss, v_loss, entropy, old_approx_kl, approx_kl, clipfrac)``.
    """

    def __init__(self, agent, *, clip_coef, clip_coef_upper, vf_coef, norm_adv, clip_vloss,
                 ent_coef=0.0, block=16, num_warps=4):
        if ent_coef != 0.0:
            raise ValueError("the fused SepClip loss supports ent_coef == 0 only")
        self.actor_params = _trunk_tensors(agent.actor)
        self.critic_params = _trunk_tensors(agent.critic)
        gate, obs_dim = self.actor_params[0].shape
        width = self.actor_params[2].shape[0]
        act_dim = agent.action_dim
        if width != 64 or gate > 64 or obs_dim > 32 or act_dim > 16 or tuple(self.critic_params[0].shape) != (gate, obs_dim):
            raise ValueError("unsupported trunk shapes for the fused SepClip loss")
        if self.actor_params[6].shape[0] != 2 * act_dim or self.critic_params[6].shape[0] != 1:
            raise ValueError("actor head must emit 2 * action_dim, critic head 1")
        self.agent = agent
        self.obs_dim, self.gate_dim, self.act_dim = obs_dim, gate, act_dim
        self.obs_pad = max(16, triton.next_power_of_2(obs_dim))
        self.act_pad = max(16, triton.next_power_of_2(act_dim))
        self.clip_low, self.clip_high = float(clip_coef), float(clip_coef_upper)
        self.vf_coef, self.norm_adv, self.clip_vloss = float(vf_coef), bool(norm_adv), bool(clip_vloss)
        self.block, self.num_warps = int(block), int(num_warps)
        self.actor_count = sum(p.numel() for p in self.actor_params)
        self.critic_count = sum(p.numel() for p in self.critic_params)

    def __call__(self, observations, native, old_logprobs, advantages, returns, old_values, indices):
        return _FusedLoss.apply(self, observations, native, old_logprobs, advantages, returns,
                                old_values, indices, *self.actor_params, *self.critic_params)

    def compute(self, observations, native, old_logprobs, advantages, returns, old_values, indices):
        """Loss, metrics and flat per-trunk gradients, without autograd."""
        rows = indices.numel()
        if rows % self.block:
            raise ValueError(f"minibatch rows {rows} must be a multiple of block {self.block}")
        programs = rows // self.block
        device = observations.device
        if self.norm_adv:
            selected = advantages[indices]
            adv_stats = torch.stack((selected.mean(), selected.std()))
        else:
            adv_stats = advantages  # unused placeholder pointer
        actor_partial = torch.empty(programs, self.actor_count, device=device)
        critic_partial = torch.empty(programs, self.critic_count, device=device)
        actor_metrics = torch.empty(programs, 5, device=device)
        critic_metrics = torch.empty(programs, device=device)
        inv_rows = 1.0 / rows
        _actor_kernel[(programs,)](
            observations, native, old_logprobs, advantages, indices, self.agent.log_action_scale, adv_stats,
            *self.actor_params, actor_partial, actor_metrics,
            self.obs_dim, self.gate_dim, self.act_dim, self.actor_count, inv_rows,
            self.clip_low, self.clip_high,
            NORM_ADV=self.norm_adv, BLOCK=self.block, OBS=self.obs_pad, GATE=64, WIDTH=64, ACT=self.act_pad,
            num_warps=self.num_warps,
        )
        _critic_kernel[(programs,)](
            observations, returns, old_values, indices,
            *self.critic_params, critic_partial, critic_metrics,
            self.obs_dim, self.gate_dim, self.critic_count, 0.5 * self.vf_coef * inv_rows, self.clip_low,
            CLIP_VLOSS=self.clip_vloss, BLOCK=self.block, OBS=self.obs_pad, GATE=64, WIDTH=64, HEAD=16,
            num_warps=self.num_warps,
        )
        sums = actor_metrics.sum(0) * inv_rows
        v_loss = 0.5 * critic_metrics.sum() * inv_rows
        pg_loss = sums[0]
        loss = pg_loss + self.vf_coef * v_loss
        metrics = torch.stack((pg_loss, v_loss, sums[1], sums[2], sums[3], sums[4]))
        return loss, metrics, actor_partial.sum(0), critic_partial.sum(0)


class _FusedLoss(torch.autograd.Function):
    @staticmethod
    def forward(ctx, fused, *tensors):
        loss, metrics, actor_grad, critic_grad = fused.compute(*tensors[:7])
        ctx.flat = (actor_grad, critic_grad)
        ctx.shapes = [p.shape for p in tensors[7:]]
        ctx.mark_non_differentiable(metrics)
        return loss, metrics

    @staticmethod
    def backward(ctx, grad_loss, _grad_metrics):
        grads = []
        for flat, shapes in zip(ctx.flat, (ctx.shapes[:9], ctx.shapes[9:])):
            offset = 0
            for shape in shapes:
                count = shape.numel()
                grads.append((flat[offset:offset + count] * grad_loss).view(shape))
                offset += count
        return (None,) * 8 + tuple(grads)

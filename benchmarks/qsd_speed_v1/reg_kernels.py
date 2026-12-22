"""Register-resident prototypes: activations stay in registers as four 64-column chunks between layers, so a
layer's output chunk j = sum_i dot(x_i, W[64i:64i+64, 64j:64j+64]) (same per-element K order as the
original 64-row K loop) with no global store -> barrier -> reload round trip. Stores are kept only for the
tensors the dW kernels read."""
import triton
import triton.language as tl

from cleanrl.ppo_continuous_action_qsd_fast_ens_speed_v1 import _adam_inline


@triton.jit
def _mm4(x0, x1, x2, x3, w_ptr, ROW_STRIDE: tl.constexpr, COL0: tl.constexpr, acc):
    """acc + [x0 x1 x2 x3] @ W[0:256, COL0:COL0+64], W row-major with ROW_STRIDE (W[k, n] at k*ROW_STRIDE+n)."""
    r64 = tl.arange(0, 64)
    cols = COL0 + r64[None, :]
    acc += tl.dot(x0, tl.load(w_ptr + r64[:, None] * ROW_STRIDE + cols))
    acc += tl.dot(x1, tl.load(w_ptr + (64 + r64[:, None]) * ROW_STRIDE + cols))
    acc += tl.dot(x2, tl.load(w_ptr + (128 + r64[:, None]) * ROW_STRIDE + cols))
    acc += tl.dot(x3, tl.load(w_ptr + (192 + r64[:, None]) * ROW_STRIDE + cols))
    return acc


@triton.jit
def _mm4_t(x0, x1, x2, x3, w_ptr, ROW_STRIDE: tl.constexpr, COL0: tl.constexpr, acc):
    """acc + [x0 x1 x2 x3] @ W^T[0:256, COL0:COL0+64] for nn.Linear W [out, in] (W^T[k, n] = W[n, k])."""
    r64 = tl.arange(0, 64)
    rows = (COL0 + r64[None, :]) * ROW_STRIDE
    acc += tl.dot(x0, tl.load(w_ptr + rows + r64[:, None]))
    acc += tl.dot(x1, tl.load(w_ptr + rows + (64 + r64[:, None])))
    acc += tl.dot(x2, tl.load(w_ptr + rows + (128 + r64[:, None])))
    acc += tl.dot(x3, tl.load(w_ptr + rows + (192 + r64[:, None])))
    return acc


@triton.jit
def _elu_grad_chunk(d, p_ptr, h_ptr, out_ptr, rb, COL0: tl.constexpr):
    """dp = d * elu'(p) (elu' = 1 for p > 0 else h + 1), stored bf16 and returned bf16."""
    r64 = tl.arange(0, 64)
    offs = rb[:, None] * 256 + (COL0 + r64[None, :])
    p = tl.load(p_ptr + offs).to(tl.float32)
    h = tl.load(h_ptr + offs).to(tl.float32)
    dp = (d * tl.where(p > 0.0, 1.0, h + 1.0)).to(tl.bfloat16)
    tl.store(out_ptr + offs, dp)
    return dp


@triton.jit
def _enc_bwd_dx_fused_kernel(
    zsa3w_ptr, zsa2w_ptr, zsa1w_ptr, zs3w_ptr, zs2w_ptr,
    zp2_ptr, zh2_ptr, zp1_ptr, zh1_ptr, p3_ptr, dinv_ptr, zso_ptr, p2_ptr, h2_ptr, p1_ptr, h1_ptr,
    dpred_ptr, dzp2_out_ptr, dzp1_out_ptr, dp3_out_ptr, dp2_out_ptr, dp1_out_ptr,
    ZSA_IN_DIM: tl.constexpr,
    BLOCK_B: tl.constexpr,
):
    blk = tl.program_id(0)
    rb = blk * BLOCK_B + tl.arange(0, BLOCK_B)
    r64 = tl.arange(0, 64)
    z = tl.zeros((BLOCK_B, 64), dtype=tl.float32)

    g0 = tl.load(dpred_ptr + rb[:, None] * 256 + r64[None, :])
    g1 = tl.load(dpred_ptr + rb[:, None] * 256 + (64 + r64[None, :]))
    g2 = tl.load(dpred_ptr + rb[:, None] * 256 + (128 + r64[None, :]))
    g3 = tl.load(dpred_ptr + rb[:, None] * 256 + (192 + r64[None, :]))
    # zsa3 -> dzp2
    a0 = _elu_grad_chunk(_mm4(g0, g1, g2, g3, zsa3w_ptr, 256, 0, z), zp2_ptr, zh2_ptr, dzp2_out_ptr, rb, 0)
    a1 = _elu_grad_chunk(_mm4(g0, g1, g2, g3, zsa3w_ptr, 256, 64, z), zp2_ptr, zh2_ptr, dzp2_out_ptr, rb, 64)
    a2 = _elu_grad_chunk(_mm4(g0, g1, g2, g3, zsa3w_ptr, 256, 128, z), zp2_ptr, zh2_ptr, dzp2_out_ptr, rb, 128)
    a3 = _elu_grad_chunk(_mm4(g0, g1, g2, g3, zsa3w_ptr, 256, 192, z), zp2_ptr, zh2_ptr, dzp2_out_ptr, rb, 192)
    # zsa2 -> dzp1
    b0 = _elu_grad_chunk(_mm4(a0, a1, a2, a3, zsa2w_ptr, 256, 0, z), zp1_ptr, zh1_ptr, dzp1_out_ptr, rb, 0)
    b1 = _elu_grad_chunk(_mm4(a0, a1, a2, a3, zsa2w_ptr, 256, 64, z), zp1_ptr, zh1_ptr, dzp1_out_ptr, rb, 64)
    b2 = _elu_grad_chunk(_mm4(a0, a1, a2, a3, zsa2w_ptr, 256, 128, z), zp1_ptr, zh1_ptr, dzp1_out_ptr, rb, 128)
    b3 = _elu_grad_chunk(_mm4(a0, a1, a2, a3, zsa2w_ptr, 256, 192, z), zp1_ptr, zh1_ptr, dzp1_out_ptr, rb, 192)
    # zsa1 (zs columns) -> dzs -> AvgL1Norm backward -> dp3
    s0 = _mm4(b0, b1, b2, b3, zsa1w_ptr, ZSA_IN_DIM, 0, z)
    s1 = _mm4(b0, b1, b2, b3, zsa1w_ptr, ZSA_IN_DIM, 64, z)
    s2 = _mm4(b0, b1, b2, b3, zsa1w_ptr, ZSA_IN_DIM, 128, z)
    s3 = _mm4(b0, b1, b2, b3, zsa1w_ptr, ZSA_IN_DIM, 192, z)
    o0 = rb[:, None] * 256 + r64[None, :]
    zo0 = tl.load(zso_ptr + o0).to(tl.float32)
    zo1 = tl.load(zso_ptr + o0 + 64).to(tl.float32)
    zo2 = tl.load(zso_ptr + o0 + 128).to(tl.float32)
    zo3 = tl.load(zso_ptr + o0 + 192).to(tl.float32)
    dot_gz = (tl.sum(s0 * zo0, axis=1) + tl.sum(s1 * zo1, axis=1) + tl.sum(s2 * zo2, axis=1)
              + tl.sum(s3 * zo3, axis=1)) * (1.0 / 256.0)
    dinv = tl.load(dinv_ptr + rb)
    p30 = tl.load(p3_ptr + o0)
    p31 = tl.load(p3_ptr + o0 + 64)
    p32 = tl.load(p3_ptr + o0 + 128)
    p33 = tl.load(p3_ptr + o0 + 192)
    c0 = ((s0 - tl.where(p30 > 0.0, 1.0, tl.where(p30 < 0.0, -1.0, 0.0)) * dot_gz[:, None]) * dinv[:, None]).to(tl.bfloat16)
    c1 = ((s1 - tl.where(p31 > 0.0, 1.0, tl.where(p31 < 0.0, -1.0, 0.0)) * dot_gz[:, None]) * dinv[:, None]).to(tl.bfloat16)
    c2 = ((s2 - tl.where(p32 > 0.0, 1.0, tl.where(p32 < 0.0, -1.0, 0.0)) * dot_gz[:, None]) * dinv[:, None]).to(tl.bfloat16)
    c3 = ((s3 - tl.where(p33 > 0.0, 1.0, tl.where(p33 < 0.0, -1.0, 0.0)) * dot_gz[:, None]) * dinv[:, None]).to(tl.bfloat16)
    tl.store(dp3_out_ptr + o0, c0)
    tl.store(dp3_out_ptr + o0 + 64, c1)
    tl.store(dp3_out_ptr + o0 + 128, c2)
    tl.store(dp3_out_ptr + o0 + 192, c3)
    # zs3 -> dp2
    d0 = _elu_grad_chunk(_mm4(c0, c1, c2, c3, zs3w_ptr, 256, 0, z), p2_ptr, h2_ptr, dp2_out_ptr, rb, 0)
    d1 = _elu_grad_chunk(_mm4(c0, c1, c2, c3, zs3w_ptr, 256, 64, z), p2_ptr, h2_ptr, dp2_out_ptr, rb, 64)
    d2 = _elu_grad_chunk(_mm4(c0, c1, c2, c3, zs3w_ptr, 256, 128, z), p2_ptr, h2_ptr, dp2_out_ptr, rb, 128)
    d3 = _elu_grad_chunk(_mm4(c0, c1, c2, c3, zs3w_ptr, 256, 192, z), p2_ptr, h2_ptr, dp2_out_ptr, rb, 192)
    # zs2 -> dp1
    _elu_grad_chunk(_mm4(d0, d1, d2, d3, zs2w_ptr, 256, 0, z), p1_ptr, h1_ptr, dp1_out_ptr, rb, 0)
    _elu_grad_chunk(_mm4(d0, d1, d2, d3, zs2w_ptr, 256, 64, z), p1_ptr, h1_ptr, dp1_out_ptr, rb, 64)
    _elu_grad_chunk(_mm4(d0, d1, d2, d3, zs2w_ptr, 256, 128, z), p1_ptr, h1_ptr, dp1_out_ptr, rb, 128)
    _elu_grad_chunk(_mm4(d0, d1, d2, d3, zs2w_ptr, 256, 192, z), p1_ptr, h1_ptr, dp1_out_ptr, rb, 192)


@triton.jit
def _elu_bf16(p):
    return tl.where(p > 0.0, p, tl.exp(p) - 1.0).to(tl.bfloat16)


@triton.jit
def _ens_critic_fwd_fused_kernel(
    sa_emb_ptr, idx_ptr, tgt_ptr, prior_ptr, td_ms_ptr,
    q0w_ptr, q0b_ptr, q1w_ptr, q1b_ptr, q2w_ptr, q2b_ptr, q3w_ptr, q3b_ptr,
    sa_out_ptr, p0_out_ptr, d0inv_out_ptr, h0_out_ptr, in1_out_ptr, p1_out_ptr, h1_out_ptr, p2_out_ptr, h2_out_ptr,
    dpred_out_ptr, td_out_ptr, pred_out_ptr, tgt_out_ptr,
    inv_b, min_prio, prior_coef,
    SA_DIM: tl.constexpr, SA_EMB_DIM: tl.constexpr, BLOCK_B: tl.constexpr, NH: tl.constexpr, HAS_PRIOR: tl.constexpr,
):
    twin = tl.program_id(0)
    blk = tl.program_id(1)
    rb = blk * BLOCK_B + tl.arange(0, BLOCK_B)
    idx = tl.load(idx_ptr + rb)
    r32 = tl.arange(0, 32)
    r64 = tl.arange(0, 64)

    sa_mask = r32[None, :] < SA_DIM
    sa = tl.load(sa_emb_ptr + idx[:, None] * SA_EMB_DIM + r32[None, :], mask=sa_mask, other=0.0)
    if twin == 0:
        tl.store(sa_out_ptr + rb[:, None] * SA_DIM + r32[None, :], sa, mask=sa_mask)
    erow = sa_emb_ptr + idx[:, None] * SA_EMB_DIM + SA_DIM + r64[None, :]
    e0 = tl.load(erow)
    e1 = tl.load(erow + 64)
    e2 = tl.load(erow + 128)
    e3 = tl.load(erow + 192)
    e4 = tl.load(erow + 256)
    e5 = tl.load(erow + 320)
    e6 = tl.load(erow + 384)
    e7 = tl.load(erow + 448)

    w0 = q0w_ptr + twin * (SA_DIM * 256) + r32[:, None] * 256 + r64[None, :]
    wmask = r32[:, None] < SA_DIM
    b0 = q0b_ptr + twin * 256 + r64
    p00 = tl.dot(sa, tl.load(w0, mask=wmask, other=0.0)) + tl.load(b0).to(tl.float32)[None, :]
    p01 = tl.dot(sa, tl.load(w0 + 64, mask=wmask, other=0.0)) + tl.load(b0 + 64).to(tl.float32)[None, :]
    p02 = tl.dot(sa, tl.load(w0 + 128, mask=wmask, other=0.0)) + tl.load(b0 + 128).to(tl.float32)[None, :]
    p03 = tl.dot(sa, tl.load(w0 + 192, mask=wmask, other=0.0)) + tl.load(b0 + 192).to(tl.float32)[None, :]
    d0 = tl.maximum((tl.sum(tl.abs(p00), axis=1) + tl.sum(tl.abs(p01), axis=1) + tl.sum(tl.abs(p02), axis=1)
                     + tl.sum(tl.abs(p03), axis=1)) * (1.0 / 256.0), 1e-8)
    d0inv = 1.0 / d0
    h00 = (p00 * d0inv[:, None]).to(tl.bfloat16)
    h01 = (p01 * d0inv[:, None]).to(tl.bfloat16)
    h02 = (p02 * d0inv[:, None]).to(tl.bfloat16)
    h03 = (p03 * d0inv[:, None]).to(tl.bfloat16)

    o = twin * (256 * 256) + rb[:, None] * 256 + r64[None, :]
    tl.store(d0inv_out_ptr + twin * 256 + rb, d0inv)
    tl.store(p0_out_ptr + o, p00)
    tl.store(p0_out_ptr + o + 64, p01)
    tl.store(p0_out_ptr + o + 128, p02)
    tl.store(p0_out_ptr + o + 192, p03)
    tl.store(h0_out_ptr + o, h00)
    tl.store(h0_out_ptr + o + 64, h01)
    tl.store(h0_out_ptr + o + 128, h02)
    tl.store(h0_out_ptr + o + 192, h03)
    if twin == 0:  # dW reads q1's h0 rows from h0_out; the gathered embedding is shared by all heads
        o768 = rb[:, None] * 768 + r64[None, :]
        tl.store(in1_out_ptr + o768 + 256, e0)
        tl.store(in1_out_ptr + o768 + 320, e1)
        tl.store(in1_out_ptr + o768 + 384, e2)
        tl.store(in1_out_ptr + o768 + 448, e3)
        tl.store(in1_out_ptr + o768 + 512, e4)
        tl.store(in1_out_ptr + o768 + 576, e5)
        tl.store(in1_out_ptr + o768 + 640, e6)
        tl.store(in1_out_ptr + o768 + 704, e7)

    q1 = q1w_ptr + twin * (768 * 256)
    q1b = q1b_ptr + twin * 256 + r64
    a = _mm4(h00, h01, h02, h03, q1, 256, 0, tl.load(q1b).to(tl.float32)[None, :] + tl.zeros((BLOCK_B, 64), dtype=tl.float32))
    a = _mm4(e0, e1, e2, e3, q1 + 256 * 256, 256, 0, a)
    p10 = _mm4(e4, e5, e6, e7, q1 + 512 * 256, 256, 0, a)
    a = _mm4(h00, h01, h02, h03, q1, 256, 64, tl.load(q1b + 64).to(tl.float32)[None, :] + tl.zeros((BLOCK_B, 64), dtype=tl.float32))
    a = _mm4(e0, e1, e2, e3, q1 + 256 * 256, 256, 64, a)
    p11 = _mm4(e4, e5, e6, e7, q1 + 512 * 256, 256, 64, a)
    a = _mm4(h00, h01, h02, h03, q1, 256, 128, tl.load(q1b + 128).to(tl.float32)[None, :] + tl.zeros((BLOCK_B, 64), dtype=tl.float32))
    a = _mm4(e0, e1, e2, e3, q1 + 256 * 256, 256, 128, a)
    p12 = _mm4(e4, e5, e6, e7, q1 + 512 * 256, 256, 128, a)
    a = _mm4(h00, h01, h02, h03, q1, 256, 192, tl.load(q1b + 192).to(tl.float32)[None, :] + tl.zeros((BLOCK_B, 64), dtype=tl.float32))
    a = _mm4(e0, e1, e2, e3, q1 + 256 * 256, 256, 192, a)
    p13 = _mm4(e4, e5, e6, e7, q1 + 512 * 256, 256, 192, a)
    h10 = _elu_bf16(p10)
    h11 = _elu_bf16(p11)
    h12 = _elu_bf16(p12)
    h13 = _elu_bf16(p13)
    tl.store(p1_out_ptr + o, p10.to(tl.bfloat16))
    tl.store(p1_out_ptr + o + 64, p11.to(tl.bfloat16))
    tl.store(p1_out_ptr + o + 128, p12.to(tl.bfloat16))
    tl.store(p1_out_ptr + o + 192, p13.to(tl.bfloat16))
    tl.store(h1_out_ptr + o, h10)
    tl.store(h1_out_ptr + o + 64, h11)
    tl.store(h1_out_ptr + o + 128, h12)
    tl.store(h1_out_ptr + o + 192, h13)

    q2 = q2w_ptr + twin * (256 * 256)
    q2b = q2b_ptr + twin * 256 + r64
    p20 = _mm4(h10, h11, h12, h13, q2, 256, 0, tl.load(q2b).to(tl.float32)[None, :] + tl.zeros((BLOCK_B, 64), dtype=tl.float32))
    p21 = _mm4(h10, h11, h12, h13, q2, 256, 64, tl.load(q2b + 64).to(tl.float32)[None, :] + tl.zeros((BLOCK_B, 64), dtype=tl.float32))
    p22 = _mm4(h10, h11, h12, h13, q2, 256, 128, tl.load(q2b + 128).to(tl.float32)[None, :] + tl.zeros((BLOCK_B, 64), dtype=tl.float32))
    p23 = _mm4(h10, h11, h12, h13, q2, 256, 192, tl.load(q2b + 192).to(tl.float32)[None, :] + tl.zeros((BLOCK_B, 64), dtype=tl.float32))
    h20 = _elu_bf16(p20)
    h21 = _elu_bf16(p21)
    h22 = _elu_bf16(p22)
    h23 = _elu_bf16(p23)
    tl.store(p2_out_ptr + o, p20.to(tl.bfloat16))
    tl.store(p2_out_ptr + o + 64, p21.to(tl.bfloat16))
    tl.store(p2_out_ptr + o + 128, p22.to(tl.bfloat16))
    tl.store(p2_out_ptr + o + 192, p23.to(tl.bfloat16))
    tl.store(h2_out_ptr + o, h20)
    tl.store(h2_out_ptr + o + 64, h21)
    tl.store(h2_out_ptr + o + 128, h22)
    tl.store(h2_out_ptr + o + 192, h23)

    q3 = q3w_ptr + twin * 256 + r64
    pred = (tl.sum(h20.to(tl.float32) * tl.load(q3).to(tl.float32)[None, :], axis=1)
            + tl.sum(h21.to(tl.float32) * tl.load(q3 + 64).to(tl.float32)[None, :], axis=1)
            + tl.sum(h22.to(tl.float32) * tl.load(q3 + 128).to(tl.float32)[None, :], axis=1)
            + tl.sum(h23.to(tl.float32) * tl.load(q3 + 192).to(tl.float32)[None, :], axis=1)
            + tl.load(q3b_ptr + twin).to(tl.float32))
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


@triton.jit
def _critic_bwd_dx_fused_kernel(
    q1w_ptr, q2w_ptr, q3w_ptr, p0_ptr, d0inv_ptr, h0_ptr, p1_ptr, h1_ptr, p2_ptr, h2_ptr, dpred_ptr,
    dp2_out_ptr, dp1_out_ptr, dp0_out_ptr,
    BLOCK_B: tl.constexpr,
):
    twin = tl.program_id(0)
    blk = tl.program_id(1)
    rb = blk * BLOCK_B + tl.arange(0, BLOCK_B)
    r64 = tl.arange(0, 64)
    z = tl.zeros((BLOCK_B, 64), dtype=tl.float32)
    base = twin * (256 * 256)
    rbt = twin * 256 + rb  # twin-offset rows for the [K*256, 256] activation views

    dpred = tl.load(dpred_ptr + twin * 256 + rb).to(tl.float32)
    q3 = q3w_ptr + twin * 256 + r64
    a0 = _elu_grad_chunk(dpred[:, None] * tl.load(q3).to(tl.float32)[None, :], p2_ptr, h2_ptr, dp2_out_ptr, rbt, 0)
    a1 = _elu_grad_chunk(dpred[:, None] * tl.load(q3 + 64).to(tl.float32)[None, :], p2_ptr, h2_ptr, dp2_out_ptr, rbt, 64)
    a2 = _elu_grad_chunk(dpred[:, None] * tl.load(q3 + 128).to(tl.float32)[None, :], p2_ptr, h2_ptr, dp2_out_ptr, rbt, 128)
    a3 = _elu_grad_chunk(dpred[:, None] * tl.load(q3 + 192).to(tl.float32)[None, :], p2_ptr, h2_ptr, dp2_out_ptr, rbt, 192)

    q2 = q2w_ptr + base
    b0 = _elu_grad_chunk(_mm4_t(a0, a1, a2, a3, q2, 256, 0, z), p1_ptr, h1_ptr, dp1_out_ptr, rbt, 0)
    b1 = _elu_grad_chunk(_mm4_t(a0, a1, a2, a3, q2, 256, 64, z), p1_ptr, h1_ptr, dp1_out_ptr, rbt, 64)
    b2 = _elu_grad_chunk(_mm4_t(a0, a1, a2, a3, q2, 256, 128, z), p1_ptr, h1_ptr, dp1_out_ptr, rbt, 128)
    b3 = _elu_grad_chunk(_mm4_t(a0, a1, a2, a3, q2, 256, 192, z), p1_ptr, h1_ptr, dp1_out_ptr, rbt, 192)

    q1 = q1w_ptr + twin * (768 * 256)
    s0 = _mm4_t(b0, b1, b2, b3, q1, 256, 0, z)
    s1 = _mm4_t(b0, b1, b2, b3, q1, 256, 64, z)
    s2 = _mm4_t(b0, b1, b2, b3, q1, 256, 128, z)
    s3 = _mm4_t(b0, b1, b2, b3, q1, 256, 192, z)
    o = rbt[:, None] * 256 + r64[None, :]
    dot_gh = (tl.sum(s0 * tl.load(h0_ptr + o).to(tl.float32), axis=1)
              + tl.sum(s1 * tl.load(h0_ptr + o + 64).to(tl.float32), axis=1)
              + tl.sum(s2 * tl.load(h0_ptr + o + 128).to(tl.float32), axis=1)
              + tl.sum(s3 * tl.load(h0_ptr + o + 192).to(tl.float32), axis=1)) * (1.0 / 256.0)
    d0inv = tl.load(d0inv_ptr + rbt)
    p = tl.load(p0_ptr + o)
    tl.store(dp0_out_ptr + o, ((s0 - tl.where(p > 0.0, 1.0, tl.where(p < 0.0, -1.0, 0.0)) * dot_gh[:, None]) * d0inv[:, None]).to(tl.bfloat16))
    p = tl.load(p0_ptr + o + 64)
    tl.store(dp0_out_ptr + o + 64, ((s1 - tl.where(p > 0.0, 1.0, tl.where(p < 0.0, -1.0, 0.0)) * dot_gh[:, None]) * d0inv[:, None]).to(tl.bfloat16))
    p = tl.load(p0_ptr + o + 128)
    tl.store(dp0_out_ptr + o + 128, ((s2 - tl.where(p > 0.0, 1.0, tl.where(p < 0.0, -1.0, 0.0)) * dot_gh[:, None]) * d0inv[:, None]).to(tl.bfloat16))
    p = tl.load(p0_ptr + o + 192)
    tl.store(dp0_out_ptr + o + 192, ((s3 - tl.where(p > 0.0, 1.0, tl.where(p < 0.0, -1.0, 0.0)) * dot_gh[:, None]) * d0inv[:, None]).to(tl.bfloat16))


@triton.jit
def _bias_chunk(b_ptr, COL0: tl.constexpr, BLOCK_B: tl.constexpr):
    return tl.load(b_ptr + COL0 + tl.arange(0, 64)).to(tl.float32)[None, :] + tl.zeros((BLOCK_B, 64), dtype=tl.float32)


@triton.jit
def _enc_zs_fwd_fused_kernel(
    oano_ptr, seg_idx_ptr, cursor_ptr,
    zs1w_ptr, zs1b_ptr, zs2w_ptr, zs2b_ptr, zs3w_ptr, zs3b_ptr,
    obs_out_ptr, p1_out_ptr, h1_out_ptr, p2_out_ptr, h2_out_ptr, p3_out_ptr, dinv_out_ptr, zso_out_ptr,
    zain_out_ptr, zsnext_out_ptr,
    STEP_OFF: tl.constexpr, S_DIM: tl.constexpr, A_DIM: tl.constexpr, OANO_DIM: tl.constexpr,
    ZSA_IN_DIM: tl.constexpr, BLOCK_B: tl.constexpr,
):
    pid = tl.program_id(0)
    is_next = pid >= 16
    blk = pid - 16 if is_next else pid
    rb = blk * BLOCK_B + tl.arange(0, BLOCK_B)
    step_idx = tl.load(cursor_ptr) + STEP_OFF
    idx = tl.load(seg_idx_ptr + step_idx * 256 + rb)
    r32 = tl.arange(0, 32)
    r64 = tl.arange(0, 64)

    in_col_off = (S_DIM + A_DIM) if is_next else 0
    x_mask = r32[None, :] < S_DIM
    x = tl.load(oano_ptr + idx[:, None] * OANO_DIM + (in_col_off + r32[None, :]), mask=x_mask, other=0.0)
    if not is_next:
        tl.store(obs_out_ptr + rb[:, None] * S_DIM + r32[None, :], x, mask=x_mask)

    w1 = zs1w_ptr + r64[None, :] * S_DIM + r32[:, None]
    wm = r32[:, None] < S_DIM
    p10 = tl.dot(x, tl.load(w1, mask=wm, other=0.0)) + tl.load(zs1b_ptr + r64).to(tl.float32)[None, :]
    p11 = tl.dot(x, tl.load(w1 + 64 * S_DIM, mask=wm, other=0.0)) + tl.load(zs1b_ptr + 64 + r64).to(tl.float32)[None, :]
    p12 = tl.dot(x, tl.load(w1 + 128 * S_DIM, mask=wm, other=0.0)) + tl.load(zs1b_ptr + 128 + r64).to(tl.float32)[None, :]
    p13 = tl.dot(x, tl.load(w1 + 192 * S_DIM, mask=wm, other=0.0)) + tl.load(zs1b_ptr + 192 + r64).to(tl.float32)[None, :]
    h10 = _elu_bf16(p10)
    h11 = _elu_bf16(p11)
    h12 = _elu_bf16(p12)
    h13 = _elu_bf16(p13)
    row512 = pid * BLOCK_B + tl.arange(0, BLOCK_B)
    o512 = row512[:, None] * 256 + r64[None, :]
    o = rb[:, None] * 256 + r64[None, :]
    tl.store(h1_out_ptr + o512, h10)
    tl.store(h1_out_ptr + o512 + 64, h11)
    tl.store(h1_out_ptr + o512 + 128, h12)
    tl.store(h1_out_ptr + o512 + 192, h13)
    if not is_next:
        tl.store(p1_out_ptr + o, p10.to(tl.bfloat16))
        tl.store(p1_out_ptr + o + 64, p11.to(tl.bfloat16))
        tl.store(p1_out_ptr + o + 128, p12.to(tl.bfloat16))
        tl.store(p1_out_ptr + o + 192, p13.to(tl.bfloat16))

    p20 = _mm4_t(h10, h11, h12, h13, zs2w_ptr, 256, 0, _bias_chunk(zs2b_ptr, 0, BLOCK_B))
    p21 = _mm4_t(h10, h11, h12, h13, zs2w_ptr, 256, 64, _bias_chunk(zs2b_ptr, 64, BLOCK_B))
    p22 = _mm4_t(h10, h11, h12, h13, zs2w_ptr, 256, 128, _bias_chunk(zs2b_ptr, 128, BLOCK_B))
    p23 = _mm4_t(h10, h11, h12, h13, zs2w_ptr, 256, 192, _bias_chunk(zs2b_ptr, 192, BLOCK_B))
    h20 = _elu_bf16(p20)
    h21 = _elu_bf16(p21)
    h22 = _elu_bf16(p22)
    h23 = _elu_bf16(p23)
    tl.store(h2_out_ptr + o512, h20)
    tl.store(h2_out_ptr + o512 + 64, h21)
    tl.store(h2_out_ptr + o512 + 128, h22)
    tl.store(h2_out_ptr + o512 + 192, h23)
    if not is_next:
        tl.store(p2_out_ptr + o, p20.to(tl.bfloat16))
        tl.store(p2_out_ptr + o + 64, p21.to(tl.bfloat16))
        tl.store(p2_out_ptr + o + 128, p22.to(tl.bfloat16))
        tl.store(p2_out_ptr + o + 192, p23.to(tl.bfloat16))

    p30 = _mm4_t(h20, h21, h22, h23, zs3w_ptr, 256, 0, _bias_chunk(zs3b_ptr, 0, BLOCK_B))
    p31 = _mm4_t(h20, h21, h22, h23, zs3w_ptr, 256, 64, _bias_chunk(zs3b_ptr, 64, BLOCK_B))
    p32 = _mm4_t(h20, h21, h22, h23, zs3w_ptr, 256, 128, _bias_chunk(zs3b_ptr, 128, BLOCK_B))
    p33 = _mm4_t(h20, h21, h22, h23, zs3w_ptr, 256, 192, _bias_chunk(zs3b_ptr, 192, BLOCK_B))
    d = tl.maximum((tl.sum(tl.abs(p30), axis=1) + tl.sum(tl.abs(p31), axis=1) + tl.sum(tl.abs(p32), axis=1)
                    + tl.sum(tl.abs(p33), axis=1)) * (1.0 / 256.0), 1e-8)
    dinv = 1.0 / d
    z0 = p30 * dinv[:, None]
    z1 = p31 * dinv[:, None]
    z2 = p32 * dinv[:, None]
    z3 = p33 * dinv[:, None]
    if is_next:
        tl.store(zsnext_out_ptr + o, z0)
        tl.store(zsnext_out_ptr + o + 64, z1)
        tl.store(zsnext_out_ptr + o + 128, z2)
        tl.store(zsnext_out_ptr + o + 192, z3)
    else:
        tl.store(p3_out_ptr + o, p30)
        tl.store(p3_out_ptr + o + 64, p31)
        tl.store(p3_out_ptr + o + 128, p32)
        tl.store(p3_out_ptr + o + 192, p33)
        tl.store(dinv_out_ptr + rb, dinv)
        oz = rb[:, None] * ZSA_IN_DIM + r64[None, :]
        tl.store(zso_out_ptr + o, z0.to(tl.bfloat16))
        tl.store(zso_out_ptr + o + 64, z1.to(tl.bfloat16))
        tl.store(zso_out_ptr + o + 128, z2.to(tl.bfloat16))
        tl.store(zso_out_ptr + o + 192, z3.to(tl.bfloat16))
        tl.store(zain_out_ptr + oz, z0.to(tl.bfloat16))
        tl.store(zain_out_ptr + oz + 64, z1.to(tl.bfloat16))
        tl.store(zain_out_ptr + oz + 128, z2.to(tl.bfloat16))
        tl.store(zain_out_ptr + oz + 192, z3.to(tl.bfloat16))
        r8 = tl.arange(0, 8)
        amask = r8[None, :] < A_DIM
        act = tl.load(oano_ptr + idx[:, None] * OANO_DIM + (S_DIM + r8[None, :]), mask=amask, other=0.0)
        tl.store(zain_out_ptr + rb[:, None] * ZSA_IN_DIM + (256 + r8[None, :]), act, mask=amask)


@triton.jit
def _enc_zsa_fwd_fused_kernel(
    zain_ptr, zsnext_ptr, zsa1w_ptr, zsa1b_ptr, zsa2w_ptr, zsa2b_ptr, zsa3w_ptr, zsa3b_ptr,
    zp1_out_ptr, zh1_out_ptr, zp2_out_ptr, zh2_out_ptr, dpred_out_ptr, loss_acc_ptr,
    LOG_LOSS: tl.constexpr, A_DIM: tl.constexpr, ZSA_IN_DIM: tl.constexpr, BLOCK_B: tl.constexpr,
):
    blk = tl.program_id(0)
    rb = blk * BLOCK_B + tl.arange(0, BLOCK_B)
    r64 = tl.arange(0, 64)
    r16 = tl.arange(0, 16)
    o = rb[:, None] * 256 + r64[None, :]

    xr = zain_ptr + rb[:, None] * ZSA_IN_DIM + r64[None, :]
    x0 = tl.load(xr)
    x1 = tl.load(xr + 64)
    x2 = tl.load(xr + 128)
    x3 = tl.load(xr + 192)
    xt = tl.load(zain_ptr + rb[:, None] * ZSA_IN_DIM + (256 + r16[None, :]), mask=r16[None, :] < A_DIM, other=0.0)
    wt = zsa1w_ptr + r64[None, :] * ZSA_IN_DIM + (256 + r16[:, None])
    wtm = r16[:, None] < A_DIM
    p10 = _mm4_t(x0, x1, x2, x3, zsa1w_ptr, ZSA_IN_DIM, 0, _bias_chunk(zsa1b_ptr, 0, BLOCK_B))
    p10 += tl.dot(xt, tl.load(wt, mask=wtm, other=0.0))
    p11 = _mm4_t(x0, x1, x2, x3, zsa1w_ptr, ZSA_IN_DIM, 64, _bias_chunk(zsa1b_ptr, 64, BLOCK_B))
    p11 += tl.dot(xt, tl.load(wt + 64 * ZSA_IN_DIM, mask=wtm, other=0.0))
    p12 = _mm4_t(x0, x1, x2, x3, zsa1w_ptr, ZSA_IN_DIM, 128, _bias_chunk(zsa1b_ptr, 128, BLOCK_B))
    p12 += tl.dot(xt, tl.load(wt + 128 * ZSA_IN_DIM, mask=wtm, other=0.0))
    p13 = _mm4_t(x0, x1, x2, x3, zsa1w_ptr, ZSA_IN_DIM, 192, _bias_chunk(zsa1b_ptr, 192, BLOCK_B))
    p13 += tl.dot(xt, tl.load(wt + 192 * ZSA_IN_DIM, mask=wtm, other=0.0))
    h10 = _elu_bf16(p10)
    h11 = _elu_bf16(p11)
    h12 = _elu_bf16(p12)
    h13 = _elu_bf16(p13)
    tl.store(zp1_out_ptr + o, p10.to(tl.bfloat16))
    tl.store(zp1_out_ptr + o + 64, p11.to(tl.bfloat16))
    tl.store(zp1_out_ptr + o + 128, p12.to(tl.bfloat16))
    tl.store(zp1_out_ptr + o + 192, p13.to(tl.bfloat16))
    tl.store(zh1_out_ptr + o, h10)
    tl.store(zh1_out_ptr + o + 64, h11)
    tl.store(zh1_out_ptr + o + 128, h12)
    tl.store(zh1_out_ptr + o + 192, h13)

    p20 = _mm4_t(h10, h11, h12, h13, zsa2w_ptr, 256, 0, _bias_chunk(zsa2b_ptr, 0, BLOCK_B))
    p21 = _mm4_t(h10, h11, h12, h13, zsa2w_ptr, 256, 64, _bias_chunk(zsa2b_ptr, 64, BLOCK_B))
    p22 = _mm4_t(h10, h11, h12, h13, zsa2w_ptr, 256, 128, _bias_chunk(zsa2b_ptr, 128, BLOCK_B))
    p23 = _mm4_t(h10, h11, h12, h13, zsa2w_ptr, 256, 192, _bias_chunk(zsa2b_ptr, 192, BLOCK_B))
    h20 = _elu_bf16(p20)
    h21 = _elu_bf16(p21)
    h22 = _elu_bf16(p22)
    h23 = _elu_bf16(p23)
    tl.store(zp2_out_ptr + o, p20.to(tl.bfloat16))
    tl.store(zp2_out_ptr + o + 64, p21.to(tl.bfloat16))
    tl.store(zp2_out_ptr + o + 128, p22.to(tl.bfloat16))
    tl.store(zp2_out_ptr + o + 192, p23.to(tl.bfloat16))
    tl.store(zh2_out_ptr + o, h20)
    tl.store(zh2_out_ptr + o + 64, h21)
    tl.store(zh2_out_ptr + o + 128, h22)
    tl.store(zh2_out_ptr + o + 192, h23)

    f0 = _mm4_t(h20, h21, h22, h23, zsa3w_ptr, 256, 0, _bias_chunk(zsa3b_ptr, 0, BLOCK_B)) - tl.load(zsnext_ptr + o)
    f1 = _mm4_t(h20, h21, h22, h23, zsa3w_ptr, 256, 64, _bias_chunk(zsa3b_ptr, 64, BLOCK_B)) - tl.load(zsnext_ptr + o + 64)
    f2 = _mm4_t(h20, h21, h22, h23, zsa3w_ptr, 256, 128, _bias_chunk(zsa3b_ptr, 128, BLOCK_B)) - tl.load(zsnext_ptr + o + 128)
    f3 = _mm4_t(h20, h21, h22, h23, zsa3w_ptr, 256, 192, _bias_chunk(zsa3b_ptr, 192, BLOCK_B)) - tl.load(zsnext_ptr + o + 192)
    tl.store(dpred_out_ptr + o, (f0 * (2.0 / 65536.0)).to(tl.bfloat16))
    tl.store(dpred_out_ptr + o + 64, (f1 * (2.0 / 65536.0)).to(tl.bfloat16))
    tl.store(dpred_out_ptr + o + 128, (f2 * (2.0 / 65536.0)).to(tl.bfloat16))
    tl.store(dpred_out_ptr + o + 192, (f3 * (2.0 / 65536.0)).to(tl.bfloat16))
    if LOG_LOSS:
        sq = tl.sum(f0 * f0) + tl.sum(f1 * f1) + tl.sum(f2 * f2) + tl.sum(f3 * f3)
        tl.atomic_add(loss_acc_ptr, sq * (1.0 / 65536.0))


@triton.jit
def _critic_dw_adam_fused_kernel(
    sa_ptr,
    in1_ptr,
    h0_ptr,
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
        # in1 rows of q1: [h0 (per head) | gathered embedding (shared, written once by head 0 into in1[0])]
        if tm < 4:
            a_base = h0_ptr + twin * (256 * 256) + mo[:, None]
            a_stride = 256
        else:
            a_base = in1_ptr + mo[:, None]
            a_stride = 768
        dp1_t = dp1_ptr + twin * (256 * 256)
        for k in tl.static_range(0, 4):
            ko = k * 64 + r64
            a_t = tl.load(a_base + ko[None, :] * a_stride)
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

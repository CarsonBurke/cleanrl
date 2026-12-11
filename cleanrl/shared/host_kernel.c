/* Fused host-side forward pass for the small FP32 policy mirrors.
 *
 * cleanrl/shared/host_actor.py mirrors 64-wide policies with NumPy ufuncs. The
 * arithmetic is trivial (~1.2 MFLOP for a 3-block SiTU-sphere trunk over 16
 * rows) but it is spread over ~85 NumPy calls on (16, 64) arrays, so per-call
 * dispatch dominates. This file executes the same forward as ONE ctypes call
 * over a preassembled op graph: op codes plus integer operands in a flat int32
 * array, buffer addresses in a pointer table, both handed over once at
 * construction time. Per step the caller only re-binds the input and output
 * pointers.
 *
 * Numerics
 * --------
 * - Matmuls accumulate one sequential FP32 accumulator per output element over
 *   the reduction index (a naive dot product). No reassociation, no FMA-free
 *   requirement: -ffast-math and friends are NOT used.
 * - Row reductions in justnorm and LayerNorm/RMSNorm use 16 explicit partial
 *   sums (a source-level choice, so it holds with strict IEEE semantics).
 *   BLAS and torch reassociate differently, so results agree only up to
 *   FP32 rounding.
 * - tanh/sigmoid use in-file polynomial approximations (Cephes tanhf core plus
 *   a degree-6 range-reduced expf) rather than libm scalar calls: libm's
 *   ~15-cycle scalar tanhf on the 2064 SiTU activations of a 3-block trunk
 *   would cost more than the rest of the forward. They are accurate to a few
 *   ulp, i.e. the same order as NumPy's own SIMD exp/tanh, and vectorize.
 *   exp() is only ever evaluated at non-positive arguments here, so it cannot
 *   overflow; arguments below -87 saturate, which turns sigmoid/tanh tails
 *   into 0/+-1 with absolute error below 2e-38.
 * - The two Beta-head ops (CLEANRL_OP_BETA_CONC, CLEANRL_OP_BETA_RESCALE) are
 *   the one exception to "a few ulp is fine": they replace NumPy expressions
 *   whose results feed numpy.random.Generator.beta and the learner, so they
 *   are bit-identical to those expressions, not merely close. They therefore
 *   call glibc's expf/log1pf -- exactly what NumPy's own scalar logaddexp loop
 *   calls -- instead of the polynomials above, and they need the build's
 *   -ffp-contract=off so that `low + span * v` keeps both of its roundings.
 * - CLEANRL_OP_BETA_MODE_CONC (the mode/concentration Beta heads) cannot be
 *   bit-identical to a float32 NumPy chain: NumPy's float32 exp is its own
 *   SIMD routine, not glibc's expf. It instead evaluates in FP64 with glibc
 *   exp and rounds each concentration to float32 once; the NumPy reference
 *   (sampling.beta_concentrations_host) does the same in float64, so the two
 *   differ only when two sub-ulp FP64 exps straddle a float32 rounding
 *   boundary, i.e. by at most 1 ulp and essentially never.
 *
 * No OpenMP, no threads, no Python/NumPy C-API, no callbacks: ctypes drops the
 * GIL around the call.
 */

#include <math.h>
#include <stddef.h>
#include <stdint.h>

enum {
    CLEANRL_OP_LINEAR = 0,        /* dst = src @ w + bias                       */
    CLEANRL_OP_TANH = 1,          /* dst = tanh(src)                            */
    CLEANRL_OP_RELU = 2,          /* dst = max(src, 0)                          */
    CLEANRL_OP_LRELUSQ = 3,       /* dst = leaky_relu(src, 0.5)^2               */
    CLEANRL_OP_SITU_GLU = 4,      /* dst = situ_glu(gate, up)                   */
    CLEANRL_OP_JUSTNORM = 5,      /* dst = src / max(||src||_2, 1e-12) rowwise  */
    CLEANRL_OP_GATED_MIX = 6,     /* dst = a + g * (b - a)                      */
    CLEANRL_OP_GATED_ADD = 7,     /* dst = a + g * b                            */
    CLEANRL_OP_GATED_MIX_ACC = 8, /* dst += g * (b - a)                         */
    CLEANRL_OP_BETA_CONC = 9,     /* alpha, beta = 1 + softplus(logit halves)   */
    CLEANRL_OP_BETA_RESCALE = 10, /* clip an FP64 draw, then low + span * draw  */
    CLEANRL_OP_SIGNSQ = 11,       /* dst = src * |src|                          */
    CLEANRL_OP_CAPSIGNSQ = 12,    /* t = 4*tanh(src/4); dst = t*|t|             */
    CLEANRL_OP_CAPLRELUSQ = 13,   /* t = 4*tanh(src/4); dst = leaky_relu(t,0.5)^2 */
    CLEANRL_OP_LAYERNORM = 14,   /* dst = (src-mean) / sqrt(var + 1e-5)        */
    CLEANRL_OP_RMSNORM = 15,     /* dst = src / sqrt(mean(src^2) + 1e-5)      */
    CLEANRL_OP_DERF = 16,        /* dst = erf(alpha*src + shift)*weight + bias */
    CLEANRL_OP_ATTENTION = 17,   /* token-major, noncausal per-sample attention */
    CLEANRL_OP_SWIGLU = 18,      /* dst = up * silu(gate), without caps       */
    CLEANRL_OP_SILU = 19,        /* dst = silu(src)                           */
    CLEANRL_OP_RELUSQ = 20,      /* dst = relu(src)^2                         */
    CLEANRL_OP_BETA_MODE_CONC = 21, /* alpha, beta = 1 + {m, 1-m} nu(z_nu)    */
};

/* CLEANRL_OP_BETA_MODE_CONC's concentration map, in the op's last operand. */
enum { CLEANRL_PRECISION_EXP = 0, CLEANRL_PRECISION_SOFTPLUS = 1 };

/* ops[k * OP_STRIDE + 0] is the code; the remaining seven slots are buffer
 * indices and dimensions, laid out per opcode by host_graph.py. */
#define OP_STRIDE 8

typedef struct {
    const int32_t *ops;
    float **bufs;
    int32_t n_ops;
    int32_t x_slot;
    int32_t out_slot;
} cleanrl_host_graph;

/* exp(x) for x <= 0. Range reduction to |r| <= ln2/2 and a degree-6 Taylor
 * polynomial (relative error r^7/5040 < 1.2e-7 ~= 1 ulp), scaled by 2^n built
 * directly in the exponent field. The clamp keeps n >= -126 so that shift is
 * always a valid float; the comparison form (not fmaxf) is used because fmaxf
 * carries NaN-selection semantics that block vectorization without
 * -ffinite-math-only. */
static inline float exp_nonpos(float x)
{
    x = x < -87.0f ? -87.0f : x;
    const float n = rintf(x * 1.4426950408889634f);
    float r = fmaf(-n, 0.693147182464599609375f, x);
    r = fmaf(-n, -1.9046542e-9f, r);
    float p = fmaf(r, 1.0f / 720.0f, 1.0f / 120.0f);
    p = fmaf(p, r, 1.0f / 24.0f);
    p = fmaf(p, r, 1.0f / 6.0f);
    p = fmaf(p, r, 0.5f);
    p = fmaf(p, r, 1.0f);
    p = fmaf(p, r, 1.0f);
    union { uint32_t u; float f; } scale;
    scale.u = (uint32_t)((int32_t)n + 127) << 23;
    return p * scale.f;
}

/* 1 / (1 + exp(-x)), evaluated through exp(-|x|) so no argument is positive:
 * sigmoid(-|x|) = e / (1 + e) stays accurate into the exp tail. */
static inline float sigmoid_fast(float x)
{
    const float e = exp_nonpos(-fabsf(x));
    const float s = 1.0f / (1.0f + e);
    return x >= 0.0f ? s : e * s;
}

/* tanh(x): Cephes' single-precision core for |x| < 0.625 (full relative
 * accuracy near zero, which 25*tanh(u/25) needs) and (1-e)/(1+e) with
 * e = exp(-2|x|) elsewhere, where 1-e loses no significance and the tail
 * saturates to +-1 on its own. Both arms are always evaluated and blended
 * arithmetically: a plain ternary lets GCC sink the division into a guarded
 * block, which is control flow the vectorizer refuses. e lies in (0, 1], so
 * neither arm can produce a non-finite intermediate for finite x. */
static inline float tanh_fast(float x)
{
    const float near = fabsf(x) < 0.625f ? 1.0f : 0.0f;
    /* The polynomial overflows to inf for |x| > ~3e3, and 0 * inf would turn
     * the blend into NaN; evaluating it at 0 off its range changes nothing
     * else (the blend then returns `big` exactly, as before). */
    const float xp = fabsf(x) < 0.625f ? x : 0.0f;
    const float z = xp * xp;
    float poly = fmaf(-5.70498872745e-3f, z, 2.06390887954e-2f);
    poly = fmaf(poly, z, -5.37397155531e-2f);
    poly = fmaf(poly, z, 1.33314422036e-1f);
    poly = fmaf(poly, z, -3.33332819422e-1f);
    poly = fmaf(poly * z, xp, xp);
    const float e = exp_nonpos(-2.0f * fabsf(x));
    const float big = copysignf((1.0f - e) / (1.0f + e), x);
    return fmaf(near, poly - big, big);
}

/* dst(rows, out) = src(rows, in) @ w(in, out) + bias(out), all row-major.
 *
 * w arrives pre-transposed relative to nn.Linear (host_graph.py transposes
 * once per refresh) so the innermost loop walks output columns contiguously:
 * every iteration broadcasts one src element and issues independent FMAs into
 * register-resident accumulators, with no horizontal reduction and no
 * vectorization over the reduction axis (which is 17 for the input projection
 * and would need masking). The 8x16 tile keeps 8 accumulator vectors live,
 * enough to cover FMA latency, and reuses each weight vector eight times.
 * bias is never NULL: bias-free linears point at a shared zero buffer, which
 * removes a branch from the tile prologue. */
#define GEMM_TILE(RT, CT)                                                      \
    do {                                                                       \
        float acc[RT][CT];                                                     \
        for (int r = 0; r < (RT); ++r)                                         \
            for (int t = 0; t < (CT); ++t)                                     \
                acc[r][t] = bias[j + t];                                       \
        for (int p = 0; p < in; ++p) {                                         \
            const float *wp = w + (size_t)p * (size_t)out + j;                 \
            for (int r = 0; r < (RT); ++r) {                                   \
                const float xv = src[(size_t)(i + r) * (size_t)in + p];        \
                for (int t = 0; t < (CT); ++t)                                 \
                    acc[r][t] = fmaf(xv, wp[t], acc[r][t]);                    \
            }                                                                  \
        }                                                                      \
        for (int r = 0; r < (RT); ++r)                                         \
            for (int t = 0; t < (CT); ++t)                                     \
                dst[(size_t)(i + r) * (size_t)out + j + t] = acc[r][t];        \
    } while (0)

#define GEMM_COLS(RT)                                                          \
    do {                                                                       \
        int j = 0;                                                             \
        for (; j + 16 <= out; j += 16) GEMM_TILE(RT, 16);                       \
        if (out - j >= 8) { GEMM_TILE(RT, 8); j += 8; }                         \
        if (out - j >= 4) { GEMM_TILE(RT, 4); j += 4; }                         \
        for (; j < out; ++j) GEMM_TILE(RT, 1);                                  \
    } while (0)

static void gemm(float *restrict dst, const float *restrict src,
                 const float *restrict w, const float *restrict bias,
                 int rows, int in, int out)
{
    int i = 0;
    for (; i + 8 <= rows; i += 8) GEMM_COLS(8);
    if (rows - i >= 4) { GEMM_COLS(4); i += 4; }
    for (; i < rows; ++i) GEMM_COLS(1);
}

/* (4*tanh(g/4) * sigmoid(g)) * (25*tanh(u/25)), in the exact operation order
 * of host_actor.situ_glu (true divisions, not reciprocal multiplies). */
static void situ_glu(float *dst, const float *gate, const float *up, int n)
{
    for (int o = 0; o < n; ++o) {
        const float g = gate[o];
        const float capped_gate = 4.0f * tanh_fast(g / 4.0f);
        const float capped_up = 25.0f * tanh_fast(up[o] / 25.0f);
        dst[o] = (capped_gate * sigmoid_fast(g)) * capped_up;
    }
}

static void swiglu(float *dst, const float *gate, const float *up, int n)
{
    for (int o = 0; o < n; ++o) {
        const float g = gate[o];
        /* The capped SiTU path can tolerate exp_nonpos's -87 floor; an
         * uncapped gate cannot: g times that floor grows again as g -> -inf.
         * Match SiLU's exp(-g) underflow/overflow behavior in the negative tail. */
        const float silu = g < -80.0f ? g / (1.0f + expf(-g)) : g * sigmoid_fast(g);
        dst[o] = up[o] * silu;
    }
}

static void justnorm(float *dst, const float *src, int rows, int cols)
{
    for (int r = 0; r < rows; ++r) {
        const float *sr = src + (size_t)r * (size_t)cols;
        float *dr = dst + (size_t)r * (size_t)cols;
        float acc[16];
        for (int t = 0; t < 16; ++t) acc[t] = 0.0f;
        int c = 0;
        for (; c + 16 <= cols; c += 16)
            for (int t = 0; t < 16; ++t) acc[t] = fmaf(sr[c + t], sr[c + t], acc[t]);
        for (; c < cols; ++c) acc[0] = fmaf(sr[c], sr[c], acc[0]);
        float sum = 0.0f;
        for (int t = 0; t < 16; ++t) sum += acc[t];
        float norm = sqrtf(sum);
        norm = norm < 1e-12f ? 1e-12f : norm;
        for (c = 0; c < cols; ++c) dr[c] = sr[c] / norm;
    }
}

/* Non-affine PyTorch LayerNorm/RMSNorm over the last axis. Population
 * variance (divide by cols, not cols-1), with epsilon INSIDE the square root.
 * LayerNorm uses centered squares, not E[x^2]-E[x]^2, to avoid cancellation.
 * Reductions finish before writes, so the row may be normalized in place.
 * FP32 reduction order differs from PyTorch; bit identity is not promised. */
static void moment_norm(float *dst, const float *src, int rows, int cols,
                        int centered)
{
    for (int r = 0; r < rows; ++r) {
        const float *sr = src + (size_t)r * (size_t)cols;
        float *dr = dst + (size_t)r * (size_t)cols;
        float acc[16];
        float mean = 0.0f;
        int c;
        if (centered) {
            for (int t = 0; t < 16; ++t) acc[t] = 0.0f;
            for (c = 0; c + 16 <= cols; c += 16)
                for (int t = 0; t < 16; ++t) acc[t] += sr[c + t];
            for (; c < cols; ++c) acc[0] += sr[c];
            for (int t = 0; t < 16; ++t) mean += acc[t];
            mean /= (float)cols;
        }
        for (int t = 0; t < 16; ++t) acc[t] = 0.0f;
        for (c = 0; c + 16 <= cols; c += 16) {
            for (int t = 0; t < 16; ++t) {
                const float v = sr[c + t] - mean;
                acc[t] = fmaf(v, v, acc[t]);
            }
        }
        for (; c < cols; ++c) {
            const float v = sr[c] - mean;
            acc[0] = fmaf(v, v, acc[0]);
        }
        float sum = 0.0f;
        for (int t = 0; t < 16; ++t) sum += acc[t];
        const float inv = 1.0f / sqrtf(sum / (float)cols + 1e-5f);
        for (c = 0; c < cols; ++c) dr[c] = (sr[c] - mean) * inv;
    }
}

/* Author-defined Dynamic erf with scalar alpha/shift and channel affine.
 * Parameters are packed [alpha, shift, weight[cols], bias[cols]] in pinned
 * storage refreshed directly from the CUDA learner. Independent elementwise
 * writes allow dst == src; no scratch or per-call allocation is needed.
 * Keep the affine multiply/add rounding separate, as in the torch expression. */
static void derf(float *dst, const float *src, const float *params, int rows, int cols)
{
    const float alpha = params[0], shift = params[1];
    const float *weight = params + 2, *bias = weight + cols;
    for (int r = 0; r < rows; ++r) {
        const size_t base = (size_t)r * (size_t)cols;
        for (int c = 0; c < cols; ++c)
            dst[base + c] = erff(alpha * src[base + c] + shift) * weight[c] + bias[c];
    }
}

/* Q/K/V and dst are contiguous [batch, tokens, heads, head_dim].
 * Only the tokens of one sample/head participate in each softmax. The graph
 * owns the tokens-wide score scratch and int32 shape; forward never allocates.
 * dst is distinct from Q/K/V, including when later projections reuse buffers. */
static void attention(float *restrict dst, const float *restrict q,
                      const float *restrict k, const float *restrict v,
                      const int32_t *shape, float *restrict scores, float scale)
{
    const int batches = shape[0], tokens = shape[1];
    const int heads = shape[2], dim = shape[3];
    const size_t width = (size_t)heads * (size_t)dim;
    for (int b = 0; b < batches; ++b) {
        const size_t sample = (size_t)b * (size_t)tokens * width;
        for (int h = 0; h < heads; ++h) {
            const size_t base = sample + (size_t)h * (size_t)dim;
            for (int i = 0; i < tokens; ++i) {
                const float *query = q + base + (size_t)i * width;
                float maximum = -INFINITY;
                for (int j = 0; j < tokens; ++j) {
                    const float *key = k + base + (size_t)j * width;
                    float dot = 0.0f;
                    for (int d = 0; d < dim; ++d)
                        dot = fmaf(query[d], key[d], dot);
                    scores[j] = dot * scale;
                    if (scores[j] > maximum) maximum = scores[j];
                }
                float total = 0.0f;
                for (int j = 0; j < tokens; ++j) {
                    scores[j] = exp_nonpos(scores[j] - maximum);
                    total += scores[j];
                }
                for (int j = 0; j < tokens; ++j) scores[j] /= total;
                float *result = dst + base + (size_t)i * width;
                for (int d = 0; d < dim; ++d) result[d] = 0.0f;
                for (int j = 0; j < tokens; ++j) {
                    const float *value = v + base + (size_t)j * width;
                    for (int d = 0; d < dim; ++d)
                        result[d] = fmaf(scores[j], value[d], result[d]);
                }
            }
        }
    }
}

/* np.logaddexp(0, y) for FP32 y, bit for bit: npy_logaddexpf's exact branch
 * structure with its first argument frozen at zero, and the same libm calls
 * (glibc expf/log1pf) that NumPy's scalar loop makes. Verified over all 2^32
 * float32 bit patterns, NaN payloads included -- hence the literal `0.0f +`
 * and the redundant-looking second comparison, which are what NumPy computes.
 * The kernel's own exp_nonpos is 1-3 ulp off and must not be used here. */
static inline float logaddexp0(float y)
{
    if (y == 0.0f) return 0.0f + 0.693147180559945286227f; /* NPY_LOGE2f */
    const float tmp = -y;
    if (tmp > 0.0f) return 0.0f + log1pf(expf(y));
    if (tmp <= 0.0f) return y + log1pf(expf(-y));
    return tmp; /* NaN */
}

/* alpha, beta = 1 + softplus(logits) split on the last axis: logits is
 * (rows, 2 * half) row-major, the outputs are (rows, half) row-major, so the
 * Beta sampler gets two C-contiguous arrays instead of two strided views. */
static void beta_conc(float *restrict alpha, float *restrict beta,
                      const float *restrict logits, int rows, int half)
{
    for (int r = 0; r < rows; ++r) {
        const float *row = logits + (size_t)r * (size_t)half * 2;
        float *ar = alpha + (size_t)r * (size_t)half;
        float *br = beta + (size_t)r * (size_t)half;
        for (int c = 0; c < half; ++c) ar[c] = 1.0f + logaddexp0(row[c]);
        for (int c = 0; c < half; ++c) br[c] = 1.0f + logaddexp0(row[half + c]);
    }
}

/* alpha = 1 + m nu, beta = 1 + (1 - m) nu with m = sigmoid(z_m) and nu =
 * exp(z_nu) or 2 softplus(z_nu), logits split on the last axis like beta_conc.
 * FP64 throughout, one rounding to float32 per output (see the numerics
 * notes). 1 - m is sigmoid(-z_m), so neither concentration cancels near the
 * bounds; exp overflow to +inf gives an exact 0 mode or complement. The
 * softplus form is log1p(exp(-|z|)) + max(z, 0), as NumPy's float64 logaddexp
 * evaluates it. */
static void beta_mode_conc(float *restrict alpha, float *restrict beta,
                           const float *restrict logits, int rows, int half, int map)
{
    for (int r = 0; r < rows; ++r) {
        const float *row = logits + (size_t)r * (size_t)half * 2;
        float *ar = alpha + (size_t)r * (size_t)half;
        float *br = beta + (size_t)r * (size_t)half;
        for (int c = 0; c < half; ++c) {
            const double z = (double)row[c];
            const double s = (double)row[half + c];
            const double precision = map == CLEANRL_PRECISION_SOFTPLUS
                ? 2.0 * (s > 0.0 ? s + log1p(exp(-s)) : log1p(exp(s)))
                : exp(s);
            ar[c] = (float)(1.0 + precision / (1.0 + exp(-z)));
            br[c] = (float)(1.0 + precision / (1.0 + exp(z)));
        }
    }
}

/* native = clip((float)draw, bounds[0], bounds[1]); action = low + span * native.
 *
 * draw is the FP64 output of numpy.random.Generator.beta, read straight out of
 * the pointer table (whose slots are typed float * for the FP32 ops; only the
 * address is shared, and the data is never accessed as float). Casting it here
 * fuses what was a separate NumPy `.astype(np.float32)` pass and allocation.
 * The clip's comparison form reproduces NumPy's clip ufunc for every input,
 * NaN included, and the rescale keeps the FP32 multiply and add of
 * `low + (high - low) * native` as two separately rounded operations.
 * span = high - low is hoisted to construction: rounding the FP64 difference
 * of two float32 bounds gives the same float32 as subtracting them in FP32. */
static void beta_rescale(float *restrict action, float *restrict native,
                         const double *restrict draw, const float *restrict affine,
                         const float *restrict bounds, int rows, int cols)
{
    const float lo = bounds[0], hi = bounds[1];
    const float *low = affine, *span = affine + cols;
    for (int r = 0; r < rows; ++r) {
        const size_t base = (size_t)r * (size_t)cols;
        for (int c = 0; c < cols; ++c) {
            float v = (float)draw[base + c];
            v = v < lo ? lo : (v > hi ? hi : v);
            native[base + c] = v;
            action[base + c] = low[c] + span[c] * v;
        }
    }
}

/* scale * unit-sphere direction per row; dst may equal src. */
void cleanrl_unit_scale(float *dst, const float *src, float scale, int rows, int cols)
{
    justnorm(dst, src, rows, cols);
    for (size_t i = 0; i < (size_t)rows * (size_t)cols; ++i) dst[i] *= scale;
}

/* One recurrent trace unit step for rows of [re (units); im (units)]:
 * z = lambda * (live * z) + gamma * input, then state = scale * z / |z|.
 * FP32 with no reassociation; matches the device recurrence to the mirrors'
 * usual ~1e-6 order, not bitwise. */
void cleanrl_rtu_advance(float *restrict z, float *restrict state, const float *restrict input,
                         const float *restrict live, const float *restrict a,
                         const float *restrict b, const float *restrict gamma,
                         float scale, int rows, int units)
{
    for (int r = 0; r < rows; ++r) {
        float *re = z + (size_t)r * 2 * (size_t)units;
        float *im = re + units;
        const float *in_re = input + (size_t)r * 2 * (size_t)units;
        const float *in_im = in_re + units;
        const float keep = live[r];
        for (int k = 0; k < units; ++k) {
            const float old_re = keep * re[k], old_im = keep * im[k];
            re[k] = a[k] * old_re - b[k] * old_im + gamma[k] * in_re[k];
            im[k] = a[k] * old_im + b[k] * old_re + gamma[k] * in_im[k];
        }
    }
    cleanrl_unit_scale(state, z, scale, rows, 2 * units);
}

/* One recurrent trace unit step in a trunk's input rows [obs (width); re (units); im (units)]:
 * copy the observation and advance the raw, unnormalized z in place, so a first-stage graph
 * reads one permanent buffer. Same recurrence and numerics as cleanrl_rtu_advance. */
void cleanrl_rtu_fuse(float *restrict fused, const float *restrict obs, const float *restrict input,
                      const float *restrict live, const float *restrict a,
                      const float *restrict b, const float *restrict gamma,
                      int width, int rows, int units)
{
    const size_t stride = (size_t)width + 2 * (size_t)units;
    for (int r = 0; r < rows; ++r) {
        float *row = fused + (size_t)r * stride;
        for (int c = 0; c < width; ++c) row[c] = obs[(size_t)r * (size_t)width + c];
        float *re = row + width;
        float *im = re + units;
        const float *in_re = input + (size_t)r * 2 * (size_t)units;
        const float *in_im = in_re + units;
        const float keep = live[r];
        for (int k = 0; k < units; ++k) {
            const float old_re = keep * re[k], old_im = keep * im[k];
            re[k] = a[k] * old_re - b[k] * old_im + gamma[k] * in_re[k];
            im[k] = a[k] * old_im + b[k] * old_re + gamma[k] * in_im[k];
        }
    }
}

void cleanrl_host_forward(const cleanrl_host_graph *graph, const float *x, float *out)
{
    float **bufs = graph->bufs;
    /* The graph addresses the caller's input and the returned buffer through
     * the same pointer table as its own scratch; x is never written. */
    bufs[graph->x_slot] = (float *)x;
    bufs[graph->out_slot] = out;
    const int32_t *op = graph->ops;
    for (int32_t k = 0; k < graph->n_ops; ++k, op += OP_STRIDE) {
        float *dst = bufs[op[1]];
        switch (op[0]) {
        case CLEANRL_OP_LINEAR:
            gemm(dst, bufs[op[2]], bufs[op[3]], bufs[op[4]], op[5], op[6], op[7]);
            break;
        case CLEANRL_OP_TANH: {
            const float *src = bufs[op[2]];
            const int n = op[5];
            for (int o = 0; o < n; ++o) dst[o] = tanh_fast(src[o]);
            break;
        }
        case CLEANRL_OP_SILU: {
            const float *src = bufs[op[2]];
            const int n = op[5];
            for (int o = 0; o < n; ++o) {
                const float v = src[o];
                dst[o] = v < -80.0f ? v / (1.0f + expf(-v)) : v * sigmoid_fast(v);
            }
            break;
        }
        case CLEANRL_OP_RELU: {
            const float *src = bufs[op[2]];
            const int n = op[5];
            for (int o = 0; o < n; ++o) dst[o] = src[o] > 0.0f ? src[o] : 0.0f;
            break;
        }
        case CLEANRL_OP_RELUSQ: {
            const float *src = bufs[op[2]];
            const int n = op[5];
            for (int o = 0; o < n; ++o) {
                const float v = src[o] > 0.0f ? src[o] : 0.0f;
                dst[o] = v * v;
            }
            break;
        }
        case CLEANRL_OP_LRELUSQ: {
            const float *src = bufs[op[2]];
            const int n = op[5];
            for (int o = 0; o < n; ++o) {
                const float v = src[o];
                const float leaky = v > 0.5f * v ? v : 0.5f * v;
                dst[o] = leaky * leaky;
            }
            break;
        }
        case CLEANRL_OP_SITU_GLU:
            situ_glu(dst, bufs[op[2]], bufs[op[3]], op[5]);
            break;
        case CLEANRL_OP_JUSTNORM:
            justnorm(dst, bufs[op[2]], op[5], op[6]);
            break;
        case CLEANRL_OP_GATED_MIX: {
            const float *a = bufs[op[2]], *b = bufs[op[3]], *g = bufs[op[4]];
            const int rows = op[5], cols = op[6];
            for (int r = 0; r < rows; ++r) {
                const size_t base = (size_t)r * (size_t)cols;
                for (int c = 0; c < cols; ++c)
                    dst[base + c] = fmaf(g[c], b[base + c] - a[base + c], a[base + c]);
            }
            break;
        }
        case CLEANRL_OP_GATED_ADD: {
            const float *a = bufs[op[2]], *b = bufs[op[3]], *g = bufs[op[4]];
            const int rows = op[5], cols = op[6];
            for (int r = 0; r < rows; ++r) {
                const size_t base = (size_t)r * (size_t)cols;
                for (int c = 0; c < cols; ++c)
                    dst[base + c] = fmaf(g[c], b[base + c], a[base + c]);
            }
            break;
        }
        case CLEANRL_OP_GATED_MIX_ACC: {
            const float *a = bufs[op[2]], *b = bufs[op[3]], *g = bufs[op[4]];
            const int rows = op[5], cols = op[6];
            for (int r = 0; r < rows; ++r) {
                const size_t base = (size_t)r * (size_t)cols;
                for (int c = 0; c < cols; ++c)
                    dst[base + c] = fmaf(g[c], b[base + c] - a[base + c], dst[base + c]);
            }
            break;
        }
        case CLEANRL_OP_BETA_CONC:
            beta_conc(dst, bufs[op[3]], bufs[op[2]], op[5], op[6]);
            break;
        case CLEANRL_OP_BETA_MODE_CONC:
            beta_mode_conc(dst, bufs[op[3]], bufs[op[2]], op[5], op[6], op[7]);
            break;
        case CLEANRL_OP_BETA_RESCALE:
            beta_rescale(dst, bufs[op[3]], (const double *)bufs[op[2]],
                         bufs[op[4]], bufs[op[7]], op[5], op[6]);
            break;
        case CLEANRL_OP_SIGNSQ: {
            const float *src = bufs[op[2]];
            const int n = op[5];
            for (int o = 0; o < n; ++o) {
                const float v = src[o];
                dst[o] = v * fabsf(v);
            }
            break;
        }
        /* The 4.0f cap is hardcoded here and in host_graph.py; the source of
         * truth is host_actor.SQ_PAIR_CAP, and both mirrors reject a pair
         * whose activation carries any other cap. tanh_fast is the same
         * in-file polynomial SiTU-GLU's 4*tanh(g/4) gate cap uses, so no libm
         * scalar call enters the elementwise loop. */
        case CLEANRL_OP_CAPSIGNSQ: {
            const float *src = bufs[op[2]];
            const int n = op[5];
            for (int o = 0; o < n; ++o) {
                const float t = 4.0f * tanh_fast(src[o] / 4.0f);
                dst[o] = t * fabsf(t);
            }
            break;
        }
        case CLEANRL_OP_CAPLRELUSQ: {
            const float *src = bufs[op[2]];
            const int n = op[5];
            for (int o = 0; o < n; ++o) {
                const float t = 4.0f * tanh_fast(src[o] / 4.0f);
                const float l = t > 0.5f * t ? t : 0.5f * t;
                dst[o] = l * l;
            }
            break;
        }
        case CLEANRL_OP_LAYERNORM:
            moment_norm(dst, bufs[op[2]], op[5], op[6], 1);
            break;
        case CLEANRL_OP_RMSNORM:
            moment_norm(dst, bufs[op[2]], op[5], op[6], 0);
            break;
        case CLEANRL_OP_DERF:
            derf(dst, bufs[op[2]], bufs[op[3]], op[5], op[6]);
            break;
        case CLEANRL_OP_ATTENTION:
            attention(dst, bufs[op[2]], bufs[op[3]], bufs[op[4]],
                      (const int32_t *)bufs[op[5]], bufs[op[6]], bufs[op[7]][0]);
            break;
        case CLEANRL_OP_SWIGLU:
            swiglu(dst, bufs[op[2]], bufs[op[3]], op[5]);
            break;
        default:
            return;
        }
    }
}

/* The SepClip control uses np.sum(x*x, axis=1) over contiguous 64-wide
 * rows. Match its eight accumulators and pairwise finish, including separate
 * multiply/add roundings (-ffp-contract=off). justnorm uses a different tree. */
static inline float sepclip_norm(const float *x)
{
    float s[8];
    for (int k = 0; k < 8; ++k) s[k] = x[k] * x[k];
    for (int j = 8; j < 64; j += 8)
        for (int k = 0; k < 8; ++k) s[k] += x[j+k] * x[j+k];
    const float lo = (s[0] + s[1]) + (s[2] + s[3]);
    const float hi = (s[4] + s[5]) + (s[6] + s[7]);
    const float norm = sqrtf(lo + hi);
    return norm < 1e-12f ? 1e-12f : norm;
}

/* Each graph owns separate output storage. Reuse the first two outputs
 * for the residual streams and one scratch matrix for the scaled inputs. */
void cleanrl_sepclip_forward(const float *x, const cleanrl_host_graph *first,
                             const cleanrl_host_graph *second, const cleanrl_host_graph *head,
                             float *restrict scaled, const float *gain, int rows, int cols)
{
    float *hidden = first->bufs[first->out_slot];
    float *branch = second->bufs[second->out_slot];
    float *output = head->bufs[head->out_slot];
    cleanrl_host_forward(first, x, hidden);
    for (int i = 0; i < rows; ++i) {
        float *h = hidden + 64*i;
        const float norm = sepclip_norm(h);
        for (int j = 0; j < 64; ++j) {
            h[j] /= norm;
            scaled[64*i+j] = 8.0f * h[j];
        }
    }
    cleanrl_host_forward(second, scaled, branch);
    for (int i = 0; i < rows; ++i) {
        float *h = hidden + 64*i;
        const float *b = branch + 64*i;
        const float norm = sepclip_norm(b);
        for (int j = 0; j < 64; ++j) h[j] += b[j] / norm;
        const float combined = sepclip_norm(h);
        for (int j = 0; j < 64; ++j) scaled[64*i+j] = 8.0f * (h[j] / combined);
    }
    cleanrl_host_forward(head, scaled, output);
    for (int i = 0; i < rows; ++i)
        for (int j = 0; j < cols; ++j) output[i*cols+j] *= gain[j];
}

/* Population SiTU-GLU actor: every row (env) owns its own weight set.
 *
 * The sepclip two-stage actor of meta_writer (cleanrl/shared/host_population_actor.py
 * documents the network and packs the weights). One row's weights are ~57 KB, so
 * a 64-env population is ~3.6 MB: larger than L2, and each step streams it once.
 * The forward is therefore organized around one pass over each row's block,
 * in storage order, with the row's activations (<= 2 * 48 + 64 floats) in L1:
 *
 *   block = [W1: in x 2hp | D1: hidden x width | W2: width x 2hp |
 *            D2: hidden x width | HD: width x lp | gain: lp | bias: lp]
 *
 * W1/W2 hold the gate and up columns side by side ([gate | up], each padded
 * with zero columns to hp = ceil16(hidden)), so a stage is one broadcast-FMA
 * sweep over 2hp contiguous accumulators. Padded columns compute
 * situ_glu(0, 0) = 0 and are never read by the down projection. HD is padded
 * to lp = ceil16(logits) columns. Every section is a multiple of 16 floats, so
 * a 64-byte aligned buffer keeps every row block 64-byte aligned.
 *
 * Numerics follow the rest of this file: FP32 fmaf accumulation (with up to
 * four interleaved partial sums on the vector path, see pop_vsweep); norms via justnorm
 * (clamp 1e-12, true division); SiTU-GLU via the shared polynomials.
 * Pure function of its arguments: rows may be split across concurrent calls. */
static inline int ceil16(int n) { return (n + 15) & ~15; }

long cleanrl_population_stride(int in, int hidden, int width, int logits)
{
    const long hp = ceil16(hidden), lp = ceil16(logits);
    return 2 * hp * ((long)in + width) + 2L * hidden * width + (long)width * lp + 2 * lp;
}

#define CLEANRL_POP_MAX_HP 128
#define CLEANRL_POP_MAX_WIDTH 256
#define CLEANRL_POP_MAX_LP 64

/* acc(cols) = x(in) @ w(in, cols): the portable path, for any shape and ISA. */
static void pop_sweep(float *restrict acc, const float *restrict x, const float *restrict w,
                      int in, int cols)
{
    for (int t = 0; t < cols; ++t) acc[t] = 0.0f;
    for (int i = 0; i < in; ++i) {
        const float xi = x[i];
        const float *restrict wi = w + (size_t)i * (size_t)cols;
        for (int t = 0; t < cols; ++t) acc[t] = fmaf(xi, wi[t], acc[t]);
    }
}

/* The same product with register-resident accumulators, for constant `cols`.
 * Written with intrinsics because the plain loop's accumulators live in the
 * output array, which escapes into situ_glu/justnorm: GCC then keeps them in
 * memory and every FMA becomes load-FMA-store through store forwarding (3x
 * slower, measured). `split` interleaves the reduction over that many
 * independent accumulator sets, summed at the end, so narrow outputs (the
 * 16-column head is a single vector) are not bound by FMA latency. Summation
 * order therefore differs from pop_sweep's, within FP32 rounding. */
#if defined(__AVX512F__)
#include <immintrin.h>
#define POP_LANES 16
typedef __m512 pop_vec;
#define POP_ZERO() _mm512_setzero_ps()
#define POP_SET1(v) _mm512_set1_ps(v)
#define POP_LOAD(p) _mm512_loadu_ps(p)
#define POP_FMA(a, b, c) _mm512_fmadd_ps(a, b, c)
#define POP_ADD(a, b) _mm512_add_ps(a, b)
#define POP_STORE(p, v) _mm512_storeu_ps(p, v)
#elif defined(__AVX2__) && defined(__FMA__)
#include <immintrin.h>
#define POP_LANES 8
typedef __m256 pop_vec;
#define POP_ZERO() _mm256_setzero_ps()
#define POP_SET1(v) _mm256_set1_ps(v)
#define POP_LOAD(p) _mm256_loadu_ps(p)
#define POP_FMA(a, b, c) _mm256_fmadd_ps(a, b, c)
#define POP_ADD(a, b) _mm256_add_ps(a, b)
#define POP_STORE(p, v) _mm256_storeu_ps(p, v)
#endif

#ifdef POP_LANES
#define POP_MAX_VECS 12
static inline __attribute__((always_inline)) void pop_vsweep(
    float *restrict out, const float *restrict x, const float *restrict w, int in, const int cols)
{
    const int nv = cols / POP_LANES;
    const int split = nv >= 6 ? 1 : nv >= 3 ? 2 : 4;
    pop_vec acc[4][POP_MAX_VECS];
    for (int s = 0; s < split; ++s)
        for (int v = 0; v < nv; ++v) acc[s][v] = POP_ZERO();
    int i = 0;
    for (; i + split <= in; i += split)
        for (int s = 0; s < split; ++s) {
            const pop_vec xi = POP_SET1(x[i + s]);
            const float *restrict wi = w + (size_t)(i + s) * (size_t)cols;
            for (int v = 0; v < nv; ++v) acc[s][v] = POP_FMA(xi, POP_LOAD(wi + v * POP_LANES), acc[s][v]);
        }
    for (; i < in; ++i) {
        const pop_vec xi = POP_SET1(x[i]);
        const float *restrict wi = w + (size_t)i * (size_t)cols;
        for (int v = 0; v < nv; ++v) acc[0][v] = POP_FMA(xi, POP_LOAD(wi + v * POP_LANES), acc[0][v]);
    }
    for (int v = 0; v < nv; ++v) {
        pop_vec sum = acc[0][v];
        for (int s = 1; s < split; ++s) sum = POP_ADD(sum, acc[s][v]);
        POP_STORE(out + v * POP_LANES, sum);
    }
}
#define POP_SWEEP(out, x, w, in, cols, fixed) \
    do { if (fixed) pop_vsweep(out, x, w, in, cols); else pop_sweep(out, x, w, in, cols); } while (0)
#else
#define POP_SWEEP(out, x, w, in, cols, fixed) pop_sweep(out, x, w, in, cols)
#endif

static inline __attribute__((always_inline)) void pop_rows(
    const float *restrict packed, const float *restrict obs, float *restrict out, int in, int hidden,
    int hp, int width, int lp, int logits, size_t stride, int first, int count, const int fixed)
{
    float gu[2 * CLEANRL_POP_MAX_HP] __attribute__((aligned(64)));
    float s[CLEANRL_POP_MAX_HP] __attribute__((aligned(64)));
    float o[CLEANRL_POP_MAX_WIDTH] __attribute__((aligned(64)));
    float h[CLEANRL_POP_MAX_WIDTH] __attribute__((aligned(64)));
    float x[CLEANRL_POP_MAX_WIDTH] __attribute__((aligned(64)));
    float y[CLEANRL_POP_MAX_LP] __attribute__((aligned(64)));
    for (int r = 0; r < count; ++r) {
        const float *restrict w1 = packed + (size_t)(first + r) * stride;
        const float *restrict d1 = w1 + (size_t)in * 2 * hp;
        const float *restrict w2 = d1 + (size_t)hidden * width;
        const float *restrict d2 = w2 + (size_t)width * 2 * hp;
        const float *restrict hd = d2 + (size_t)hidden * width;
        const float *restrict gain = hd + (size_t)width * lp;
        const float *restrict bias = gain + lp;
        const float *restrict ob = obs + (size_t)r * (size_t)in;

        /* h = normalize(situ(x W_g, x W_u) D1). SiTU runs over the zero-padded
         * width hp (situ(0, 0) = 0, never read) so it has no scalar tail. */
        POP_SWEEP(gu, ob, w1, in, 2 * hp, fixed);
        situ_glu(s, gu, gu + hp, hp);
        POP_SWEEP(o, s, d1, hidden, width, fixed);
        justnorm(h, o, 1, width);
        /* b = normalize(situ(8h W_g, 8h W_u) D2) */
        for (int c = 0; c < width; ++c) x[c] = 8.0f * h[c];
        POP_SWEEP(gu, x, w2, width, 2 * hp, fixed);
        situ_glu(s, gu, gu + hp, hp);
        POP_SWEEP(o, s, d2, hidden, width, fixed);
        justnorm(o, o, 1, width);
        /* x3 = 8 normalize(h + b) */
        for (int c = 0; c < width; ++c) o[c] = h[c] + o[c];
        justnorm(x, o, 1, width);
        for (int c = 0; c < width; ++c) x[c] = 8.0f * x[c];
        /* y = gain * (x3 HD + bias) */
        POP_SWEEP(y, x, hd, width, lp, fixed);
        float *restrict dst = out + (size_t)r * (size_t)logits;
        for (int t = 0; t < logits; ++t) dst[t] = gain[t] * (y[t] + bias[t]);
    }
}

int cleanrl_population_forward(const float *restrict packed, const float *restrict obs,
                               float *restrict out, int in, int hidden, int width,
                               int logits, int first, int count)
{
    const int hp = ceil16(hidden), lp = ceil16(logits);
    if (hp > CLEANRL_POP_MAX_HP || width > CLEANRL_POP_MAX_WIDTH || lp > CLEANRL_POP_MAX_LP
        || width % 16 || in <= 0 || hidden <= 0 || logits <= 0 || first < 0 || count < 0)
        return -1;
    const size_t stride = (size_t)cleanrl_population_stride(in, hidden, width, logits);
    /* meta_writer's shape (hidden 43, width 64, <= 16 logits) gets constant sweep
     * widths and the vector sweeps; every other shape takes the portable path. */
    if (hp == 48 && width == 64 && lp == 16)
        pop_rows(packed, obs, out, in, hidden, 48, 64, 16, logits, stride, first, count, 1);
    else
        pop_rows(packed, obs, out, in, hidden, hp, width, lp, logits, stride, first, count, 0);
    return 0;
}

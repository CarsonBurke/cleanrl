/* Host sampler for the autoregressive MTP-style Beta chain (``ar_mtp_chain.py``).
 *
 * Per row: x_0 = 8 h (h the actor trunk's unit latent), c = 0. For joint i:
 *   g, k   = gain_i * (R_i . (x_i - x_0))                         (zero for i = 0)
 *   logit m' = log sa - log sb + g sqrt(trigamma(1+sa) + trigamma(1+sb))
 *   nu'      = (sa + sb) exp(2 tanh(k / 2)),  alpha' = 1 + m' nu',  beta' = 1 + (1 - m') nu'
 *   u_i ~ Beta(alpha', beta'),  psi_i = 2 tanh((u_i - mean') / (2 sd'))  (conditional innovation)
 *   t = (psi_i, psi_i^2)
 *   c += Wd^T (silu(Wg^T x_i + P_i + T_i t) * (U_i t)),  x_{i+1} = 8 (h + c) / |h + c|
 *
 * Matrices are stored so every inner loop is an elementwise axpy over a
 * contiguous axis: with -ffp-contract=off and no reassociation, reductions
 * would stay scalar, axpys vectorize.
 *
 * Parameter block layout (float32, W = trunk width, H = chain width, L = d - 1):
 *   gate_t (W, H) | gate_pos (L, H) | gate_tok (L, 2, H) | up_tok (L, 2, H)
 *   | down_t (H, W) | readout (L, 2, W) | gain (L, 2)
 */
#include <math.h>
#include <stdint.h>
#include <string.h>

#define MAX_WIDTH 256

typedef struct {
    uint64_t s[4];
} rng_t;

static inline uint64_t rotl(uint64_t x, int k) { return (x << k) | (x >> (64 - k)); }

static inline uint64_t next_u64(rng_t *r) {
    const uint64_t result = rotl(r->s[0] + r->s[3], 23) + r->s[0];
    const uint64_t t = r->s[1] << 17;
    r->s[2] ^= r->s[0];
    r->s[3] ^= r->s[1];
    r->s[1] ^= r->s[2];
    r->s[0] ^= r->s[3];
    r->s[2] ^= t;
    r->s[3] = rotl(r->s[3], 45);
    return result;
}

static inline double uniform(rng_t *r) { return ((double)(next_u64(r) >> 11) + 0.5) * 0x1.0p-53; }

static inline double normal(rng_t *r) {
    double x, y, s;
    do {
        x = 2.0 * uniform(r) - 1.0;
        y = 2.0 * uniform(r) - 1.0;
        s = x * x + y * y;
    } while (s >= 1.0);
    return x * sqrt(-2.0 * log(s) / s);
}

/* Marsaglia-Tsang; every shape here is >= 1. */
static double gamma_ge1(rng_t *r, double shape) {
    const double d = shape - 1.0 / 3.0, c = 1.0 / sqrt(9.0 * d);
    for (;;) {
        double x, v;
        do {
            x = normal(r);
            v = 1.0 + c * x;
        } while (v <= 0.0);
        v = v * v * v;
        const double u = uniform(r);
        if (u < 1.0 - 0.0331 * x * x * x * x)
            return d * v;
        if (log(u) < 0.5 * x * x + d * (1.0 - v + log(v)))
            return d * v;
    }
}

static inline float softplusf(float x) { return x > 20.0f ? x : log1pf(expf(x)); }

static float trigammaf(float x) {
    float shift = 0.0f;
    while (x < 6.0f) {
        shift += 1.0f / (x * x);
        x += 1.0f;
    }
    const float r = 1.0f / x, r2 = r * r;
    return shift + r + 0.5f * r2 + r * r2 * (1.0f / 6.0f - r2 * (1.0f / 30.0f - r2 * (1.0f / 42.0f - r2 / 30.0f)));
}

void cleanrl_ar_mtp_seed(uint64_t *state, uint64_t seed) {
    for (int i = 0; i < 4; ++i) {
        uint64_t z = (seed += 0x9e3779b97f4a7c15ULL);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        state[i] = z ^ (z >> 31);
    }
}

/* hidden: (n, W) unit latents; head: (n, 2d) base Beta logits (pre-softplus);
 * params: packed block above; native/act: (n, d); conc: (n, d, 2). */
void cleanrl_ar_mtp_sample(const float *hidden, const float *head, const float *params,
                           uint64_t *state, const float *low, const float *span,
                           float *native_out, float *act_out, float *conc_out,
                           int n, int d, int width, int chain, float eps) {
    rng_t r = {{state[0], state[1], state[2], state[3]}};
    const int L = d - 1, W = width, H = chain;
    const float *gate_t = params;
    const float *gate_pos = gate_t + W * H;
    const float *gate_tok = gate_pos + L * H;
    const float *up_tok = gate_tok + L * 2 * H;
    const float *down_t = up_tok + L * 2 * H;
    const float *readout = down_t + H * W;
    const float *gain = readout + L * 2 * W;
    float x0[MAX_WIDTH], x[MAX_WIDTH], c[MAX_WIDTH], z[MAX_WIDTH], gate[MAX_WIDTH], act[MAX_WIDTH];

    for (int row = 0; row < n; ++row) {
        const float *h = hidden + (int64_t)row * W;
        const float *logits = head + (int64_t)row * 2 * d;
        for (int w = 0; w < W; ++w) {
            x0[w] = 8.0f * h[w];
            x[w] = x0[w];
            c[w] = 0.0f;
        }
        for (int i = 0; i < d; ++i) {
            float g = 0.0f, k = 0.0f;
            if (i > 0) {
                const float *rg = readout + (int64_t)(i - 1) * 2 * W, *rk = rg + W;
                for (int w = 0; w < W; ++w) {
                    const float diff = x[w] - x0[w];
                    g += rg[w] * diff;
                    k += rk[w] * diff;
                }
                g *= gain[2 * (i - 1)];
                k *= gain[2 * (i - 1) + 1];
            }
            const float sa = softplusf(logits[i]), sb = softplusf(logits[d + i]);
            const float sd_logit = sqrtf(trigammaf(1.0f + sa) + trigammaf(1.0f + sb));
            const float logit = logf(sa) - logf(sb) + g * sd_logit;
            const float nu_c = (sa + sb) * expf(2.0f * tanhf(0.5f * k));
            const float m = 1.0f / (1.0f + expf(-logit)), m_c = 1.0f / (1.0f + expf(logit));
            const float a_c = 1.0f + m * nu_c, b_c = 1.0f + m_c * nu_c;
            /* A NaN shape would spin Marsaglia-Tsang forever; surface it to the caller instead. */
            float u = NAN;
            if (isfinite(a_c) && isfinite(b_c)) {
                const double gx = gamma_ge1(&r, (double)a_c), gy = gamma_ge1(&r, (double)b_c);
                u = fminf(fmaxf((float)(gx / (gx + gy)), eps), 1.0f - eps);
            }
            const int64_t at = (int64_t)row * d + i;
            native_out[at] = u;
            act_out[at] = low[i] + span[i] * u;
            conc_out[2 * at] = a_c;
            conc_out[2 * at + 1] = b_c;
            if (i == L)
                break;

            const float total = a_c + b_c;
            const float sd = sqrtf(a_c * b_c / (total * total * (total + 1.0f)));
            const float psi = 2.0f * tanhf((u - a_c / total) / (2.0f * sd));
            const float t0 = psi, t1 = psi * psi;
            const float *pos = gate_pos + (int64_t)i * H;
            const float *gt0 = gate_tok + (int64_t)i * 2 * H, *gt1 = gt0 + H;
            const float *ut0 = up_tok + (int64_t)i * 2 * H, *ut1 = ut0 + H;
            for (int j = 0; j < H; ++j)
                gate[j] = pos[j] + gt0[j] * t0 + gt1[j] * t1;
            for (int w = 0; w < W; ++w) {
                const float xw = x[w], *col = gate_t + (int64_t)w * H;
                for (int j = 0; j < H; ++j)
                    gate[j] += xw * col[j];
            }
            for (int j = 0; j < H; ++j) {
                const float s = gate[j] / (1.0f + expf(-gate[j]));
                act[j] = s * (ut0[j] * t0 + ut1[j] * t1);
            }
            for (int j = 0; j < H; ++j) {
                const float aj = act[j], *col = down_t + (int64_t)j * W;
                for (int w = 0; w < W; ++w)
                    c[w] += aj * col[w];
            }
            float norm = 0.0f;
            for (int w = 0; w < W; ++w) {
                z[w] = h[w] + c[w];
                norm += z[w] * z[w];
            }
            const float scale = 8.0f / fmaxf(sqrtf(norm), 1e-12f);
            for (int w = 0; w < W; ++w)
                x[w] = z[w] * scale;
        }
    }
    memcpy(state, r.s, sizeof(r.s));
}

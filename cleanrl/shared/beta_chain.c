/* Host sampler for the coupled Beta chain (``cleanrl/shared/beta_chain.py``).
 *
 * Cell i is drawn from Beta(alpha_i', beta_i') whose mode and concentration are
 * the base Beta's, shifted by the bounded standardized deviations psi_j of the
 * cells already drawn (j < i):
 *
 *   logit m_i' = logit m_i + g_i * sqrt(trigamma(alpha_i) + trigamma(beta_i)),  g_i = sum_j G_ij psi_j
 *   nu_i'      = nu_i * exp(2 tanh(k_i / 2)),                                   k_i = sum_j K_ij psi_j
 *   alpha' = 1 + m' nu',  beta' = 1 + (1 - m') nu'
 *
 * with base alpha, beta = 1 + softplus(h), m = (alpha-1)/nu, nu = alpha+beta-2,
 * psi_j = 2 tanh((u_j - mean_j) / (2 sd_j)) under the base Beta of cell j.
 *
 * Head layout per row (d dims, P = d(d-1)/2 ordered pairs j < i at i(i-1)/2 + j):
 *   [alpha logits (d) | beta logits (d) | G (P) | K (P)]
 *
 * Draws use a per-sampler xoshiro256++ stream and Marsaglia-Tsang gamma
 * variates (every shape is >= 1, so no boosting): Beta = X / (X + Y).
 */
#include <math.h>
#include <stdint.h>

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

/* Uniform on (0, 1): 53 random bits, offset by half an ulp so log() is finite. */
static inline double uniform(rng_t *r) { return ((double)(next_u64(r) >> 11) + 0.5) * 0x1.0p-53; }

static inline double normal(rng_t *r) {
    /* Marsaglia polar method; the spare is discarded to keep the state simple. */
    double x, y, s;
    do {
        x = 2.0 * uniform(r) - 1.0;
        y = 2.0 * uniform(r) - 1.0;
        s = x * x + y * y;
    } while (s >= 1.0);
    return x * sqrt(-2.0 * log(s) / s);
}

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

/* Trigamma for x >= 1: recurrence up to 6, then the asymptotic series. */
static float trigammaf(float x) {
    float shift = 0.0f;
    while (x < 6.0f) {
        shift += 1.0f / (x * x);
        x += 1.0f;
    }
    const float r = 1.0f / x, r2 = r * r;
    return shift + r + 0.5f * r2 + r * r2 * (1.0f / 6.0f - r2 * (1.0f / 30.0f - r2 * (1.0f / 42.0f - r2 / 30.0f)));
}

void cleanrl_beta_chain_seed(uint64_t *state, uint64_t seed) {
    /* splitmix64 expansion of one seed into the xoshiro state. */
    for (int i = 0; i < 4; ++i) {
        uint64_t z = (seed += 0x9e3779b97f4a7c15ULL);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        state[i] = z ^ (z >> 31);
    }
}

/* head:  (n, stride) float32 actor outputs
 * state: (4,) uint64 xoshiro state, advanced in place
 * native_out: (n, d) float32 draws in [eps, 1 - eps]
 * act_out:    (n, d) physical actions low + span * native
 * conc_out:   (n, d, 2) float32 conditional alpha', beta' used for each draw
 */
void cleanrl_beta_chain_sample(const float *head, uint64_t *state, const float *low,
                               const float *span, float *native_out, float *act_out,
                               float *conc_out, int n, int d, int stride, int mode_coupling,
                               int precision_coupling, float eps) {
    rng_t r = {{state[0], state[1], state[2], state[3]}};
    const float *pair_g = 0, *pair_k = 0;
    const int pairs = d * (d - 1) / 2;
    for (int row = 0; row < n; ++row) {
        const float *h = head + (int64_t)row * stride;
        pair_g = h + 2 * d;
        pair_k = h + 2 * d + pairs;
        float psi[64];
        for (int i = 0; i < d; ++i) {
            const float sa = softplusf(h[i]), sb = softplusf(h[d + i]);
            const float alpha = 1.0f + sa, beta = 1.0f + sb, total = alpha + beta;
            const float sd = sqrtf(alpha * beta / (total * total * (total + 1.0f)));
            const float sd_logit = sqrtf(trigammaf(alpha) + trigammaf(beta));
            float g = 0.0f, k = 0.0f;
            const int offset = i * (i - 1) / 2;
            for (int j = 0; j < i; ++j) {
                if (mode_coupling)
                    g += pair_g[offset + j] * psi[j];
                if (precision_coupling)
                    k += pair_k[offset + j] * psi[j];
            }
            const float nu = sa + sb;
            const float logit = logf(sa) - logf(sb) + g * sd_logit;
            const float nu_c = nu * expf(2.0f * tanhf(0.5f * k));
            const float m = 1.0f / (1.0f + expf(-logit)), m_c = 1.0f / (1.0f + expf(logit));
            const float a_c = 1.0f + m * nu_c, b_c = 1.0f + m_c * nu_c;
            const double x = gamma_ge1(&r, (double)a_c), y = gamma_ge1(&r, (double)b_c);
            float u = (float)(x / (x + y));
            /* fmaxf would turn a NaN draw into eps; surface it to the caller instead. */
            u = isfinite(a_c) && isfinite(b_c) ? fminf(fmaxf(u, eps), 1.0f - eps) : NAN;
            const int64_t at = (int64_t)row * d + i;
            native_out[at] = u;
            act_out[at] = low[i] + span[i] * u;
            conc_out[2 * at] = a_c;
            conc_out[2 * at + 1] = b_c;
            psi[i] = 2.0f * tanhf((u - alpha / total) / (2.0f * sd));
        }
    }
    for (int i = 0; i < 4; ++i)
        state[i] = r.s[i];
}

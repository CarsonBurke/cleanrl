/* Host sampler for the ordered pairwise-energy ("energy sweep") policy.
 *
 * The model is defined by ``cleanrl/shared/energy_sweep.py``
 * (``EnergySweepSpec.conditional_logits``); this file evaluates the same
 * conditionals one action dimension at a time and draws from them, so the
 * actor's rollout never leaves the host. ``tests/test_energy_sweep.py`` pins
 * this kernel's conditionals to the torch reference.
 *
 * Head layout per row (d action dims, P = d(d-1)/2 ordered pairs):
 *   [alpha logits (d) | beta logits (d) | unary shape (2d) | pair tables (4P)]
 * Pair (i, j), j < i, is stored at index i(i-1)/2 + j as M[l][k] (row-major),
 * l indexing dim j's feature and k dim i's feature.
 */
#include <math.h>
#include <stdint.h>

#define MAX_BINS 256

static inline float softplusf(float x) {
    return x > 20.0f ? x : log1pf(expf(x));
}

/* head:     (n, stride) float32 head outputs, already readout-scaled
 * uniforms: (n, d, 2) float32 in [0, 1): categorical draw, in-bin jitter
 * grid:     (3, bins) float32: bin centre u, log u, log(1-u) (native units)
 * low/span: (d,) physical bounds
 * bins_out: (n, d) float32 sampled bin indices
 * act_out:  (n, d) float32 physical actions
 */
void cleanrl_energy_sweep_sample(const float *head, const float *uniforms, const float *grid,
                                 const float *low, const float *span, float *bins_out,
                                 float *act_out, int n, int d, int stride, int bins,
                                 int unary, int coupling, float bin_variance) {
    const float *centre = grid, *log_u = grid + bins, *log_1mu = grid + 2 * bins;
    float base[MAX_BINS], prob[MAX_BINS], psi1[MAX_BINS], psi2[MAX_BINS];
    float chosen[64][2];
    const float inverse_bins = 1.0f / (float)bins;
    for (int row = 0; row < n; ++row) {
        const float *h = head + (int64_t)row * stride;
        const float *shape = h + 2 * d;
        const float *pairs = h + 4 * d;
        for (int i = 0; i < d; ++i) {
            const float a = softplusf(h[i]), b = softplusf(h[d + i]);
            float peak = -INFINITY;
            for (int c = 0; c < bins; ++c) {
                base[c] = a * log_u[c] + b * log_1mu[c];
                peak = fmaxf(peak, base[c]);
            }
            float total = 0.0f;
            for (int c = 0; c < bins; ++c) {
                prob[c] = expf(base[c] - peak);
                total += prob[c];
            }
            float mean = 0.0f;
            for (int c = 0; c < bins; ++c) {
                prob[c] /= total;
                mean += prob[c] * centre[c];
            }
            float variance = bin_variance;
            for (int c = 0; c < bins; ++c) {
                const float delta = centre[c] - mean;
                variance += prob[c] * delta * delta;
            }
            const float half_inverse_scale = 0.5f / sqrtf(variance);
            float m1 = 0.0f, m2 = 0.0f;
            for (int c = 0; c < bins; ++c) {
                const float p1 = 2.0f * tanhf((centre[c] - mean) * half_inverse_scale);
                psi1[c] = p1;
                psi2[c] = 0.5f * p1 * p1;
                m1 += prob[c] * psi1[c];
                m2 += prob[c] * psi2[c];
            }
            float eta1 = 0.0f, eta2 = 0.0f;
            if (unary) {
                eta1 = shape[2 * i];
                eta2 = shape[2 * i + 1];
            }
            if (coupling) {
                const float *table = pairs + 4 * (i * (i - 1) / 2);
                for (int j = 0; j < i; ++j, table += 4) {
                    eta1 += table[0] * chosen[j][0] + table[2] * chosen[j][1];
                    eta2 += table[1] * chosen[j][0] + table[3] * chosen[j][1];
                }
            }
            peak = -INFINITY;
            for (int c = 0; c < bins; ++c) {
                psi1[c] -= m1;
                psi2[c] -= m2;
                base[c] += eta1 * psi1[c] + eta2 * psi2[c];
                peak = fmaxf(peak, base[c]);
            }
            total = 0.0f;
            for (int c = 0; c < bins; ++c) {
                prob[c] = expf(base[c] - peak);
                total += prob[c];
            }
            const float target = uniforms[((int64_t)row * d + i) * 2] * total;
            /* If rounding leaves target >= the running sum, fall back to the
             * last bin with mass, never to a bin the device scores at ~-inf. */
            float running = 0.0f;
            int pick = -1, last = 0;
            for (int c = 0; c < bins; ++c) {
                running += prob[c];
                if (prob[c] > 0.0f)
                    last = c;
                if (target < running && prob[c] > 0.0f) {
                    pick = c;
                    break;
                }
            }
            if (pick < 0)
                pick = last;
            chosen[i][0] = psi1[pick];
            chosen[i][1] = psi2[pick];
            const float jitter = uniforms[((int64_t)row * d + i) * 2 + 1];
            bins_out[(int64_t)row * d + i] = (float)pick;
            act_out[(int64_t)row * d + i] = low[i] + span[i] * (((float)pick + jitter) * inverse_bins);
        }
    }
}

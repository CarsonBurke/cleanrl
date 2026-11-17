/* Host Gibbs sampler for the symmetric pairwise action energy.
 *
 * The model is defined by ``cleanrl/shared/energy_gibbs.py``
 * (``EnergyGibbs.conditional_logits``). Every cell's full conditional given
 * all the other cells is a softmax over its bins; this kernel draws an
 * independent start from the unary energies, then runs ``sweeps`` systematic
 * scans that resample each cell from that conditional (CRAM's single-cell
 * Gibbs search, without the stopping rule).
 *
 * Head layout per row (d dims, P = d(d-1)/2 unordered pairs):
 *   [alpha logits (d) | beta logits (d) | unary shape (2d) | pair tables (4P)]
 * Pair {a, b}, a < b, sits at index b(b-1)/2 + a as T[l][k] (row-major), l
 * indexing a's feature and k b's. The pair energy is psi_a^T T psi_b.
 */
#include <math.h>
#include <stdint.h>

#define MAX_BINS 256
#define MAX_DIMS 16

static inline float softplusf(float x) {
    return x > 20.0f ? x : log1pf(expf(x));
}

/* Draw one cell: logits = base + eta . psi, inverse CDF at u. */
static int draw(const float *base, const float *psi1, const float *psi2, float eta1, float eta2,
                int bins, float u, float *scratch) {
    float peak = -INFINITY;
    for (int c = 0; c < bins; ++c) {
        scratch[c] = base[c] + eta1 * psi1[c] + eta2 * psi2[c];
        peak = fmaxf(peak, scratch[c]);
    }
    float total = 0.0f;
    for (int c = 0; c < bins; ++c) {
        scratch[c] = expf(scratch[c] - peak);
        total += scratch[c];
    }
    /* Rounding can leave target >= the running sum: fall back to the last
     * bin with mass, never to a bin the device scores near -inf. */
    const float target = u * total;
    float running = 0.0f;
    int last = 0;
    for (int c = 0; c < bins; ++c) {
        running += scratch[c];
        if (scratch[c] > 0.0f) {
            last = c;
            if (target < running)
                return c;
        }
    }
    return last;
}

/* head:     (n, stride) float32 head outputs, already readout-scaled
 * uniforms: (n, (sweeps + 2) * d) float32 in [0, 1): start, each sweep, jitter
 * grid:     (3, bins) float32: bin centre u, log u, log(1-u) (native units)
 * traj_out: (n, sweeps + 1, d) float32 cell values after the start and each sweep
 * act_out:  (n, d) physical actions of the final state
 * changed:  (1,) float32 accumulator of cells changed in the final sweep
 */
void cleanrl_energy_gibbs_sample(const float *head, const float *uniforms, const float *grid,
                                 const float *low, const float *span, float *traj_out,
                                 float *act_out, float *changed, int n, int d, int stride, int bins,
                                 int sweeps, int unary, int coupling, int jitter, int mode_start,
                                 float bin_variance) {
    const float *centre = grid, *log_u = grid + bins, *log_1mu = grid + 2 * bins;
    float base[MAX_DIMS][MAX_BINS], psi1[MAX_DIMS][MAX_BINS], psi2[MAX_DIMS][MAX_BINS];
    float scratch[MAX_BINS];
    int state[MAX_DIMS];
    const float inverse_bins = 1.0f / (float)bins;
    const int draws = (sweeps + 2) * d;
    float changes = 0.0f;
    for (int row = 0; row < n; ++row) {
        const float *h = head + (int64_t)row * stride;
        const float *shape = h + 2 * d;
        const float *pairs = h + 4 * d;
        const float *u = uniforms + (int64_t)row * draws;
        for (int i = 0; i < d; ++i) {
            const float a = softplusf(h[i]), b = softplusf(h[d + i]);
            float peak = -INFINITY;
            for (int c = 0; c < bins; ++c) {
                base[i][c] = a * log_u[c] + b * log_1mu[c];
                peak = fmaxf(peak, base[i][c]);
            }
            float total = 0.0f;
            for (int c = 0; c < bins; ++c) {
                scratch[c] = expf(base[i][c] - peak);
                total += scratch[c];
            }
            float mean = 0.0f;
            for (int c = 0; c < bins; ++c) {
                scratch[c] /= total;
                mean += scratch[c] * centre[c];
            }
            float variance = bin_variance;
            for (int c = 0; c < bins; ++c) {
                const float delta = centre[c] - mean;
                variance += scratch[c] * delta * delta;
            }
            const float half_inverse_scale = 0.5f / sqrtf(variance);
            float m1 = 0.0f, m2 = 0.0f;
            for (int c = 0; c < bins; ++c) {
                const float p1 = 2.0f * tanhf((centre[c] - mean) * half_inverse_scale);
                psi1[i][c] = p1;
                psi2[i][c] = 0.5f * p1 * p1;
                m1 += scratch[c] * psi1[i][c];
                m2 += scratch[c] * psi2[i][c];
            }
            for (int c = 0; c < bins; ++c) {
                psi1[i][c] -= m1;
                psi2[i][c] -= m2;
            }
            const float e1 = unary ? shape[2 * i] : 0.0f, e2 = unary ? shape[2 * i + 1] : 0.0f;
            if (mode_start) {
                /* Deterministic start at the unary mode: no score, no wasted noise. */
                int best = 0;
                float top = -INFINITY;
                for (int c = 0; c < bins; ++c) {
                    const float value = base[i][c] + e1 * psi1[i][c] + e2 * psi2[i][c];
                    if (value > top) {
                        top = value;
                        best = c;
                    }
                }
                state[i] = best;
            } else {
                state[i] = draw(base[i], psi1[i], psi2[i], e1, e2, bins, u[i], scratch);
            }
        }
        float *traj = traj_out + (int64_t)row * (sweeps + 1) * d;
        for (int i = 0; i < d; ++i)
            traj[i] = (float)state[i];
        for (int sweep = 0; sweep < sweeps; ++sweep) {
            const float *us = u + (sweep + 1) * d;
            for (int i = 0; i < d; ++i) {
                float eta1 = unary ? shape[2 * i] : 0.0f, eta2 = unary ? shape[2 * i + 1] : 0.0f;
                if (coupling) {
                    for (int j = 0; j < d; ++j) {
                        if (j == i)
                            continue;
                        const float q1 = psi1[j][state[j]], q2 = psi2[j][state[j]];
                        if (j < i) {  /* pair {j, i}: T[l=j][k=i] */
                            const float *t = pairs + 4 * (i * (i - 1) / 2 + j);
                            eta1 += t[0] * q1 + t[2] * q2;
                            eta2 += t[1] * q1 + t[3] * q2;
                        } else {      /* pair {i, j}: T[l=i][k=j] */
                            const float *t = pairs + 4 * (j * (j - 1) / 2 + i);
                            eta1 += t[0] * q1 + t[1] * q2;
                            eta2 += t[2] * q1 + t[3] * q2;
                        }
                    }
                }
                const int next = draw(base[i], psi1[i], psi2[i], eta1, eta2, bins, us[i], scratch);
                if (sweep == sweeps - 1 && next != state[i])
                    changes += 1.0f;
                state[i] = next;
            }
            for (int i = 0; i < d; ++i)
                traj[(sweep + 1) * d + i] = (float)state[i];
        }
        const float *uj = u + (sweeps + 1) * d;
        for (int i = 0; i < d; ++i) {
            const float offset = jitter ? uj[i] : 0.5f;
            act_out[(int64_t)row * d + i] = low[i] + span[i] * (((float)state[i] + offset) * inverse_bins);
        }
    }
    changed[0] += changes;
}

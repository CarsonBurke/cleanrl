/* Fast OpenMP C Policy-Guided RK4-Verified Residual MPPI Kernel (v12).
 *
 * Evaluates a GPU-trained TD3 actor (17 -> 128 ReLU -> 128 ReLU -> 6 Tanh)
 * directly inside the C mj_step loop, applying residual perturbations dU on
 * [0..H_ctrl-1] while the closed-loop actor stabilizes [H_ctrl..H-1], then
 * verifies the top K_rk4 realized action sequences open-loop on RK4 dt=0.01.
 */
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <omp.h>
#include "mujoco/mujoco.h"

#define NQ 9
#define NV 9
#define NU 6
#define OBS_DIM 17
#define H1_DIM 128
#define H2_DIM 128
#define FRAME_SKIP 5
#define DT_STEP 0.05
#define CTRL_W 0.1
#define MAX_H 64

typedef struct { uint64_t s[4]; } RngState;
static inline uint64_t rotl64(uint64_t x, int k) { return (x << k) | (x >> (64 - k)); }
static inline uint64_t xoshiro_next(RngState *r) {
    uint64_t res = rotl64(r->s[0] + r->s[3], 23) + r->s[0];
    uint64_t t = r->s[1] << 17;
    r->s[2] ^= r->s[0]; r->s[3] ^= r->s[1]; r->s[1] ^= r->s[2]; r->s[0] ^= r->s[3];
    r->s[2] ^= t; r->s[3] = rotl64(r->s[3], 45);
    return res;
}
static inline double rng_uniform(RngState *r) {
    return (double)(xoshiro_next(r) >> 11) * (1.0 / 9007199254740992.0);
}
static inline void rng_gauss2(RngState *r, double *z0, double *z1) {
    double u1 = rng_uniform(r); if (u1 < 1e-12) u1 = 1e-12;
    double u2 = rng_uniform(r);
    double rad = sqrt(-2.0 * log(u1)), ang = 6.28318530717958647692 * u2;
    *z0 = rad * cos(ang); *z1 = rad * sin(ang);
}
static uint64_t splitmix64(uint64_t *x) {
    uint64_t z = (*x += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}
static inline double clamp1(double v) { return v > 1.0 ? 1.0 : (v < -1.0 ? -1.0 : v); }

typedef struct { int idx; double val; } IdxVal;
static int cmp_desc(const void *a, const void *b) {
    double va = ((const IdxVal *)a)->val, vb = ((const IdxVal *)b)->val;
    return (va < vb) ? 1 : ((va > vb) ? -1 : 0);
}

/* Actor weights layout: W1[128,17], b1[128], W2[128,128], b2[128], W3[6,128], b3[6] */
static inline void td3_actor_forward(const double *th, const mjData *d, double u[NU]) {
    double obs[OBS_DIM];
    for (int j = 0; j < 8; ++j) obs[j] = d->qpos[1 + j];
    for (int j = 0; j < 9; ++j) obs[8 + j] = d->qvel[j];

    const double *W1 = th;
    const double *b1 = W1 + H1_DIM * OBS_DIM;
    const double *W2 = b1 + H1_DIM;
    const double *b2 = W2 + H2_DIM * H1_DIM;
    const double *W3 = b2 + H2_DIM;
    const double *b3 = W3 + NU * H2_DIM;

    double h1[H1_DIM], h2[H2_DIM];
    for (int i = 0; i < H1_DIM; ++i) {
        const double *row = W1 + i * OBS_DIM;
        double acc = b1[i];
        for (int j = 0; j < OBS_DIM; ++j) acc += row[j] * obs[j];
        h1[i] = acc > 0.0 ? acc : 0.0;
    }
    for (int i = 0; i < H2_DIM; ++i) {
        const double *row = W2 + i * H1_DIM;
        double acc = b2[i];
        for (int j = 0; j < H1_DIM; ++j) acc += row[j] * h1[j];
        h2[i] = acc > 0.0 ? acc : 0.0;
    }
    for (int o = 0; o < NU; ++o) {
        const double *row = W3 + o * H2_DIM;
        double acc = b3[o];
        for (int j = 0; j < H2_DIM; ++j) acc += row[j] * h2[j];
        u[o] = tanh(acc);
    }
}

typedef struct {
    mjModel *mc;
    mjModel *mrk4;
    int nthreads, max_N, max_H;
    mjData **dc, **dr;
    RngState *rngs;
    double *dU;     /* [max_N, max_H, 6] */
    double *U_real; /* [max_N, max_H, 6] */
    double *sc_c, *sc_f;
    int *ok_c, *ok_f, *surv_f;
    IdxVal *sort_buf;
} PolicyMPPIEngine;

PolicyMPPIEngine *engine_create(const char *xml_path, int nthreads, int max_N, int max_H, uint64_t seed) {
    char err[1024] = "";
    mjModel *mc = mj_loadXML(xml_path, NULL, err, sizeof(err));
    if (!mc) return NULL;
    mjModel *mrk4 = mj_loadXML(xml_path, NULL, err, sizeof(err));
    if (!mrk4) { mj_deleteModel(mc); return NULL; }
    mrk4->opt.integrator = mjINT_RK4;

    PolicyMPPIEngine *e = (PolicyMPPIEngine *)calloc(1, sizeof(PolicyMPPIEngine));
    e->mc = mc; e->mrk4 = mrk4;
    e->nthreads = nthreads > 0 ? nthreads : 1;
    e->max_N = max_N; e->max_H = max_H;
    e->dc = (mjData **)calloc(e->nthreads, sizeof(mjData *));
    e->dr = (mjData **)calloc(e->nthreads, sizeof(mjData *));
    e->rngs = (RngState *)calloc(e->nthreads, sizeof(RngState));
    uint64_t sm = seed + 0xfeedfacecafebeefULL;
    for (int t = 0; t < e->nthreads; ++t) {
        e->dc[t] = mj_makeData(mc);
        e->dr[t] = mj_makeData(mrk4);
        for (int k = 0; k < 4; ++k) e->rngs[t].s[k] = splitmix64(&sm);
    }
    size_t n = (size_t)max_N;
    e->dU = (double *)malloc(n * (size_t)max_H * NU * sizeof(double));
    e->U_real = (double *)malloc(n * (size_t)max_H * NU * sizeof(double));
    e->sc_c = (double *)malloc(n * sizeof(double));
    e->sc_f = (double *)malloc(n * sizeof(double));
    e->ok_c = (int *)malloc(n * sizeof(int));
    e->ok_f = (int *)malloc(n * sizeof(int));
    e->surv_f = (int *)malloc(n * sizeof(int));
    e->sort_buf = (IdxVal *)malloc(n * sizeof(IdxVal));
    return e;
}

void engine_destroy(PolicyMPPIEngine *e) {
    if (!e) return;
    for (int t = 0; t < e->nthreads; ++t) {
        if (e->dc[t]) mj_deleteData(e->dc[t]);
        if (e->dr[t]) mj_deleteData(e->dr[t]);
    }
    free(e->dc); free(e->dr); free(e->rngs);
    free(e->dU); free(e->U_real);
    free(e->sc_c); free(e->sc_f); free(e->ok_c); free(e->ok_f); free(e->surv_f);
    free(e->sort_buf);
    mj_deleteModel(e->mc); mj_deleteModel(e->mrk4);
    free(e);
}

int engine_residual_plan(
    PolicyMPPIEngine *e,
    const double *s0,
    const double *w0,
    const double *theta,
    double *mean_du_io,        /* [H_ctrl, 6] */
    double *pbest_du_io,       /* [H_ctrl, 6] */
    int H,
    int H_ctrl,
    int N,
    int K_rk4,
    int iters,
    double temp,
    double sigma,
    double term_eff,
    int k_vx,
    double max_jv,
    double pen_thresh,
    double pen_weight,
    double *out_best_U_real,   /* [H, 6] */
    double *out_best_du,       /* [H_ctrl, 6] */
    double *out_best_score
) {
    mjData *d0 = e->dc[0];
    memcpy(d0->qpos, s0, NQ * sizeof(double));
    memcpy(d0->qvel, s0 + NQ, NV * sizeof(double));
    memcpy(d0->qacc_warmstart, w0, NV * sizeof(double));
    d0->time = 0.0;
    mj_kinematics(e->mc, d0);
    mj_comPos(e->mc, d0);
    const double x0_com = d0->subtree_com[3];
    const double inv_sub = 1.0 / (double)FRAME_SKIP;
    const int k_tail = (k_vx < H) ? k_vx : H;

    double best_score = -1e18;
    int found_any = 0;
    memset(out_best_du, 0, (size_t)H_ctrl * NU * sizeof(double));

    for (int it = 0; it < iters; ++it) {
        /* Fixed slots: 0=zero residual (exact TD3 policy), 1=mean_du, 2=pbest_du */
        const int n_fixed = 3;
        memset(e->dU + 0 * (size_t)H_ctrl * NU, 0, (size_t)H_ctrl * NU * sizeof(double));
        memcpy(e->dU + 1 * (size_t)H_ctrl * NU, mean_du_io, (size_t)H_ctrl * NU * sizeof(double));
        memcpy(e->dU + 2 * (size_t)H_ctrl * NU, pbest_du_io, (size_t)H_ctrl * NU * sizeof(double));

        const int n_samp = N - n_fixed;
        const int half_samp = n_fixed + n_samp / 2;

        #pragma omp parallel for num_threads(e->nthreads) schedule(dynamic, 16)
        for (int i = 0; i < N; ++i) {
            const int tid = omp_get_thread_num();
            double *du_i = e->dU + (size_t)i * (size_t)H_ctrl * NU;
            if (i >= n_fixed) {
                RngState *rng = &e->rngs[tid];
                const double *ctr = (i < half_samp) ? mean_du_io : pbest_du_io;
                for (int step = 0; step < H_ctrl; ++step) {
                    double z[NU];
                    rng_gauss2(rng, &z[0], &z[1]);
                    rng_gauss2(rng, &z[2], &z[3]);
                    rng_gauss2(rng, &z[4], &z[5]);
                    const double *c_s = ctr + (size_t)step * NU;
                    double *d_s = du_i + (size_t)step * NU;
                    for (int j = 0; j < NU; ++j) d_s[j] = c_s[j] + sigma * z[j];
                }
            }

            mjData *d = e->dc[tid];
            memcpy(d->qpos, s0, NQ * sizeof(double));
            memcpy(d->qvel, s0 + NQ, NV * sizeof(double));
            memcpy(d->qacc_warmstart, w0, NV * sizeof(double));
            d->time = 0.0;
            memset(d->warning, 0, sizeof(d->warning));

            double xcom_hist[MAX_H + 1];
            xcom_hist[0] = x0_com;
            double ctrl_sq = 0.0, max_jv_seen = 0.0, min_dist_seen = 1e9, pen_excess = 0.0;
            int ok = 1;
            double *ur_base = e->U_real + (size_t)i * (size_t)H * NU;

            for (int step = 0; step < H; ++step) {
                double u[NU];
                td3_actor_forward(theta, d, u);
                if (step < H_ctrl) {
                    const double *du = du_i + (size_t)step * NU;
                    for (int j = 0; j < NU; ++j) u[j] = clamp1(u[j] + du[j]);
                }
                double *ur = ur_base + (size_t)step * NU;
                for (int j = 0; j < NU; ++j) {
                    ur[j] = u[j];
                    d->ctrl[j] = u[j];
                    ctrl_sq += u[j] * u[j];
                }
                for (int s = 0; s < FRAME_SKIP; ++s) {
                    mj_step(e->mc, d);
                    if (!isfinite(d->qpos[0]) || d->warning[mjWARN_BADQPOS].number ||
                        d->warning[mjWARN_BADQVEL].number || d->warning[mjWARN_BADQACC].number) {
                        ok = 0; break;
                    }
                    if (step > 0 || s > 0) {
                        for (int c = 0; c < d->ncon; ++c) {
                            double dist = d->contact[c].dist;
                            if (dist < min_dist_seen) min_dist_seen = dist;
                            if (dist < -pen_thresh) { double ex = -pen_thresh - dist; pen_excess += ex * ex; }
                        }
                    }
                    for (int j = 3; j < NV; ++j) {
                        double av = fabs(d->qvel[j]);
                        if (av > max_jv_seen) max_jv_seen = av;
                    }
                    if (max_jv_seen > 80.0 || min_dist_seen < -0.10) { ok = 0; break; }
                }
                if (!ok) break;
                xcom_hist[step + 1] = d->subtree_com[3];
            }
            if (ok && max_jv_seen > max_jv) ok = 0;
            if (ok) {
                double R_raw = (xcom_hist[H] - x0_com) / DT_STEP - CTRL_W * ctrl_sq;
                double vx_end = (k_tail > 0) ? (xcom_hist[H] - xcom_hist[H - k_tail]) / ((double)k_tail * DT_STEP) : 0.0;
                e->sc_c[i] = R_raw + term_eff * vx_end - pen_weight * (pen_excess * inv_sub);
            } else {
                e->sc_c[i] = -1e18;
            }
            e->ok_c[i] = ok;
        }

        int nf = 0;
        for (int i = 0; i < N; ++i) {
            if (e->ok_c[i]) { e->sort_buf[nf].idx = i; e->sort_buf[nf].val = e->sc_c[i]; nf++; }
        }
        if (nf == 0) continue;
        qsort(e->sort_buf, (size_t)nf, sizeof(IdxVal), cmp_desc);
        int K = (nf < K_rk4) ? nf : K_rk4;
        for (int k = 0; k < K; ++k) e->surv_f[k] = e->sort_buf[k].idx;
        /* Always verify slot 0 (base policy) on RK4 if feasible */
        if (e->ok_c[0]) {
            int has0 = 0;
            for (int k = 0; k < K; ++k) if (e->surv_f[k] == 0) has0 = 1;
            if (!has0) e->surv_f[K - 1] = 0;
        }

        /* Stage 2: Open-loop RK4 dt=0.01 verification of realized actions */
        #pragma omp parallel for num_threads(e->nthreads) schedule(dynamic, 4)
        for (int k = 0; k < K; ++k) {
            int orig = e->surv_f[k];
            const int tid = omp_get_thread_num();
            mjData *d = e->dr[tid];
            double xcom_hist[MAX_H + 1];

            memcpy(d->qpos, s0, NQ * sizeof(double));
            memcpy(d->qvel, s0 + NQ, NV * sizeof(double));
            memcpy(d->qacc_warmstart, w0, NV * sizeof(double));
            d->time = 0.0;
            memset(d->warning, 0, sizeof(d->warning));

            xcom_hist[0] = x0_com;
            double ctrl_sq = 0.0, max_jv_seen = 0.0, min_dist_seen = 1e9, pen_excess = 0.0;
            int ok = 1;
            const double *ur_base = e->U_real + (size_t)orig * (size_t)H * NU;
            for (int step = 0; step < H; ++step) {
                const double *u = ur_base + (size_t)step * NU;
                for (int j = 0; j < NU; ++j) { d->ctrl[j] = u[j]; ctrl_sq += u[j] * u[j]; }
                for (int s = 0; s < FRAME_SKIP; ++s) {
                    mj_step(e->mrk4, d);
                    if (!isfinite(d->qpos[0]) || d->warning[mjWARN_BADQPOS].number ||
                        d->warning[mjWARN_BADQVEL].number || d->warning[mjWARN_BADQACC].number) {
                        ok = 0; break;
                    }
                    if (step > 0 || s > 0) {
                        for (int c = 0; c < d->ncon; ++c) {
                            double dist = d->contact[c].dist;
                            if (dist < min_dist_seen) min_dist_seen = dist;
                            if (dist < -pen_thresh) { double ex = -pen_thresh - dist; pen_excess += ex * ex; }
                        }
                    }
                    for (int j = 3; j < NV; ++j) {
                        double av = fabs(d->qvel[j]);
                        if (av > max_jv_seen) max_jv_seen = av;
                    }
                    if (max_jv_seen > 80.0 || min_dist_seen < -0.10) { ok = 0; break; }
                }
                if (!ok) break;
                xcom_hist[step + 1] = d->subtree_com[3];
            }
            if (ok && max_jv_seen > max_jv) ok = 0;
            if (ok) {
                double R_raw = (xcom_hist[H] - x0_com) / DT_STEP - CTRL_W * ctrl_sq;
                double vx_end = (k_tail > 0) ? (xcom_hist[H] - xcom_hist[H - k_tail]) / ((double)k_tail * DT_STEP) : 0.0;
                double Rf = R_raw + term_eff * vx_end - pen_weight * (pen_excess * inv_sub);
                double Rc = e->sc_c[orig];
                e->sc_f[k] = (Rc < Rf) ? Rc : Rf;
            } else {
                e->sc_f[k] = -1e18;
            }
            e->ok_f[k] = ok;
        }

        int n_good = 0, best_k = -1;
        double r_max = -1e18, r_sum = 0.0;
        for (int k = 0; k < K; ++k) {
            if (e->ok_f[k]) {
                double r = e->sc_f[k];
                if (r > r_max) { r_max = r; best_k = k; }
                r_sum += r; n_good++;
            }
        }
        if (n_good == 0) continue;

        if (r_max > best_score) {
            best_score = r_max;
            found_any = 1;
            int orig = e->surv_f[best_k];
            memcpy(out_best_U_real, e->U_real + (size_t)orig * (size_t)H * NU, (size_t)H * NU * sizeof(double));
            memcpy(out_best_du, e->dU + (size_t)orig * (size_t)H_ctrl * NU, (size_t)H_ctrl * NU * sizeof(double));
            memcpy(pbest_du_io, out_best_du, (size_t)H_ctrl * NU * sizeof(double));
        }

        double r_mean = r_sum / (double)n_good, r_var = 0.0;
        for (int k = 0; k < K; ++k) {
            if (e->ok_f[k]) { double df = e->sc_f[k] - r_mean; r_var += df * df; }
        }
        double denom = temp * sqrt(r_var / (double)n_good) + 1e-8;
        double w_sum = 0.0, weights[512];
        for (int k = 0; k < K; ++k) {
            if (e->ok_f[k]) { weights[k] = exp((e->sc_f[k] - r_max) / denom); w_sum += weights[k]; }
            else weights[k] = 0.0;
        }
        memset(mean_du_io, 0, (size_t)H_ctrl * NU * sizeof(double));
        double inv_w = 1.0 / w_sum;
        for (int k = 0; k < K; ++k) {
            if (weights[k] > 0.0) {
                double wk = weights[k] * inv_w;
                int orig = e->surv_f[k];
                const double *duk = e->dU + (size_t)orig * (size_t)H_ctrl * NU;
                for (int idx = 0; idx < H_ctrl * NU; ++idx) mean_du_io[idx] += wk * duk[idx];
            }
        }
    }

    *out_best_score = best_score;
    return found_any;
}

/* 100% Fused C+OpenMP 3-Stage Successive-Halving DT-Robust MPPI Engine (v9).
 *
 * Eliminates all per-iteration Python overhead (~52s saved vs v6A):
 *  - Thread-local xoshiro256++ + Box-Muller + fast AR(1) colored noise in C
 *  - Dual-center (50% mean, 50% prev_best) + periodic tail-tiled fixed slots
 *  - 3-stage coarse halving (H1 -> H2 -> H) with exact MuJoCo state resume
 *    and 15% Stage-1 spin-diverse survivor slots
 *  - Stage-4 h=0.005 fine verification (min(R_c, R_f))
 *  - Soft joint-speed barrier (>42 rad/s) + soft penetration penalty (>4.5 cm)
 *  - In-C MPPI softmax update & elite tracking across all I iterations
 *  - Zero heap allocation per call (all workspace buffers pre-allocated once).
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
#define STATE_DIM 27 /* qpos[9] + qvel[9] + qacc_warmstart[9] */
#define ACC_DIM 5    /* ctrl_sq, max_jv, min_dist, pen_excess, jv_excess */
#define FRAME_SKIP 5
#define DT_STEP 0.05
#define CTRL_W 0.1
#define MAX_H 128

typedef struct {
    uint64_t s[4];
} RngState;

static inline uint64_t rotl64(uint64_t x, int k) {
    return (x << k) | (x >> (64 - k));
}

static inline uint64_t xoshiro_next(RngState *r) {
    uint64_t res = rotl64(r->s[0] + r->s[3], 23) + r->s[0];
    uint64_t t = r->s[1] << 17;
    r->s[2] ^= r->s[0];
    r->s[3] ^= r->s[1];
    r->s[1] ^= r->s[2];
    r->s[0] ^= r->s[3];
    r->s[2] ^= t;
    r->s[3] = rotl64(r->s[3], 45);
    return res;
}

static inline double rng_uniform(RngState *r) {
    return (double)(xoshiro_next(r) >> 11) * (1.0 / 9007199254740992.0);
}

static inline void rng_gauss2(RngState *r, double *z0, double *z1) {
    double u1 = rng_uniform(r);
    if (u1 < 1e-12) u1 = 1e-12;
    double u2 = rng_uniform(r);
    double rad = sqrt(-2.0 * log(u1));
    double ang = 6.28318530717958647692 * u2;
    *z0 = rad * cos(ang);
    *z1 = rad * sin(ang);
}

static uint64_t splitmix64(uint64_t *x) {
    uint64_t z = (*x += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static inline double clamp1(double v) {
    return v > 1.0 ? 1.0 : (v < -1.0 ? -1.0 : v);
}

typedef struct {
    int idx;
    double val;
} IdxVal;

static int cmp_desc(const void *a, const void *b) {
    double va = ((const IdxVal *)a)->val;
    double vb = ((const IdxVal *)b)->val;
    return (va < vb) ? 1 : ((va > vb) ? -1 : 0);
}

typedef struct {
    mjModel *mc;
    mjModel *mf;
    int nthreads;
    int max_N1;
    int max_H;
    mjData **dc;
    mjData **df;
    RngState *rngs;
    /* Pre-allocated scratch buffers */
    double *U;          /* [max_N1, max_H, 6] */
    double *st1;        /* [max_N1, 27] */
    double *acc1;       /* [max_N1, 5] */
    double *sc1;        /* [max_N1] */
    double *wy1;        /* [max_N1] */
    int *ok1;           /* [max_N1] */
    double *st2;        /* [max_N1, 27] */
    double *acc2;       /* [max_N1, 5] */
    double *sc2;        /* [max_N1] */
    int *ok2;           /* [max_N1] */
    double *sc3;        /* [max_N1] */
    int *ok3;           /* [max_N1] */
    double *sc_f;       /* [max_N1] */
    int *ok_f;          /* [max_N1] */
    int *surv2;         /* [max_N1] */
    int *surv3;         /* [max_N1] */
    int *surv_f;        /* [max_N1] */
    uint8_t *seen;      /* [max_N1] */
    IdxVal *sort_buf;   /* [max_N1] */
    IdxVal *sort_buf2;  /* [max_N1] */
} TurboEngine;

TurboEngine *engine_create(const char *xml_path, int nthreads, int max_N1, int max_H, uint64_t seed) {
    char err[1024] = "";
    mjModel *mc = mj_loadXML(xml_path, NULL, err, sizeof(err));
    if (!mc) return NULL;
    mjModel *mf = mj_loadXML(xml_path, NULL, err, sizeof(err));
    if (!mf) { mj_deleteModel(mc); return NULL; }
    mf->opt.timestep = mc->opt.timestep * 0.5;

    TurboEngine *e = (TurboEngine *)calloc(1, sizeof(TurboEngine));
    e->mc = mc;
    e->mf = mf;
    e->nthreads = nthreads > 0 ? nthreads : 1;
    e->max_N1 = max_N1;
    e->max_H = max_H;
    e->dc = (mjData **)calloc(e->nthreads, sizeof(mjData *));
    e->df = (mjData **)calloc(e->nthreads, sizeof(mjData *));
    e->rngs = (RngState *)calloc(e->nthreads, sizeof(RngState));
    uint64_t sm = seed + 0x123456789abcdefULL;
    for (int t = 0; t < e->nthreads; ++t) {
        e->dc[t] = mj_makeData(mc);
        e->df[t] = mj_makeData(mf);
        for (int k = 0; k < 4; ++k) e->rngs[t].s[k] = splitmix64(&sm);
    }

    size_t n = (size_t)max_N1;
    e->U = (double *)malloc(n * (size_t)max_H * NU * sizeof(double));
    e->st1 = (double *)malloc(n * STATE_DIM * sizeof(double));
    e->acc1 = (double *)malloc(n * ACC_DIM * sizeof(double));
    e->sc1 = (double *)malloc(n * sizeof(double));
    e->wy1 = (double *)malloc(n * sizeof(double));
    e->ok1 = (int *)malloc(n * sizeof(int));
    e->st2 = (double *)malloc(n * STATE_DIM * sizeof(double));
    e->acc2 = (double *)malloc(n * ACC_DIM * sizeof(double));
    e->sc2 = (double *)malloc(n * sizeof(double));
    e->ok2 = (int *)malloc(n * sizeof(int));
    e->sc3 = (double *)malloc(n * sizeof(double));
    e->ok3 = (int *)malloc(n * sizeof(int));
    e->sc_f = (double *)malloc(n * sizeof(double));
    e->ok_f = (int *)malloc(n * sizeof(int));
    e->surv2 = (int *)malloc(n * sizeof(int));
    e->surv3 = (int *)malloc(n * sizeof(int));
    e->surv_f = (int *)malloc(n * sizeof(int));
    e->seen = (uint8_t *)malloc(n);
    e->sort_buf = (IdxVal *)malloc(n * sizeof(IdxVal));
    e->sort_buf2 = (IdxVal *)malloc(n * sizeof(IdxVal));
    return e;
}

void engine_destroy(TurboEngine *e) {
    if (!e) return;
    for (int t = 0; t < e->nthreads; ++t) {
        if (e->dc[t]) mj_deleteData(e->dc[t]);
        if (e->df[t]) mj_deleteData(e->df[t]);
    }
    free(e->dc); free(e->df); free(e->rngs);
    free(e->U); free(e->st1); free(e->acc1); free(e->sc1); free(e->wy1); free(e->ok1);
    free(e->st2); free(e->acc2); free(e->sc2); free(e->ok2);
    free(e->sc3); free(e->ok3); free(e->sc_f); free(e->ok_f);
    free(e->surv2); free(e->surv3); free(e->surv_f);
    free(e->seen); free(e->sort_buf); free(e->sort_buf2);
    mj_deleteModel(e->mc);
    mj_deleteModel(e->mf);
    free(e);
}

/* Helper: step from t_start to t_end on coarse model, updating state & acc. */
static int rollout_segment_coarse(
    const mjModel *m, mjData *d,
    const double *u_base, int t_start, int t_end,
    double x0, double *acc, /* [5] in/out */
    int k_vx, double term_w, double max_jv, double jv_soft, double jv_weight,
    double pen_thresh, double pen_weight,
    double *out_score, double *out_wy
) {
    const double inv_sub = 1.0 / (double)FRAME_SKIP;
    const int len = t_end - t_start;
    const int k = (k_vx < len) ? k_vx : len;
    double x_hist[MAX_H + 1];
    x_hist[0] = d->qpos[0];

    double ctrl_sq = acc[0], max_jv_seen = acc[1], min_dist_seen = acc[2];
    double pen_excess = acc[3], jv_excess = acc[4], wy_sum = 0.0;
    int ok = 1;

    for (int step = 0; step < len; ++step) {
        const int gstep = t_start + step;
        const double *u = u_base + (size_t)gstep * NU;
        for (int j = 0; j < NU; ++j) {
            d->ctrl[j] = u[j];
            ctrl_sq += u[j] * u[j];
        }
        for (int s = 0; s < FRAME_SKIP; ++s) {
            mj_step(m, d);
            if (!isfinite(d->qpos[0]) || d->warning[mjWARN_BADQPOS].number ||
                d->warning[mjWARN_BADQVEL].number || d->warning[mjWARN_BADQACC].number) {
                ok = 0; break;
            }
            if (gstep > 0 || s > 0) {
                for (int c = 0; c < d->ncon; ++c) {
                    double dist = d->contact[c].dist;
                    if (dist < min_dist_seen) min_dist_seen = dist;
                    if (dist < -pen_thresh) {
                        double ex = -pen_thresh - dist;
                        pen_excess += ex * ex;
                    }
                }
            }
            for (int j = 3; j < NV; ++j) {
                double av = fabs(d->qvel[j]);
                if (av > max_jv_seen) max_jv_seen = av;
                if (av > jv_soft) {
                    double ex = av - jv_soft;
                    jv_excess += ex * ex;
                }
            }
            if (max_jv_seen > 80.0 || min_dist_seen < -0.10) { ok = 0; break; }
        }
        if (!ok) break;
        x_hist[step + 1] = d->qpos[0];
        wy_sum += d->qvel[2];
    }

    if (ok && max_jv_seen > max_jv) ok = 0;
    acc[0] = ctrl_sq; acc[1] = max_jv_seen; acc[2] = min_dist_seen;
    acc[3] = pen_excess; acc[4] = jv_excess;

    if (ok) {
        double R_raw = (x_hist[len] - x0) / DT_STEP - CTRL_W * ctrl_sq;
        double vx_end = (k > 0) ? (x_hist[len] - x_hist[len - k]) / ((double)k * DT_STEP) : 0.0;
        *out_score = R_raw + term_w * vx_end
                   - pen_weight * (pen_excess * inv_sub)
                   - jv_weight * (jv_excess * inv_sub);
        if (out_wy) *out_wy = wy_sum / (double)len;
    } else {
        *out_score = -1e18;
        if (out_wy) *out_wy = -1e9;
    }
    return ok;
}

/* Complete fused MPPI planning step (all `iters` iterations inside C).
 * Updates `mean_io[H, 6]` and `pbest_io[H, 6]` in place; writes best action plan
 * into `out_best_U[H, 6]`. Returns 1 if a valid dt-robust plan was found, 0 on fallback.
 */
int engine_mppi_plan(
    TurboEngine *e,
    const double *s0,          /* [18] */
    const double *w0,          /* [9] */
    double *mean_io,           /* [H, 6] in/out */
    double *pbest_io,          /* [H, 6] in/out */
    int H,
    int N1,
    int N2,
    int N3,
    int K_fine,
    int iters,
    int exec_steps,
    double temp,
    double sigma,
    double term_eff,
    int k_vx,
    double max_jv,
    double jv_soft,
    double jv_weight,
    double pen_thresh,
    double pen_weight,
    double *out_best_U,        /* [H, 6] */
    double *out_best_score     /* [1] */
) {
    const double x0 = s0[0];
    const int use_3stage = (H >= 24 && N2 < N1 && N3 < N2);
    const int H1 = use_3stage ? (H * 3) / 10 : H;   /* ~12 for H=40 */
    const int H2 = use_3stage ? (H * 13) / 20 : H;  /* ~26 for H=40 */
    const double term_mid = (term_eff > 12.0) ? term_eff : 12.0;

    double best_score = -1e18;
    int found_any = 0;
    memcpy(out_best_U, pbest_io, (size_t)H * NU * sizeof(double));

    for (int it = 0; it < iters; ++it) {
        /* 0. Populate fixed slots: 0=mean, 1=prev_best, 2..4=periodic tail tiles */
        int n_fixed = 2;
        memcpy(e->U + 0 * (size_t)H * NU, mean_io, (size_t)H * NU * sizeof(double));
        memcpy(e->U + 1 * (size_t)H * NU, pbest_io, (size_t)H * NU * sizeof(double));
        if (it == 0 && H > 18) {
            const int periods[3] = {10, 12, 14};
            for (int p = 0; p < 3; ++p) {
                int P = periods[p];
                if (H > P + exec_steps) {
                    double *dst = e->U + (size_t)n_fixed * (size_t)H * NU;
                    memcpy(dst, pbest_io, (size_t)H * NU * sizeof(double));
                    memcpy(dst + (size_t)(H - exec_steps) * NU,
                           pbest_io + (size_t)(H - P - exec_steps) * NU,
                           (size_t)exec_steps * NU * sizeof(double));
                    n_fixed++;
                }
            }
        }

        /* 1. Parallel noise generation + Stage 1 rollout (0 -> H1) */
        const int n_samp = N1 - n_fixed;
        const int half_samp = n_fixed + n_samp / 2;
        const int corr_cut = n_fixed + (int)(0.30 * n_samp);
        const double ar_rho = 0.55;
        const double ar_sc = sqrt(1.0 - ar_rho * ar_rho);

        #pragma omp parallel for num_threads(e->nthreads) schedule(dynamic, 16)
        for (int i = 0; i < N1; ++i) {
            const int tid = omp_get_thread_num();
            double *u_i = e->U + (size_t)i * (size_t)H * NU;

            if (i >= n_fixed) {
                RngState *rng = &e->rngs[tid];
                const double *ctr = (i < half_samp) ? mean_io : pbest_io;
                const int is_corr = (i < corr_cut);
                double prev_n[NU] = {0, 0, 0, 0, 0, 0};
                for (int step = 0; step < H; ++step) {
                    double z[NU];
                    rng_gauss2(rng, &z[0], &z[1]);
                    rng_gauss2(rng, &z[2], &z[3]);
                    rng_gauss2(rng, &z[4], &z[5]);
                    const double *c_s = ctr + (size_t)step * NU;
                    double *u_s = u_i + (size_t)step * NU;
                    if (is_corr) {
                        for (int j = 0; j < NU; ++j) {
                            double nj = ar_rho * prev_n[j] + ar_sc * z[j];
                            prev_n[j] = nj;
                            u_s[j] = clamp1(c_s[j] + sigma * nj);
                        }
                    } else {
                        for (int j = 0; j < NU; ++j) {
                            u_s[j] = clamp1(c_s[j] + sigma * z[j]);
                        }
                    }
                }
            }

            mjData *d = e->dc[tid];
            memcpy(d->qpos, s0, NQ * sizeof(double));
            memcpy(d->qvel, s0 + NQ, NV * sizeof(double));
            memcpy(d->qacc_warmstart, w0, NV * sizeof(double));
            d->time = 0.0;
            memset(d->warning, 0, sizeof(d->warning));

            double acc[ACC_DIM] = {0.0, 0.0, 1e9, 0.0, 0.0};
            double sc, wy;
            int ok = rollout_segment_coarse(
                e->mc, d, u_i, 0, H1, x0, acc,
                use_3stage ? 5 : k_vx, use_3stage ? term_mid : term_eff,
                max_jv, jv_soft, jv_weight, pen_thresh, pen_weight, &sc, &wy
            );
            double *ms = e->st1 + (size_t)i * STATE_DIM;
            memcpy(ms, d->qpos, NQ * sizeof(double));
            memcpy(ms + NQ, d->qvel, NV * sizeof(double));
            memcpy(ms + NQ + NV, d->qacc_warmstart, NV * sizeof(double));
            memcpy(e->acc1 + (size_t)i * ACC_DIM, acc, ACC_DIM * sizeof(double));
            e->sc1[i] = sc;
            e->wy1[i] = wy;
            e->ok1[i] = ok;
        }

        int n_final = 0;
        const int *final_orig_idx = NULL;
        const double *final_coarse_sc = NULL;
        const int *final_coarse_ok = NULL;

        if (use_3stage) {
            /* Select N2 survivors: 85% top sc1 + 15% spin-diverse + fixed slots */
            int nf1 = 0;
            for (int i = 0; i < N1; ++i) {
                if (e->ok1[i]) {
                    e->sort_buf[nf1].idx = i;
                    e->sort_buf[nf1].val = e->sc1[i];
                    e->sort_buf2[nf1].idx = i;
                    e->sort_buf2[nf1].val = e->sc1[i] + 8.0 * (e->wy1[i] > 0.0 ? e->wy1[i] : 0.0);
                    nf1++;
                }
            }
            if (nf1 == 0) continue;
            qsort(e->sort_buf, (size_t)nf1, sizeof(IdxVal), cmp_desc);
            qsort(e->sort_buf2, (size_t)nf1, sizeof(IdxVal), cmp_desc);

            memset(e->seen, 0, (size_t)N1);
            int n_s2 = 0;
            int target_s2 = (nf1 < N2) ? nf1 : N2;
            int n_main2 = (int)(target_s2 * 0.85);
            for (int f = 0; f < 2 && n_s2 < target_s2; ++f) {
                if (e->ok1[f] && !e->seen[f]) { e->surv2[n_s2++] = f; e->seen[f] = 1; }
            }
            for (int i = 0; i < nf1 && n_s2 < n_main2; ++i) {
                int id = e->sort_buf[i].idx;
                if (!e->seen[id]) { e->surv2[n_s2++] = id; e->seen[id] = 1; }
            }
            for (int i = 0; i < nf1 && n_s2 < target_s2; ++i) {
                int id = e->sort_buf2[i].idx;
                if (!e->seen[id]) { e->surv2[n_s2++] = id; e->seen[id] = 1; }
            }

            /* 2. Stage 2 rollout (H1 -> H2) */
            #pragma omp parallel for num_threads(e->nthreads) schedule(dynamic, 16)
            for (int idx = 0; idx < n_s2; ++idx) {
                int orig = e->surv2[idx];
                const int tid = omp_get_thread_num();
                mjData *d = e->dc[tid];
                const double *ms = e->st1 + (size_t)orig * STATE_DIM;
                memcpy(d->qpos, ms, NQ * sizeof(double));
                memcpy(d->qvel, ms + NQ, NV * sizeof(double));
                memcpy(d->qacc_warmstart, ms + NQ + NV, NV * sizeof(double));
                d->time = (double)H1 * DT_STEP;
                memset(d->warning, 0, sizeof(d->warning));

                double acc[ACC_DIM];
                memcpy(acc, e->acc1 + (size_t)orig * ACC_DIM, ACC_DIM * sizeof(double));
                double sc;
                int ok = rollout_segment_coarse(
                    e->mc, d, e->U + (size_t)orig * (size_t)H * NU, H1, H2, x0, acc,
                    5, term_mid, max_jv, jv_soft, jv_weight, pen_thresh, pen_weight, &sc, NULL
                );
                double *ms2 = e->st2 + (size_t)idx * STATE_DIM;
                memcpy(ms2, d->qpos, NQ * sizeof(double));
                memcpy(ms2 + NQ, d->qvel, NV * sizeof(double));
                memcpy(ms2 + NQ + NV, d->qacc_warmstart, NV * sizeof(double));
                memcpy(e->acc2 + (size_t)idx * ACC_DIM, acc, ACC_DIM * sizeof(double));
                e->sc2[idx] = sc;
                e->ok2[idx] = ok;
            }

            /* Select N3 survivors from Stage 2 */
            int nf2 = 0;
            for (int idx = 0; idx < n_s2; ++idx) {
                if (e->ok2[idx]) {
                    e->sort_buf[nf2].idx = idx; /* local idx into st2/surv2 */
                    e->sort_buf[nf2].val = e->sc2[idx];
                    nf2++;
                }
            }
            if (nf2 == 0) continue;
            qsort(e->sort_buf, (size_t)nf2, sizeof(IdxVal), cmp_desc);
            int n_s3 = (nf2 < N3) ? nf2 : N3;

            /* 3. Stage 3 rollout (H2 -> H) */
            #pragma omp parallel for num_threads(e->nthreads) schedule(dynamic, 8)
            for (int j = 0; j < n_s3; ++j) {
                int s2_idx = e->sort_buf[j].idx;
                int orig = e->surv2[s2_idx];
                e->surv3[j] = orig;
                const int tid = omp_get_thread_num();
                mjData *d = e->dc[tid];
                const double *ms = e->st2 + (size_t)s2_idx * STATE_DIM;
                memcpy(d->qpos, ms, NQ * sizeof(double));
                memcpy(d->qvel, ms + NQ, NV * sizeof(double));
                memcpy(d->qacc_warmstart, ms + NQ + NV, NV * sizeof(double));
                d->time = (double)H2 * DT_STEP;
                memset(d->warning, 0, sizeof(d->warning));

                double acc[ACC_DIM];
                memcpy(acc, e->acc2 + (size_t)s2_idx * ACC_DIM, ACC_DIM * sizeof(double));
                double sc;
                int ok = rollout_segment_coarse(
                    e->mc, d, e->U + (size_t)orig * (size_t)H * NU, H2, H, x0, acc,
                    k_vx, term_eff, max_jv, jv_soft, jv_weight, pen_thresh, pen_weight, &sc, NULL
                );
                e->sc3[j] = sc;
                e->ok3[j] = ok;
            }
            n_final = n_s3;
            final_orig_idx = e->surv3;
            final_coarse_sc = e->sc3;
            final_coarse_ok = e->ok3;
        } else {
            for (int i = 0; i < N1; ++i) e->surv3[i] = i;
            n_final = N1;
            final_orig_idx = e->surv3;
            final_coarse_sc = e->sc1;
            final_coarse_ok = e->ok1;
        }

        /* Select top K_fine feasible from Stage 3 for h=0.005 verification */
        int nf3 = 0;
        for (int j = 0; j < n_final; ++j) {
            if (final_coarse_ok[j]) {
                e->sort_buf[nf3].idx = j;
                e->sort_buf[nf3].val = final_coarse_sc[j];
                nf3++;
            }
        }
        if (nf3 == 0) continue;
        qsort(e->sort_buf, (size_t)nf3, sizeof(IdxVal), cmp_desc);
        int K = (nf3 < K_fine) ? nf3 : K_fine;
        for (int k = 0; k < K; ++k) e->surv_f[k] = e->sort_buf[k].idx;

        /* 4. Stage 4 fine verification (h=0.005, 0 -> H) */
        const int sub_f = FRAME_SKIP * 2;
        const double inv_sub_f = 1.0 / (double)sub_f;
        const int k_tail = (k_vx < H) ? k_vx : H;

        #pragma omp parallel for num_threads(e->nthreads) schedule(dynamic, 4)
        for (int k = 0; k < K; ++k) {
            int j3 = e->surv_f[k];
            int orig = final_orig_idx[j3];
            const int tid = omp_get_thread_num();
            mjData *d = e->df[tid];
            double x_hist[MAX_H + 1];

            memcpy(d->qpos, s0, NQ * sizeof(double));
            memcpy(d->qvel, s0 + NQ, NV * sizeof(double));
            memcpy(d->qacc_warmstart, w0, NV * sizeof(double));
            d->time = 0.0;
            memset(d->warning, 0, sizeof(d->warning));

            x_hist[0] = d->qpos[0];
            double ctrl_sq = 0.0, max_jv_seen = 0.0, min_dist_seen = 1e9;
            double pen_excess = 0.0, jv_excess = 0.0;
            int ok = 1;
            const double *u_base = e->U + (size_t)orig * (size_t)H * NU;

            for (int step = 0; step < H; ++step) {
                const double *u = u_base + (size_t)step * NU;
                for (int j = 0; j < NU; ++j) { d->ctrl[j] = u[j]; ctrl_sq += u[j] * u[j]; }
                for (int s = 0; s < sub_f; ++s) {
                    mj_step(e->mf, d);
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
                        if (av > jv_soft) { double ex = av - jv_soft; jv_excess += ex * ex; }
                    }
                    if (max_jv_seen > 80.0 || min_dist_seen < -0.10) { ok = 0; break; }
                }
                if (!ok) break;
                x_hist[step + 1] = d->qpos[0];
            }
            if (ok && max_jv_seen > max_jv) ok = 0;
            if (ok) {
                double R_raw = (x_hist[H] - x_hist[0]) / DT_STEP - CTRL_W * ctrl_sq;
                double vx_end = (k_tail > 0) ? (x_hist[H] - x_hist[H - k_tail]) / ((double)k_tail * DT_STEP) : 0.0;
                double Rf = R_raw + term_eff * vx_end
                          - pen_weight * (pen_excess * inv_sub_f)
                          - jv_weight * (jv_excess * inv_sub_f);
                double Rc = final_coarse_sc[j3];
                e->sc_f[k] = (Rc < Rf) ? Rc : Rf;
            } else {
                e->sc_f[k] = -1e18;
            }
            e->ok_f[k] = ok;
        }

        /* 5. In-C MPPI softmax update over verified fine survivors */
        int n_good = 0;
        double r_max = -1e18, r_sum = 0.0;
        int best_k = -1;
        for (int k = 0; k < K; ++k) {
            if (e->ok_f[k]) {
                double r = e->sc_f[k];
                if (r > r_max) { r_max = r; best_k = k; }
                r_sum += r;
                n_good++;
            }
        }
        if (n_good == 0) continue;

        if (r_max > best_score) {
            best_score = r_max;
            found_any = 1;
            int orig = final_orig_idx[e->surv_f[best_k]];
            memcpy(out_best_U, e->U + (size_t)orig * (size_t)H * NU, (size_t)H * NU * sizeof(double));
            memcpy(pbest_io, out_best_U, (size_t)H * NU * sizeof(double));
        }

        double r_mean = r_sum / (double)n_good;
        double r_var = 0.0;
        for (int k = 0; k < K; ++k) {
            if (e->ok_f[k]) {
                double diff = e->sc_f[k] - r_mean;
                r_var += diff * diff;
            }
        }
        double denom = temp * sqrt(r_var / (double)n_good) + 1e-8;
        double w_sum = 0.0;
        double weights[512];
        for (int k = 0; k < K; ++k) {
            if (e->ok_f[k]) {
                weights[k] = exp((e->sc_f[k] - r_max) / denom);
                w_sum += weights[k];
            } else {
                weights[k] = 0.0;
            }
        }
        memset(mean_io, 0, (size_t)H * NU * sizeof(double));
        double inv_w = 1.0 / w_sum;
        for (int k = 0; k < K; ++k) {
            if (weights[k] > 0.0) {
                double wk = weights[k] * inv_w;
                int orig = final_orig_idx[e->surv_f[k]];
                const double *uk = e->U + (size_t)orig * (size_t)H * NU;
                for (int idx = 0; idx < H * NU; ++idx) mean_io[idx] += wk * uk[idx];
            }
        }
    }

    *out_best_score = best_score;
    return found_any;
}

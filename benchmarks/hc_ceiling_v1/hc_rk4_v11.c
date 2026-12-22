/* 100% Fused C+OpenMP Truly-Physical (RK4-Verified) 3-Stage Halving MPPI (v10).
 *
 * Eliminates the O(dt) mid-air semi-implicit Euler space-swimming exploit discovered
 * in v3A/v6A/v9A (where 63-84% of dvx came from phantom mid-air Coriolis thrust):
 *  1. Stage-4 physics verification uses RK4 dt=0.01 (mjINT_RK4), reducing mid-air
 *     phantom dvx by ~1400x (+1.26 m/s -> +0.0009 m/s) to exact Newton's 1st law.
 *  2. Stages 1-3 (Euler dt=0.01 for speed) track exact CoM x (d->subtree_com[3])
 *     and subtract phantom positive airborne dvx during ncon==0 steps, ensuring
 *     coarse halving promotes genuine ground-propulsion gaits instead of space-swimming.
 *  3. Landing-anchored 3-stage halving via a 5-us pbest probe rollout so H1/H2
 *     never prune purely in mid-air before touchdown.
 *  4. Bang-bang block proposals (25% of batch flip random 2..5-step blocks to +-1)
 *     alongside Gaussian white (50%) and AR(1) colored (25%), dual-centered on
 *     mean + prev_best + periodic tail tiling.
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
#define ACC_DIM 9    /* ctrl_sq, max_jv, min_dist, pen_ex, jv_ex, prev_xcom, prev_vxcom, air_drift_dvx, prev_had_contact */
#define FRAME_SKIP 5
#define DT_STEP 0.05
#define CTRL_W 0.1
#define MAX_H 128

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

static inline double clamp1(double v) { return v > 1.0 ? 1.0 : (v < -1.0 ? -1.0 : v); }

typedef struct { int idx; double val; } IdxVal;

static int cmp_desc(const void *a, const void *b) {
    double va = ((const IdxVal *)a)->val;
    double vb = ((const IdxVal *)b)->val;
    return (va < vb) ? 1 : ((va > vb) ? -1 : 0);
}

typedef struct {
    mjModel *mc;   /* Euler dt=0.01 (coarse stages 1-3) */
    mjModel *mrk4; /* RK4   dt=0.01 (exact physical verifier stage 4) */
    int nthreads;
    int max_N1;
    int max_H;
    mjData **dc;
    mjData **dr;
    RngState *rngs;
    double *U;
    double *st1, *acc1, *sc1; int *ok1;
    double *st2, *acc2, *sc2; int *ok2;
    double *sc3; int *ok3;
    double *sc_f; int *ok_f;
    int *surv2, *surv3, *surv_f;
    uint8_t *seen;
    IdxVal *sort_buf;
} RK4Engine;

RK4Engine *engine_create(const char *xml_path, int nthreads, int max_N1, int max_H, uint64_t seed) {
    char err[1024] = "";
    mjModel *mc = mj_loadXML(xml_path, NULL, err, sizeof(err));
    if (!mc) return NULL;
    mjModel *mrk4 = mj_loadXML(xml_path, NULL, err, sizeof(err));
    if (!mrk4) { mj_deleteModel(mc); return NULL; }
    mrk4->opt.integrator = mjINT_RK4;

    RK4Engine *e = (RK4Engine *)calloc(1, sizeof(RK4Engine));
    e->mc = mc;
    e->mrk4 = mrk4;
    e->nthreads = nthreads > 0 ? nthreads : 1;
    e->max_N1 = max_N1;
    e->max_H = max_H;
    e->dc = (mjData **)calloc(e->nthreads, sizeof(mjData *));
    e->dr = (mjData **)calloc(e->nthreads, sizeof(mjData *));
    e->rngs = (RngState *)calloc(e->nthreads, sizeof(RngState));
    uint64_t sm = seed + 0x9876543210fedcbaULL;
    for (int t = 0; t < e->nthreads; ++t) {
        e->dc[t] = mj_makeData(mc);
        e->dr[t] = mj_makeData(mrk4);
        for (int k = 0; k < 4; ++k) e->rngs[t].s[k] = splitmix64(&sm);
    }
    size_t n = (size_t)max_N1;
    e->U = (double *)malloc(n * (size_t)max_H * NU * sizeof(double));
    e->st1 = (double *)malloc(n * STATE_DIM * sizeof(double));
    e->acc1 = (double *)malloc(n * ACC_DIM * sizeof(double));
    e->sc1 = (double *)malloc(n * sizeof(double));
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
    return e;
}

void engine_destroy(RK4Engine *e) {
    if (!e) return;
    for (int t = 0; t < e->nthreads; ++t) {
        if (e->dc[t]) mj_deleteData(e->dc[t]);
        if (e->dr[t]) mj_deleteData(e->dr[t]);
    }
    free(e->dc); free(e->dr); free(e->rngs);
    free(e->U); free(e->st1); free(e->acc1); free(e->sc1); free(e->ok1);
    free(e->st2); free(e->acc2); free(e->sc2); free(e->ok2);
    free(e->sc3); free(e->ok3); free(e->sc_f); free(e->ok_f);
    free(e->surv2); free(e->surv3); free(e->surv_f);
    free(e->seen); free(e->sort_buf);
    mj_deleteModel(e->mc);
    mj_deleteModel(e->mrk4);
    free(e);
}

/* Fast 5-us probe of pbest to find first contact step t_con (for landing-anchored halving). */
static int probe_first_contact(const mjModel *m, mjData *d, const double *s0, const double *w0, const double *u_base, int H) {
    memcpy(d->qpos, s0, NQ * sizeof(double));
    memcpy(d->qvel, s0 + NQ, NV * sizeof(double));
    memcpy(d->qacc_warmstart, w0, NV * sizeof(double));
    d->time = 0.0;
    memset(d->warning, 0, sizeof(d->warning));
    for (int step = 0; step < H; ++step) {
        memcpy(d->ctrl, u_base + (size_t)step * NU, NU * sizeof(double));
        for (int s = 0; s < FRAME_SKIP; ++s) {
            mj_step(m, d);
            if (d->ncon > 0) return step;
        }
    }
    return H;
}

/* Coarse Euler segment rollout tracking CoM x and penalizing phantom airborne dvx. */
static int rollout_segment_coarse(
    const mjModel *m, mjData *d,
    const double *u_base, int t_start, int t_end,
    double x0_com, double *acc,
    int k_vx, double term_w, double max_jv, double jv_soft, double jv_weight,
    double pen_thresh, double pen_weight,
    double *out_score
) {
    const double inv_sub = 1.0 / (double)FRAME_SKIP;
    const int len = t_end - t_start;
    const int k = (k_vx < len) ? k_vx : len;
    double xcom_hist[MAX_H + 1];

    double ctrl_sq = acc[0], max_jv_seen = acc[1], min_dist_seen = acc[2];
    double pen_excess = acc[3], jv_excess = acc[4];
    double prev_xcom = acc[5], prev_vxcom = acc[6], air_drift_dvx = acc[7];
    int prev_had_contact = (int)acc[8];
    xcom_hist[0] = prev_xcom;
    int ok = 1;

    for (int step = 0; step < len; ++step) {
        const int gstep = t_start + step;
        const double *u = u_base + (size_t)gstep * NU;
        for (int j = 0; j < NU; ++j) {
            d->ctrl[j] = u[j];
            ctrl_sq += u[j] * u[j];
        }
        int had_contact = 0;
        for (int s = 0; s < FRAME_SKIP; ++s) {
            mj_step(m, d);
            if (!isfinite(d->qpos[0]) || d->warning[mjWARN_BADQPOS].number ||
                d->warning[mjWARN_BADQVEL].number || d->warning[mjWARN_BADQACC].number) {
                ok = 0; break;
            }
            if (d->ncon > 0) had_contact = 1;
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
        double xcom = d->subtree_com[3]; /* body 1 (torso) subtree CoM x */
        double vxcom = (xcom - prev_xcom) / DT_STEP;
        /* Only penalize phantom airborne dvx when BOTH this step and previous step had no contact
         * (prevents falsely penalizing genuine ground-kick velocity gain on takeoff!) */
        if (!had_contact && !prev_had_contact && gstep > 1 && vxcom > prev_vxcom) {
            air_drift_dvx += (vxcom - prev_vxcom);
        }
        prev_xcom = xcom;
        prev_vxcom = vxcom;
        prev_had_contact = had_contact;
        xcom_hist[step + 1] = xcom;
    }

    if (ok && max_jv_seen > max_jv) ok = 0;
    acc[0] = ctrl_sq; acc[1] = max_jv_seen; acc[2] = min_dist_seen;
    acc[3] = pen_excess; acc[4] = jv_excess;
    acc[5] = prev_xcom; acc[6] = prev_vxcom; acc[7] = air_drift_dvx;
    acc[8] = (double)prev_had_contact;

    if (ok) {
        double R_raw = (xcom_hist[len] - x0_com) / DT_STEP - CTRL_W * ctrl_sq;
        double vx_end = (k > 0) ? (xcom_hist[len] - xcom_hist[len - k]) / ((double)k * DT_STEP) : 0.0;
        /* Subtract phantom airborne dvx * horizon weight so coarse never ranks space-swimmers first */
        double drift_pen = (double)(t_end + term_w) * air_drift_dvx;
        *out_score = R_raw + term_w * vx_end - drift_pen
                   - pen_weight * (pen_excess * inv_sub)
                   - jv_weight * (jv_excess * inv_sub);
    } else {
        *out_score = -1e18;
    }
    return ok;
}

int engine_mppi_plan(
    RK4Engine *e,
    const double *s0,
    const double *w0,
    double *mean_io,
    double *pbest_io,
    int H,
    int N1,
    int N2,
    int N3,
    int K_rk4,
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
    double *out_best_U,
    double *out_best_score
) {
    /* Compute exact initial CoM x and vx via mj_kinematics + mj_comPos on dc[0] */
    mjData *d0 = e->dc[0];
    memcpy(d0->qpos, s0, NQ * sizeof(double));
    memcpy(d0->qvel, s0 + NQ, NV * sizeof(double));
    memcpy(d0->qacc_warmstart, w0, NV * sizeof(double));
    d0->time = 0.0;
    mj_kinematics(e->mc, d0);
    mj_comPos(e->mc, d0);
    mj_subtreeVel(e->mc, d0);
    const double x0_com = d0->subtree_com[3];
    const double vx0_com = d0->subtree_linvel[3];

    /* Probe pbest for first contact to anchor halving stages past landing */
    int t_con = probe_first_contact(e->mc, d0, s0, w0, pbest_io, H);
    int H1 = (t_con + 6 > 12) ? (t_con + 6) : 12;
    if (H1 > H) H1 = H;
    int H2 = (t_con + 16 > H1 + 8) ? (t_con + 16) : (H1 + 8);
    if (H2 > H) H2 = H;
    const int use_3stage = (H1 < H2 && H2 < H && N2 < N1 && N3 < N2);
    const int use_2stage = (!use_3stage && H1 < H && N2 < N1);
    const double term_mid = (term_eff > 12.0) ? term_eff : 12.0;

    double best_score = -1e18;
    int found_any = 0;
    memcpy(out_best_U, pbest_io, (size_t)H * NU * sizeof(double));

    for (int it = 0; it < iters; ++it) {
        int n_fixed = 2;
        memcpy(e->U + 0 * (size_t)H * NU, mean_io, (size_t)H * NU * sizeof(double));
        memcpy(e->U + 1 * (size_t)H * NU, pbest_io, (size_t)H * NU * sizeof(double));
        if (it == 0 && H > 18) {
            const int periods[3] = {8, 10, 12};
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

        const int n_samp = N1 - n_fixed;
        const int half_samp = n_fixed + n_samp / 2;
        const int bb_cut = n_fixed + (int)(0.25 * n_samp);    /* 25% bang-bang block proposals */
        const int corr_cut = n_fixed + (int)(0.50 * n_samp);  /* 25% AR(1) colored */
        const double ar_rho = 0.55;
        const double ar_sc = sqrt(1.0 - ar_rho * ar_rho);

        #pragma omp parallel for num_threads(e->nthreads) schedule(dynamic, 16)
        for (int i = 0; i < N1; ++i) {
            const int tid = omp_get_thread_num();
            double *u_i = e->U + (size_t)i * (size_t)H * NU;

            if (i >= n_fixed) {
                RngState *rng = &e->rngs[tid];
                const double *ctr = (i < half_samp) ? mean_io : pbest_io;
                if (i < bb_cut) {
                    /* Bang-bang block proposals: start from center + mild noise, flip 3..6 blocks to +-1 */
                    for (int step = 0; step < H; ++step) {
                        double z[NU];
                        rng_gauss2(rng, &z[0], &z[1]);
                        rng_gauss2(rng, &z[2], &z[3]);
                        rng_gauss2(rng, &z[4], &z[5]);
                        const double *c_s = ctr + (size_t)step * NU;
                        double *u_s = u_i + (size_t)step * NU;
                        for (int j = 0; j < NU; ++j) u_s[j] = clamp1(c_s[j] + 0.35 * sigma * z[j]);
                    }
                    int n_blk = 3 + (int)(xoshiro_next(rng) % 5);
                    for (int b = 0; b < n_blk; ++b) {
                        int j = (int)(xoshiro_next(rng) % NU);
                        int blen = 2 + (int)(xoshiro_next(rng) % 4);
                        int st = (int)(xoshiro_next(rng) % (uint64_t)H);
                        double val = (xoshiro_next(rng) & 1ULL) ? 1.0 : -1.0;
                        int en = (st + blen < H) ? (st + blen) : H;
                        for (int s = st; s < en; ++s) u_i[s * NU + j] = val;
                    }
                } else if (i < corr_cut) {
                    double prev_n[NU] = {0, 0, 0, 0, 0, 0};
                    for (int step = 0; step < H; ++step) {
                        double z[NU];
                        rng_gauss2(rng, &z[0], &z[1]);
                        rng_gauss2(rng, &z[2], &z[3]);
                        rng_gauss2(rng, &z[4], &z[5]);
                        const double *c_s = ctr + (size_t)step * NU;
                        double *u_s = u_i + (size_t)step * NU;
                        for (int j = 0; j < NU; ++j) {
                            double nj = ar_rho * prev_n[j] + ar_sc * z[j];
                            prev_n[j] = nj;
                            u_s[j] = clamp1(c_s[j] + sigma * nj);
                        }
                    }
                } else {
                    for (int step = 0; step < H; ++step) {
                        double z[NU];
                        rng_gauss2(rng, &z[0], &z[1]);
                        rng_gauss2(rng, &z[2], &z[3]);
                        rng_gauss2(rng, &z[4], &z[5]);
                        const double *c_s = ctr + (size_t)step * NU;
                        double *u_s = u_i + (size_t)step * NU;
                        for (int j = 0; j < NU; ++j) u_s[j] = clamp1(c_s[j] + sigma * z[j]);
                    }
                }
            }

            mjData *d = e->dc[tid];
            memcpy(d->qpos, s0, NQ * sizeof(double));
            memcpy(d->qvel, s0 + NQ, NV * sizeof(double));
            memcpy(d->qacc_warmstart, w0, NV * sizeof(double));
            d->time = 0.0;
            memset(d->warning, 0, sizeof(d->warning));

            double acc[ACC_DIM] = {0.0, 0.0, 1e9, 0.0, 0.0, x0_com, vx0_com, 0.0, 1.0};
            double sc;
            int h_end = (use_3stage || use_2stage) ? H1 : H;
            int ok = rollout_segment_coarse(
                e->mc, d, u_i, 0, h_end, x0_com, acc,
                (use_3stage || use_2stage) ? 5 : k_vx,
                (use_3stage || use_2stage) ? term_mid : term_eff,
                max_jv, jv_soft, jv_weight, pen_thresh, pen_weight, &sc
            );
            double *ms = e->st1 + (size_t)i * STATE_DIM;
            memcpy(ms, d->qpos, NQ * sizeof(double));
            memcpy(ms + NQ, d->qvel, NV * sizeof(double));
            memcpy(ms + NQ + NV, d->qacc_warmstart, NV * sizeof(double));
            memcpy(e->acc1 + (size_t)i * ACC_DIM, acc, ACC_DIM * sizeof(double));
            e->sc1[i] = sc;
            e->ok1[i] = ok;
        }

        int n_final = 0;
        const int *final_orig_idx = NULL;
        const double *final_coarse_sc = NULL;
        const int *final_coarse_ok = NULL;

        if (use_3stage || use_2stage) {
            int nf1 = 0;
            for (int i = 0; i < N1; ++i) {
                if (e->ok1[i]) { e->sort_buf[nf1].idx = i; e->sort_buf[nf1].val = e->sc1[i]; nf1++; }
            }
            if (nf1 == 0) continue;
            qsort(e->sort_buf, (size_t)nf1, sizeof(IdxVal), cmp_desc);
            memset(e->seen, 0, (size_t)N1);
            int n_s2 = 0, target_s2 = (nf1 < N2) ? nf1 : N2;
            for (int f = 0; f < 2 && n_s2 < target_s2; ++f) {
                if (e->ok1[f] && !e->seen[f]) { e->surv2[n_s2++] = f; e->seen[f] = 1; }
            }
            for (int i = 0; i < nf1 && n_s2 < target_s2; ++i) {
                int id = e->sort_buf[i].idx;
                if (!e->seen[id]) { e->surv2[n_s2++] = id; e->seen[id] = 1; }
            }

            int h2_end = use_3stage ? H2 : H;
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
                    e->mc, d, e->U + (size_t)orig * (size_t)H * NU, H1, h2_end, x0_com, acc,
                    use_3stage ? 5 : k_vx, use_3stage ? term_mid : term_eff,
                    max_jv, jv_soft, jv_weight, pen_thresh, pen_weight, &sc
                );
                double *ms2 = e->st2 + (size_t)idx * STATE_DIM;
                memcpy(ms2, d->qpos, NQ * sizeof(double));
                memcpy(ms2 + NQ, d->qvel, NV * sizeof(double));
                memcpy(ms2 + NQ + NV, d->qacc_warmstart, NV * sizeof(double));
                memcpy(e->acc2 + (size_t)idx * ACC_DIM, acc, ACC_DIM * sizeof(double));
                e->sc2[idx] = sc;
                e->ok2[idx] = ok;
            }

            if (use_3stage) {
                int nf2 = 0;
                for (int idx = 0; idx < n_s2; ++idx) {
                    if (e->ok2[idx]) { e->sort_buf[nf2].idx = idx; e->sort_buf[nf2].val = e->sc2[idx]; nf2++; }
                }
                if (nf2 == 0) continue;
                qsort(e->sort_buf, (size_t)nf2, sizeof(IdxVal), cmp_desc);
                int n_s3 = (nf2 < N3) ? nf2 : N3;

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
                        e->mc, d, e->U + (size_t)orig * (size_t)H * NU, H2, H, x0_com, acc,
                        k_vx, term_eff, max_jv, jv_soft, jv_weight, pen_thresh, pen_weight, &sc
                    );
                    e->sc3[j] = sc;
                    e->ok3[j] = ok;
                }
                n_final = n_s3;
                final_orig_idx = e->surv3;
                final_coarse_sc = e->sc3;
                final_coarse_ok = e->ok3;
            } else {
                n_final = n_s2;
                final_orig_idx = e->surv2;
                final_coarse_sc = e->sc2;
                final_coarse_ok = e->ok2;
            }
        } else {
            for (int i = 0; i < N1; ++i) e->surv3[i] = i;
            n_final = N1;
            final_orig_idx = e->surv3;
            final_coarse_sc = e->sc1;
            final_coarse_ok = e->ok1;
        }

        /* Select top K_rk4 feasible for RK4 dt=0.01 verification */
        int nf3 = 0;
        for (int j = 0; j < n_final; ++j) {
            if (final_coarse_ok[j]) { e->sort_buf[nf3].idx = j; e->sort_buf[nf3].val = final_coarse_sc[j]; nf3++; }
        }
        if (nf3 == 0) continue;
        qsort(e->sort_buf, (size_t)nf3, sizeof(IdxVal), cmp_desc);
        int K = (nf3 < K_rk4) ? nf3 : K_rk4;
        for (int k = 0; k < K; ++k) e->surv_f[k] = e->sort_buf[k].idx;

        /* Stage 4: Exact RK4 dt=0.01 verification (kills mid-air Euler space-swimming!) */
        const double inv_sub = 1.0 / (double)FRAME_SKIP;
        const int k_tail = (k_vx < H) ? k_vx : H;

        #pragma omp parallel for num_threads(e->nthreads) schedule(dynamic, 4)
        for (int k = 0; k < K; ++k) {
            int j3 = e->surv_f[k];
            int orig = final_orig_idx[j3];
            const int tid = omp_get_thread_num();
            mjData *d = e->dr[tid];
            double xcom_hist[MAX_H + 1];

            memcpy(d->qpos, s0, NQ * sizeof(double));
            memcpy(d->qvel, s0 + NQ, NV * sizeof(double));
            memcpy(d->qacc_warmstart, w0, NV * sizeof(double));
            d->time = 0.0;
            memset(d->warning, 0, sizeof(d->warning));

            xcom_hist[0] = x0_com;
            double ctrl_sq = 0.0, max_jv_seen = 0.0, min_dist_seen = 1e9;
            double pen_excess = 0.0, jv_excess = 0.0;
            int ok = 1;
            const double *u_base = e->U + (size_t)orig * (size_t)H * NU;

            for (int step = 0; step < H; ++step) {
                const double *u = u_base + (size_t)step * NU;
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
                        if (av > jv_soft) { double ex = av - jv_soft; jv_excess += ex * ex; }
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
                double R_rk4 = R_raw + term_eff * vx_end
                             - pen_weight * (pen_excess * inv_sub)
                             - jv_weight * (jv_excess * inv_sub);
                double R_c = final_coarse_sc[j3];
                e->sc_f[k] = (R_c < R_rk4) ? R_c : R_rk4;
            } else {
                e->sc_f[k] = -1e18;
            }
            e->ok_f[k] = ok;
        }

        /* In-C MPPI softmax update over RK4-verified survivors */
        int n_good = 0, best_k = -1;
        double r_max = -1e18, r_sum = 0.0;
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

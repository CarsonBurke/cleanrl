/* Fast OpenMP MuJoCo Successive-Halving rollout kernel for HalfCheetah-v4 (v6).
 *
 * Stage 1 (engine_eval_stage1): rolls out N1 action plans for H1 steps at h=0.01,
 *   saving exact mid-horizon state (qpos[9], qvel[9], qacc_warmstart[9]) and
 *   running accumulators so Stage 2 resumes with zero redundant simulation.
 * Stage 2 (engine_eval_stage2): resumes top N2 survivors from t=H1 to t=H at h=0.01.
 * Stage 3 (engine_eval_fine): evaluates top K survivors from t=0 to t=H at h=0.005.
 *
 * Links directly against libmujoco.so.2.3.3. Zero heap allocation per call.
 */
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <omp.h>
#include "mujoco/mujoco.h"

#define NQ 9
#define NV 9
#define NU 6
#define STATE_DIM 27 /* qpos[9] + qvel[9] + qacc_warmstart[9] */
#define FRAME_SKIP 5
#define DT_STEP 0.05
#define CTRL_W 0.1
#define MAX_H 256

typedef struct {
    mjModel *mc;
    mjModel *mf;
    int nthreads;
    mjData **dc;
    mjData **df;
} HalvingEngine;

HalvingEngine *engine_create(const char *xml_path, int nthreads) {
    char err[1024] = "";
    mjModel *mc = mj_loadXML(xml_path, NULL, err, sizeof(err));
    if (!mc) return NULL;
    mjModel *mf = mj_loadXML(xml_path, NULL, err, sizeof(err));
    if (!mf) {
        mj_deleteModel(mc);
        return NULL;
    }
    mf->opt.timestep = mc->opt.timestep * 0.5;

    HalvingEngine *eng = (HalvingEngine *)calloc(1, sizeof(HalvingEngine));
    eng->mc = mc;
    eng->mf = mf;
    eng->nthreads = nthreads > 0 ? nthreads : 1;
    eng->dc = (mjData **)calloc(eng->nthreads, sizeof(mjData *));
    eng->df = (mjData **)calloc(eng->nthreads, sizeof(mjData *));
    for (int t = 0; t < eng->nthreads; ++t) {
        eng->dc[t] = mj_makeData(mc);
        eng->df[t] = mj_makeData(mf);
    }
    return eng;
}

void engine_destroy(HalvingEngine *eng) {
    if (!eng) return;
    for (int t = 0; t < eng->nthreads; ++t) {
        if (eng->dc[t]) mj_deleteData(eng->dc[t]);
        if (eng->df[t]) mj_deleteData(eng->df[t]);
    }
    free(eng->dc);
    free(eng->df);
    mj_deleteModel(eng->mc);
    mj_deleteModel(eng->mf);
    free(eng);
}

void engine_eval_stage1(
    HalvingEngine *eng,
    const double *s0,          /* [18] */
    const double *w0,          /* [9] */
    const double *U,           /* [N, H_full, 6] contiguous */
    int N,
    int H_full,
    int H1,
    int k_vx,
    double term_mid,
    double max_jv,
    double pen_thresh,
    double pen_weight,
    double *out_mid_state,     /* [N, 27] saved state at t=H1 */
    double *out_mid_acc,       /* [N, 4]: ctrl_sq, max_jv, min_dist, pen_excess */
    double *out_score_mid,     /* [N] */
    int *out_ok                /* [N] */
) {
    const mjModel *m = eng->mc;
    mjData **datas = eng->dc;
    const int sub = FRAME_SKIP;
    const double inv_sub = 1.0 / (double)sub;
    const int k = (k_vx < H1) ? k_vx : H1;

    #pragma omp parallel for num_threads(eng->nthreads) schedule(dynamic, 16)
    for (int i = 0; i < N; ++i) {
        const int tid = omp_get_thread_num();
        mjData *d = datas[tid];
        double x_hist[MAX_H + 1];

        memcpy(d->qpos, s0, NQ * sizeof(double));
        memcpy(d->qvel, s0 + NQ, NV * sizeof(double));
        memcpy(d->qacc_warmstart, w0, NV * sizeof(double));
        d->time = 0.0;
        memset(d->warning, 0, sizeof(d->warning));

        x_hist[0] = d->qpos[0];
        double ctrl_sq = 0.0;
        double max_jv_seen = 0.0;
        double min_dist_seen = 1e9;
        double pen_excess = 0.0;
        int ok = 1;

        const double *u_base = U + (size_t)i * (size_t)H_full * NU;
        for (int step = 0; step < H1; ++step) {
            const double *u = u_base + (size_t)step * NU;
            for (int j = 0; j < NU; ++j) {
                double uj = u[j];
                d->ctrl[j] = uj;
                ctrl_sq += uj * uj;
            }
            for (int s = 0; s < sub; ++s) {
                mj_step(m, d);
                if (!isfinite(d->qpos[0]) ||
                    d->warning[mjWARN_BADQPOS].number ||
                    d->warning[mjWARN_BADQVEL].number ||
                    d->warning[mjWARN_BADQACC].number) {
                    ok = 0;
                    break;
                }
                if (step > 0 || s > 0) {
                    const int ncon = d->ncon;
                    for (int c = 0; c < ncon; ++c) {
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
                }
                if (max_jv_seen > 80.0 || min_dist_seen < -0.10) {
                    ok = 0;
                    break;
                }
            }
            if (!ok) break;
            x_hist[step + 1] = d->qpos[0];
        }

        if (ok && max_jv_seen > max_jv) ok = 0;

        double *ms = out_mid_state + (size_t)i * STATE_DIM;
        memcpy(ms, d->qpos, NQ * sizeof(double));
        memcpy(ms + NQ, d->qvel, NV * sizeof(double));
        memcpy(ms + NQ + NV, d->qacc_warmstart, NV * sizeof(double));

        double *ma = out_mid_acc + (size_t)i * 4;
        ma[0] = ctrl_sq;
        ma[1] = max_jv_seen;
        ma[2] = min_dist_seen;
        ma[3] = pen_excess;

        if (ok) {
            double R_raw = (x_hist[H1] - x_hist[0]) / DT_STEP - CTRL_W * ctrl_sq;
            double vx_mid = (k > 0) ? (x_hist[H1] - x_hist[H1 - k]) / ((double)k * DT_STEP) : 0.0;
            out_score_mid[i] = R_raw + term_mid * vx_mid - pen_weight * (pen_excess * inv_sub);
        } else {
            out_score_mid[i] = -1e18;
        }
        out_ok[i] = ok;
    }
}

void engine_eval_stage2(
    HalvingEngine *eng,
    double x0,
    const double *U,           /* [N_full, H_full, 6] */
    const double *mid_state,   /* [N_full, 27] */
    const double *mid_acc,     /* [N_full, 4] */
    const int *indices,        /* [N2] indices into N_full */
    int N2,
    int H_full,
    int H1,
    int k_vx,
    double term_eff,
    double max_jv,
    double pen_thresh,
    double pen_weight,
    double *out_R_val,         /* [N2] */
    double *out_R_raw,         /* [N2] */
    int *out_ok                /* [N2] */
) {
    const mjModel *m = eng->mc;
    mjData **datas = eng->dc;
    const int sub = FRAME_SKIP;
    const double inv_sub = 1.0 / (double)sub;
    const int H2 = H_full - H1;
    const int k = (k_vx < H2) ? k_vx : H2;

    #pragma omp parallel for num_threads(eng->nthreads) schedule(dynamic, 16)
    for (int idx = 0; idx < N2; ++idx) {
        const int i = indices[idx];
        const int tid = omp_get_thread_num();
        mjData *d = datas[tid];
        double x_hist[MAX_H + 1];

        const double *ms = mid_state + (size_t)i * STATE_DIM;
        memcpy(d->qpos, ms, NQ * sizeof(double));
        memcpy(d->qvel, ms + NQ, NV * sizeof(double));
        memcpy(d->qacc_warmstart, ms + NQ + NV, NV * sizeof(double));
        d->time = (double)H1 * DT_STEP;
        memset(d->warning, 0, sizeof(d->warning));

        const double *ma = mid_acc + (size_t)i * 4;
        double ctrl_sq = ma[0];
        double max_jv_seen = ma[1];
        double min_dist_seen = ma[2];
        double pen_excess = ma[3];
        int ok = 1;

        x_hist[0] = d->qpos[0];
        const double *u_base = U + (size_t)i * (size_t)H_full * NU;

        for (int step = 0; step < H2; ++step) {
            const double *u = u_base + (size_t)(H1 + step) * NU;
            for (int j = 0; j < NU; ++j) {
                double uj = u[j];
                d->ctrl[j] = uj;
                ctrl_sq += uj * uj;
            }
            for (int s = 0; s < sub; ++s) {
                mj_step(m, d);
                if (!isfinite(d->qpos[0]) ||
                    d->warning[mjWARN_BADQPOS].number ||
                    d->warning[mjWARN_BADQVEL].number ||
                    d->warning[mjWARN_BADQACC].number) {
                    ok = 0;
                    break;
                }
                const int ncon = d->ncon;
                for (int c = 0; c < ncon; ++c) {
                    double dist = d->contact[c].dist;
                    if (dist < min_dist_seen) min_dist_seen = dist;
                    if (dist < -pen_thresh) {
                        double ex = -pen_thresh - dist;
                        pen_excess += ex * ex;
                    }
                }
                for (int j = 3; j < NV; ++j) {
                    double av = fabs(d->qvel[j]);
                    if (av > max_jv_seen) max_jv_seen = av;
                }
                if (max_jv_seen > 80.0 || min_dist_seen < -0.10) {
                    ok = 0;
                    break;
                }
            }
            if (!ok) break;
            x_hist[step + 1] = d->qpos[0];
        }

        if (ok && max_jv_seen > max_jv) ok = 0;
        if (ok) {
            double R_raw = (x_hist[H2] - x0) / DT_STEP - CTRL_W * ctrl_sq;
            double vx_end = (k > 0) ? (x_hist[H2] - x_hist[H2 - k]) / ((double)k * DT_STEP) : 0.0;
            out_R_val[idx] = R_raw + term_eff * vx_end - pen_weight * (pen_excess * inv_sub);
            out_R_raw[idx] = R_raw;
        } else {
            out_R_val[idx] = -1e18;
            out_R_raw[idx] = -1e18;
        }
        out_ok[idx] = ok;
    }
}

void engine_eval_fine(
    HalvingEngine *eng,
    const double *s0,
    const double *w0,
    const double *U,           /* [K, H, 6] contiguous */
    int K,
    int H,
    int k_vx,
    double term_eff,
    double max_jv,
    double pen_thresh,
    double pen_weight,
    double *out_R_val,         /* [K] */
    double *out_R_raw,         /* [K] */
    int *out_ok                /* [K] */
) {
    const mjModel *m = eng->mf;
    mjData **datas = eng->df;
    const int sub = FRAME_SKIP * 2;
    const double inv_sub = 1.0 / (double)sub;
    const int k = (k_vx < H) ? k_vx : H;

    #pragma omp parallel for num_threads(eng->nthreads) schedule(dynamic, 4)
    for (int i = 0; i < K; ++i) {
        const int tid = omp_get_thread_num();
        mjData *d = datas[tid];
        double x_hist[MAX_H + 1];

        memcpy(d->qpos, s0, NQ * sizeof(double));
        memcpy(d->qvel, s0 + NQ, NV * sizeof(double));
        memcpy(d->qacc_warmstart, w0, NV * sizeof(double));
        d->time = 0.0;
        memset(d->warning, 0, sizeof(d->warning));

        x_hist[0] = d->qpos[0];
        double ctrl_sq = 0.0;
        double max_jv_seen = 0.0;
        double min_dist_seen = 1e9;
        double pen_excess = 0.0;
        int ok = 1;

        const double *u_base = U + (size_t)i * (size_t)H * NU;
        for (int step = 0; step < H; ++step) {
            const double *u = u_base + (size_t)step * NU;
            for (int j = 0; j < NU; ++j) {
                double uj = u[j];
                d->ctrl[j] = uj;
                ctrl_sq += uj * uj;
            }
            for (int s = 0; s < sub; ++s) {
                mj_step(m, d);
                if (!isfinite(d->qpos[0]) ||
                    d->warning[mjWARN_BADQPOS].number ||
                    d->warning[mjWARN_BADQVEL].number ||
                    d->warning[mjWARN_BADQACC].number) {
                    ok = 0;
                    break;
                }
                if (step > 0 || s > 0) {
                    const int ncon = d->ncon;
                    for (int c = 0; c < ncon; ++c) {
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
                }
                if (max_jv_seen > 80.0 || min_dist_seen < -0.10) {
                    ok = 0;
                    break;
                }
            }
            if (!ok) break;
            x_hist[step + 1] = d->qpos[0];
        }

        if (ok && max_jv_seen > max_jv) ok = 0;
        if (ok) {
            double R_raw = (x_hist[H] - x_hist[0]) / DT_STEP - CTRL_W * ctrl_sq;
            double vx_end = (k > 0) ? (x_hist[H] - x_hist[H - k]) / ((double)k * DT_STEP) : 0.0;
            out_R_val[i] = R_raw + term_eff * vx_end - pen_weight * (pen_excess * inv_sub);
            out_R_raw[i] = R_raw;
        } else {
            out_R_val[i] = -1e18;
            out_R_raw[i] = -1e18;
        }
        out_ok[i] = ok;
    }
}

/* Fast OpenMP MuJoCo closed-loop policy & residual rollout kernel (v5).
 *
 * Links directly against libmujoco.so.2.3.3.
 * Architecture: 18 -> H1 (tanh) -> 6 (tanh) with fan-in scaling and per-group
 * physical obs normalization, evaluated directly inside the mj_step loop.
 *
 * Supports:
 *  1. engine_eval_policies: batch of N parameter vectors theta[N, D] rolled out
 *     closed-loop for H steps at h=0.01 or h=0.005.
 *  2. engine_rollout_policy_actions: single theta rolled out to produce exact
 *     actions U[H, 6] (for gym replay & audit).
 *  3. engine_eval_residual: batch of N residual action plans dU[N, H_ctrl, 6]
 *     applied on top of closed-loop pi_theta for H_ctrl steps + pi_theta alone
 *     for H - H_ctrl steps, recording realized U_real[N, H, 6] for open-loop
 *     h/2 verification via engine_eval_openloop.
 */
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <omp.h>
#include "mujoco/mujoco.h"

#define NQ 9
#define NV 9
#define NU 6
#define OBS_DIM 18
#define FRAME_SKIP 5
#define DT_STEP 0.05
#define CTRL_W 0.1
#define MAX_H 1024
#define MAX_H1 64

typedef struct {
    mjModel *mc;
    mjModel *mf;
    int nthreads;
    mjData **dc;
    mjData **df;
} PolicyEngine;

PolicyEngine *engine_create(const char *xml_path, int nthreads) {
    char err[1024] = "";
    mjModel *mc = mj_loadXML(xml_path, NULL, err, sizeof(err));
    if (!mc) return NULL;
    mjModel *mf = mj_loadXML(xml_path, NULL, err, sizeof(err));
    if (!mf) {
        mj_deleteModel(mc);
        return NULL;
    }
    mf->opt.timestep = mc->opt.timestep * 0.5;

    PolicyEngine *eng = (PolicyEngine *)calloc(1, sizeof(PolicyEngine));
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

void engine_destroy(PolicyEngine *eng) {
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

static inline double clamp5(double v) {
    if (v > 5.0) return 5.0;
    if (v < -5.0) return -5.0;
    return v;
}

static inline void build_obs(const mjData *d, double obs[OBS_DIM]) {
    obs[0] = clamp5(d->qpos[1] * 2.0);          /* z / 0.5 */
    obs[1] = sin(d->qpos[2]);                   /* sin(pitch) */
    obs[2] = cos(d->qpos[2]);                   /* cos(pitch) */
    for (int j = 0; j < 6; ++j) {
        obs[3 + j] = clamp5(d->qpos[3 + j] * 1.25); /* joint pos / 0.8 */
    }
    obs[9]  = clamp5(d->qvel[0] * 0.04);        /* vx / 25.0 */
    obs[10] = clamp5(d->qvel[1] * 0.20);        /* vz / 5.0 */
    obs[11] = clamp5(d->qvel[2] * (1.0 / 15.0));/* wy / 15.0 */
    for (int j = 0; j < 6; ++j) {
        obs[12 + j] = clamp5(d->qvel[3 + j] * 0.05); /* joint vel / 20.0 */
    }
}

static inline void mlp_forward(const double *theta, int H1, const double obs[OBS_DIM], double u[NU]) {
    /* Layout: W1[H1, 18], b1[H1], W2[6, H1], b2[6] */
    const double *W1 = theta;
    const double *b1 = W1 + H1 * OBS_DIM;
    const double *W2 = b1 + H1;
    const double *b2 = W2 + NU * H1;
    const double s1 = 1.0 / sqrt((double)OBS_DIM);
    const double s2 = 1.0 / sqrt((double)H1);

    double h[MAX_H1];
    for (int i = 0; i < H1; ++i) {
        const double *row = W1 + i * OBS_DIM;
        double acc = 0.0;
        for (int j = 0; j < OBS_DIM; ++j) acc += row[j] * obs[j];
        h[i] = tanh(acc * s1 + b1[i]);
    }
    for (int o = 0; o < NU; ++o) {
        const double *row = W2 + o * H1;
        double acc = 0.0;
        for (int i = 0; i < H1; ++i) acc += row[i] * h[i];
        u[o] = tanh(acc * s2 + b2[o]);
    }
}

void engine_eval_policies(
    PolicyEngine *eng,
    int is_fine,
    const double *s0,          /* [18]: qpos[9], qvel[9] */
    const double *w0,          /* [9]: qacc_warmstart[9] */
    const double *thetas,      /* [N, D] contiguous */
    int N,
    int D,
    int H1,
    int H,
    int k_vx,
    double term_eff,
    double max_jv,
    double pen_thresh,
    double pen_weight,
    double *out_R_val,         /* [N] smoothly shaped score */
    double *out_R_raw,         /* [N] exact env return */
    double *out_max_jv,        /* [N] */
    double *out_min_dist,      /* [N] */
    int *out_ok                /* [N] 1 if physically feasible */
) {
    const mjModel *m = is_fine ? eng->mf : eng->mc;
    mjData **datas = is_fine ? eng->df : eng->dc;
    const int sub = is_fine ? (FRAME_SKIP * 2) : FRAME_SKIP;
    const double inv_sub = 1.0 / (double)sub;
    const int k = (k_vx < H) ? k_vx : H;
    const int H_clamped = (H <= MAX_H) ? H : MAX_H;
    const double jv_soft = max_jv - 4.0;

    #pragma omp parallel for num_threads(eng->nthreads) schedule(dynamic, 2)
    for (int i = 0; i < N; ++i) {
        const int tid = omp_get_thread_num();
        mjData *d = datas[tid];
        const double *th = thetas + (size_t)i * (size_t)D;
        double x_hist[MAX_H + 1];
        double obs[OBS_DIM];
        double u[NU];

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
        double jv_barrier = 0.0;
        int ok = 1;
        int t_fail = H_clamped;

        for (int step = 0; step < H_clamped; ++step) {
            build_obs(d, obs);
            mlp_forward(th, H1, obs, u);
            for (int j = 0; j < NU; ++j) {
                d->ctrl[j] = u[j];
                ctrl_sq += u[j] * u[j];
            }
            for (int s = 0; s < sub; ++s) {
                mj_step(m, d);
                if (!isfinite(d->qpos[0]) ||
                    d->warning[mjWARN_BADQPOS].number ||
                    d->warning[mjWARN_BADQVEL].number ||
                    d->warning[mjWARN_BADQACC].number) {
                    ok = 0;
                    t_fail = step;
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
                    if (av > jv_soft) {
                        double ex = av - jv_soft;
                        jv_barrier += ex * ex;
                    }
                }
                if (max_jv_seen > 80.0 || min_dist_seen < -0.10) {
                    ok = 0;
                    t_fail = step;
                    break;
                }
            }
            if (!ok) break;
            x_hist[step + 1] = d->qpos[0];
        }

        if (ok && max_jv_seen > max_jv) {
            ok = 0;
            t_fail = H_clamped;
        }

        if (ok) {
            double R_raw = (x_hist[H_clamped] - x_hist[0]) / DT_STEP - CTRL_W * ctrl_sq;
            double vx_end = (k > 0) ? (x_hist[H_clamped] - x_hist[H_clamped - k]) / ((double)k * DT_STEP) : 0.0;
            double R_val = R_raw + term_eff * vx_end
                         - pen_weight * (pen_excess * inv_sub)
                         - 0.5 * (jv_barrier * inv_sub);
            out_R_val[i] = R_val;
            out_R_raw[i] = R_raw;
        } else {
            /* Smooth infeasible score strictly below feasible returns */
            double jv_ex = (max_jv_seen > max_jv) ? (max_jv_seen - max_jv) : 0.0;
            double pen_ex = (min_dist_seen < -0.10) ? (-0.10 - min_dist_seen) : 0.0;
            out_R_val[i] = -10000.0 + (double)t_fail - 50.0 * jv_ex - 10000.0 * pen_ex;
            out_R_raw[i] = -10000.0;
        }
        out_max_jv[i] = max_jv_seen;
        out_min_dist[i] = min_dist_seen;
        out_ok[i] = ok;
    }
}

void engine_rollout_policy_actions(
    PolicyEngine *eng,
    const double *s0,
    const double *w0,
    const double *theta,
    int H1,
    int H,
    double *out_U /* [H, 6] */
) {
    const mjModel *m = eng->mc;
    mjData *d = eng->dc[0];
    double obs[OBS_DIM];
    double u[NU];
    memcpy(d->qpos, s0, NQ * sizeof(double));
    memcpy(d->qvel, s0 + NQ, NV * sizeof(double));
    memcpy(d->qacc_warmstart, w0, NV * sizeof(double));
    d->time = 0.0;
    memset(d->warning, 0, sizeof(d->warning));
    for (int step = 0; step < H; ++step) {
        build_obs(d, obs);
        mlp_forward(theta, H1, obs, u);
        for (int j = 0; j < NU; ++j) {
            out_U[step * NU + j] = u[j];
            d->ctrl[j] = u[j];
        }
        for (int s = 0; s < FRAME_SKIP; ++s) {
            mj_step(m, d);
        }
    }
}

void engine_eval_residual(
    PolicyEngine *eng,
    const double *s0,
    const double *w0,
    const double *theta,
    int H1,
    const double *dU,          /* [N, H_ctrl, 6] */
    int N,
    int H_ctrl,
    int H,
    int k_vx,
    double term_eff,
    double max_jv,
    double pen_thresh,
    double pen_weight,
    double *out_U_real,        /* [N, H, 6] realized actions at h=0.01 */
    double *out_R_val,
    double *out_R_raw,
    double *out_max_jv,
    double *out_min_dist,
    int *out_ok
) {
    const mjModel *m = eng->mc;
    mjData **datas = eng->dc;
    const int sub = FRAME_SKIP;
    const double inv_sub = 1.0 / (double)sub;
    const int k = (k_vx < H) ? k_vx : H;
    const int H_clamped = (H <= MAX_H) ? H : MAX_H;

    #pragma omp parallel for num_threads(eng->nthreads) schedule(dynamic, 8)
    for (int i = 0; i < N; ++i) {
        const int tid = omp_get_thread_num();
        mjData *d = datas[tid];
        double x_hist[MAX_H + 1];
        double obs[OBS_DIM];
        double u[NU];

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

        const double *du_base = dU + (size_t)i * (size_t)H_ctrl * NU;
        double *ur_base = out_U_real + (size_t)i * (size_t)H * NU;

        for (int step = 0; step < H_clamped; ++step) {
            build_obs(d, obs);
            mlp_forward(theta, H1, obs, u);
            if (step < H_ctrl) {
                const double *du = du_base + (size_t)step * NU;
                for (int j = 0; j < NU; ++j) {
                    double v = u[j] + du[j];
                    if (v > 1.0) v = 1.0;
                    if (v < -1.0) v = -1.0;
                    u[j] = v;
                }
            }
            double *ur = ur_base + (size_t)step * NU;
            for (int j = 0; j < NU; ++j) {
                ur[j] = u[j];
                d->ctrl[j] = u[j];
                ctrl_sq += u[j] * u[j];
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
            double R_raw = (x_hist[H_clamped] - x_hist[0]) / DT_STEP - CTRL_W * ctrl_sq;
            double vx_end = (k > 0) ? (x_hist[H_clamped] - x_hist[H_clamped - k]) / ((double)k * DT_STEP) : 0.0;
            out_R_val[i] = R_raw + term_eff * vx_end - pen_weight * (pen_excess * inv_sub);
            out_R_raw[i] = R_raw;
        } else {
            out_R_val[i] = -1e18;
            out_R_raw[i] = -1e18;
        }
        out_max_jv[i] = max_jv_seen;
        out_min_dist[i] = min_dist_seen;
        out_ok[i] = ok;
    }
}

void engine_eval_openloop_fine(
    PolicyEngine *eng,
    const double *s0,
    const double *w0,
    const double *U,           /* [N, H, 6] */
    int N,
    int H,
    int k_vx,
    double term_eff,
    double max_jv,
    double pen_thresh,
    double pen_weight,
    double *out_R_val,
    double *out_R_raw,
    int *out_ok
) {
    const mjModel *m = eng->mf;
    mjData **datas = eng->df;
    const int sub = FRAME_SKIP * 2;
    const double inv_sub = 1.0 / (double)sub;
    const int k = (k_vx < H) ? k_vx : H;
    const int H_clamped = (H <= MAX_H) ? H : MAX_H;

    #pragma omp parallel for num_threads(eng->nthreads) schedule(dynamic, 4)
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

        const double *u_base = U + (size_t)i * (size_t)H * NU;
        for (int step = 0; step < H_clamped; ++step) {
            const double *u = u_base + (size_t)step * NU;
            for (int j = 0; j < NU; ++j) {
                d->ctrl[j] = u[j];
                ctrl_sq += u[j] * u[j];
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
            double R_raw = (x_hist[H_clamped] - x_hist[0]) / DT_STEP - CTRL_W * ctrl_sq;
            double vx_end = (k > 0) ? (x_hist[H_clamped] - x_hist[H_clamped - k]) / ((double)k * DT_STEP) : 0.0;
            out_R_val[i] = R_raw + term_eff * vx_end - pen_weight * (pen_excess * inv_sub);
            out_R_raw[i] = R_raw;
        } else {
            out_R_val[i] = -1e18;
            out_R_raw[i] = -1e18;
        }
        out_ok[i] = ok;
    }
}

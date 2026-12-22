/* Fast OpenMP MuJoCo Expert-Iteration Rollout Kernel for HalfCheetah-v4 (v8).
 *
 * Adds to v6's 3-stage Successive-Halving engine:
 *  1. Native C vx-blind closed-loop MLP (17 -> 32 -> 6) evaluated inside mj_step.
 *  2. engine_gen_policy_proposals: generates N_pi closed-loop trajectories
 *     u_t = clip(pi(s_t) + eps_t, -1, 1) directly in C+OpenMP.
 *  3. Stage 1 outputs both score_mid and wy_mid so 20% of N2 survivor slots can
 *     preserve high forward-spin launch modes that briefly dip vx while flipping.
 *  4. Stage 2 saves end-of-horizon state (t=H), and engine_eval_tail extends the
 *     top K_tail survivors by H_tail=25..30 steps under closed-loop pi(s) — zero
 *     OOD hallucination, spanning full 41-step ballistic arcs at ~8% extra cost.
 *  5. Soft joint-speed barrier above 42 rad/s in addition to soft penetration
 *     penalty beyond 4.5 cm, preventing late-episode max_jv=50 cliff rejections.
 */
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <omp.h>
#include "mujoco/mujoco.h"

#define NQ 9
#define NV 9
#define NU 6
#define OBS_DIM 17 /* vx-blind: z, sin(p), cos(p), q[3:9], vz, wy, qv[3:9] */
#define H1_MLP 32
#define STATE_DIM 27 /* qpos[9] + qvel[9] + qacc_warmstart[9] */
#define FRAME_SKIP 5
#define DT_STEP 0.05
#define CTRL_W 0.1
#define MAX_H 128

typedef struct {
    mjModel *mc;
    mjModel *mf;
    int nthreads;
    mjData **dc;
    mjData **df;
} ExitEngine;

ExitEngine *engine_create(const char *xml_path, int nthreads) {
    char err[1024] = "";
    mjModel *mc = mj_loadXML(xml_path, NULL, err, sizeof(err));
    if (!mc) return NULL;
    mjModel *mf = mj_loadXML(xml_path, NULL, err, sizeof(err));
    if (!mf) {
        mj_deleteModel(mc);
        return NULL;
    }
    mf->opt.timestep = mc->opt.timestep * 0.5;

    ExitEngine *eng = (ExitEngine *)calloc(1, sizeof(ExitEngine));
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

void engine_destroy(ExitEngine *eng) {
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

static inline double clamp1(double v) {
    return v > 1.0 ? 1.0 : (v < -1.0 ? -1.0 : v);
}

static inline double clamp5(double v) {
    return v > 5.0 ? 5.0 : (v < -5.0 ? -5.0 : v);
}

/* vx-blind 17D observation matching Python distillation */
static inline void build_obs_vxblind(const mjData *d, double obs[OBS_DIM]) {
    obs[0] = clamp5(d->qpos[1] * 2.0);           /* z / 0.5 */
    obs[1] = sin(d->qpos[2]);                    /* sin(pitch) */
    obs[2] = cos(d->qpos[2]);                    /* cos(pitch) */
    for (int j = 0; j < 6; ++j) obs[3 + j] = clamp5(d->qpos[3 + j] * 1.25);
    obs[9]  = clamp5(d->qvel[1] * 0.20);         /* vz / 5.0 */
    obs[10] = clamp5(d->qvel[2] * (1.0 / 15.0)); /* wy / 15.0 */
    for (int j = 0; j < 6; ++j) obs[11 + j] = clamp5(d->qvel[3 + j] * 0.05);
}

/* Layout: W1[32, 17], b1[32], W2[6, 32], b2[6] (total = 774 doubles) */
static inline void mlp_forward(const double *th, const double obs[OBS_DIM], double u[NU]) {
    const double *W1 = th;
    const double *b1 = W1 + H1_MLP * OBS_DIM;
    const double *W2 = b1 + H1_MLP;
    const double *b2 = W2 + NU * H1_MLP;
    double h[H1_MLP];
    for (int i = 0; i < H1_MLP; ++i) {
        const double *row = W1 + i * OBS_DIM;
        double acc = b1[i];
        for (int j = 0; j < OBS_DIM; ++j) acc += row[j] * obs[j];
        h[i] = tanh(acc);
    }
    for (int o = 0; o < NU; ++o) {
        const double *row = W2 + o * H1_MLP;
        double acc = b2[o];
        for (int i = 0; i < H1_MLP; ++i) acc += row[i] * h[i];
        u[o] = tanh(acc);
    }
}

/* Generate N_pi closed-loop proposals U_out[N_pi, H, 6] from pi_theta + eps[N_pi, H, 6]. */
void engine_gen_policy_proposals(
    ExitEngine *eng,
    const double *s0,
    const double *w0,
    const double *theta,
    const double *eps,         /* [N_pi, H, 6] */
    int N_pi,
    int H,
    double *U_out              /* [N_pi, H, 6] */
) {
    const mjModel *m = eng->mc;
    mjData **datas = eng->dc;

    #pragma omp parallel for num_threads(eng->nthreads) schedule(dynamic, 8)
    for (int i = 0; i < N_pi; ++i) {
        const int tid = omp_get_thread_num();
        mjData *d = datas[tid];
        double obs[OBS_DIM], u[NU];
        memcpy(d->qpos, s0, NQ * sizeof(double));
        memcpy(d->qvel, s0 + NQ, NV * sizeof(double));
        memcpy(d->qacc_warmstart, w0, NV * sizeof(double));
        d->time = 0.0;
        memset(d->warning, 0, sizeof(d->warning));

        const double *ep_base = eps + (size_t)i * (size_t)H * NU;
        double *u_base = U_out + (size_t)i * (size_t)H * NU;
        int dead = 0;
        for (int step = 0; step < H; ++step) {
            double *uo = u_base + (size_t)step * NU;
            const double *ep = ep_base + (size_t)step * NU;
            if (!dead) {
                build_obs_vxblind(d, obs);
                mlp_forward(theta, obs, u);
                for (int j = 0; j < NU; ++j) {
                    uo[j] = clamp1(u[j] + ep[j]);
                    d->ctrl[j] = uo[j];
                }
                for (int s = 0; s < FRAME_SKIP; ++s) {
                    mj_step(m, d);
                    if (!isfinite(d->qpos[0]) || d->warning[mjWARN_BADQACC].number) {
                        dead = 1;
                        break;
                    }
                }
            } else {
                for (int j = 0; j < NU; ++j) uo[j] = clamp1(ep[j]);
            }
        }
    }
}

void engine_eval_stage1(
    ExitEngine *eng,
    const double *s0,
    const double *w0,
    const double *U,           /* [N, H_full, 6] */
    int N,
    int H_full,
    int H1,
    int k_vx,
    double term_mid,
    double max_jv,
    double jv_soft,
    double jv_weight,
    double pen_thresh,
    double pen_weight,
    double *out_mid_state,     /* [N, 27] */
    double *out_mid_acc,       /* [N, 5]: ctrl_sq, max_jv, min_dist, pen_excess, jv_excess */
    double *out_score_mid,     /* [N] */
    double *out_wy_mid,        /* [N] mean forward pitch rate for diversity slots */
    int *out_ok                /* [N] */
) {
    const mjModel *m = eng->mc;
    mjData **datas = eng->dc;
    const double inv_sub = 1.0 / (double)FRAME_SKIP;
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
        double ctrl_sq = 0.0, max_jv_seen = 0.0, min_dist_seen = 1e9;
        double pen_excess = 0.0, jv_excess = 0.0, wy_sum = 0.0;
        int ok = 1;

        const double *u_base = U + (size_t)i * (size_t)H_full * NU;
        for (int step = 0; step < H1; ++step) {
            const double *u = u_base + (size_t)step * NU;
            for (int j = 0; j < NU; ++j) { d->ctrl[j] = u[j]; ctrl_sq += u[j] * u[j]; }
            for (int s = 0; s < FRAME_SKIP; ++s) {
                mj_step(m, d);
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
            wy_sum += d->qvel[2];
        }
        if (ok && max_jv_seen > max_jv) ok = 0;

        double *ms = out_mid_state + (size_t)i * STATE_DIM;
        memcpy(ms, d->qpos, NQ * sizeof(double));
        memcpy(ms + NQ, d->qvel, NV * sizeof(double));
        memcpy(ms + NQ + NV, d->qacc_warmstart, NV * sizeof(double));
        double *ma = out_mid_acc + (size_t)i * 5;
        ma[0] = ctrl_sq; ma[1] = max_jv_seen; ma[2] = min_dist_seen;
        ma[3] = pen_excess; ma[4] = jv_excess;

        if (ok) {
            double R_raw = (x_hist[H1] - x_hist[0]) / DT_STEP - CTRL_W * ctrl_sq;
            double vx_mid = (k > 0) ? (x_hist[H1] - x_hist[H1 - k]) / ((double)k * DT_STEP) : 0.0;
            out_score_mid[i] = R_raw + term_mid * vx_mid
                             - pen_weight * (pen_excess * inv_sub)
                             - jv_weight * (jv_excess * inv_sub);
            out_wy_mid[i] = wy_sum / (double)H1;
        } else {
            out_score_mid[i] = -1e18;
            out_wy_mid[i] = -1e9;
        }
        out_ok[i] = ok;
    }
}

void engine_eval_stage2(
    ExitEngine *eng,
    double x0,
    const double *U,
    const double *mid_state,
    const double *mid_acc,
    const int *indices,
    int N2,
    int H_full,
    int H1,
    int k_vx,
    double term_eff,
    double max_jv,
    double jv_soft,
    double jv_weight,
    double pen_thresh,
    double pen_weight,
    double *out_end_state,     /* [N2, 27] saved state at t=H_full for tail rollout */
    double *out_R_val,         /* [N2] */
    double *out_R_raw,         /* [N2] */
    int *out_ok                /* [N2] */
) {
    const mjModel *m = eng->mc;
    mjData **datas = eng->dc;
    const double inv_sub = 1.0 / (double)FRAME_SKIP;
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

        const double *ma = mid_acc + (size_t)i * 5;
        double ctrl_sq = ma[0], max_jv_seen = ma[1], min_dist_seen = ma[2];
        double pen_excess = ma[3], jv_excess = ma[4];
        int ok = 1;
        x_hist[0] = d->qpos[0];
        const double *u_base = U + (size_t)i * (size_t)H_full * NU;

        for (int step = 0; step < H2; ++step) {
            const double *u = u_base + (size_t)(H1 + step) * NU;
            for (int j = 0; j < NU; ++j) { d->ctrl[j] = u[j]; ctrl_sq += u[j] * u[j]; }
            for (int s = 0; s < FRAME_SKIP; ++s) {
                mj_step(m, d);
                if (!isfinite(d->qpos[0]) || d->warning[mjWARN_BADQPOS].number ||
                    d->warning[mjWARN_BADQVEL].number || d->warning[mjWARN_BADQACC].number) {
                    ok = 0; break;
                }
                for (int c = 0; c < d->ncon; ++c) {
                    double dist = d->contact[c].dist;
                    if (dist < min_dist_seen) min_dist_seen = dist;
                    if (dist < -pen_thresh) { double ex = -pen_thresh - dist; pen_excess += ex * ex; }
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

        double *es = out_end_state + (size_t)idx * STATE_DIM;
        memcpy(es, d->qpos, NQ * sizeof(double));
        memcpy(es + NQ, d->qvel, NV * sizeof(double));
        memcpy(es + NQ + NV, d->qacc_warmstart, NV * sizeof(double));

        if (ok) {
            double R_raw = (x_hist[H2] - x0) / DT_STEP - CTRL_W * ctrl_sq;
            double vx_end = (k > 0) ? (x_hist[H2] - x_hist[H2 - k]) / ((double)k * DT_STEP) : 0.0;
            out_R_val[idx] = R_raw + term_eff * vx_end
                           - pen_weight * (pen_excess * inv_sub)
                           - jv_weight * (jv_excess * inv_sub);
            out_R_raw[idx] = R_raw;
        } else {
            out_R_val[idx] = -1e18;
            out_R_raw[idx] = -1e18;
        }
        out_ok[idx] = ok;
    }
}

/* Closed-loop pi_theta tail extension from t=H to t=H+H_tail on top K_tail survivors. */
void engine_eval_tail(
    ExitEngine *eng,
    const double *end_states,  /* [K, 27] */
    const double *theta,
    int K,
    int H_tail,
    int k_vx,
    double term_tail,
    double max_jv,
    double jv_soft,
    double jv_weight,
    double pen_thresh,
    double pen_weight,
    double *out_tail_val,      /* [K] */
    int *out_ok                /* [K] */
) {
    const mjModel *m = eng->mc;
    mjData **datas = eng->dc;
    const double inv_sub = 1.0 / (double)FRAME_SKIP;
    const int k = (k_vx < H_tail) ? k_vx : H_tail;

    #pragma omp parallel for num_threads(eng->nthreads) schedule(dynamic, 4)
    for (int i = 0; i < K; ++i) {
        const int tid = omp_get_thread_num();
        mjData *d = datas[tid];
        double x_hist[MAX_H + 1], obs[OBS_DIM], u[NU];

        const double *es = end_states + (size_t)i * STATE_DIM;
        memcpy(d->qpos, es, NQ * sizeof(double));
        memcpy(d->qvel, es + NQ, NV * sizeof(double));
        memcpy(d->qacc_warmstart, es + NQ + NV, NV * sizeof(double));
        d->time = 0.0;
        memset(d->warning, 0, sizeof(d->warning));

        x_hist[0] = d->qpos[0];
        double ctrl_sq = 0.0, max_jv_seen = 0.0, min_dist_seen = 1e9;
        double pen_excess = 0.0, jv_excess = 0.0;
        int ok = 1;

        for (int step = 0; step < H_tail; ++step) {
            build_obs_vxblind(d, obs);
            mlp_forward(theta, obs, u);
            for (int j = 0; j < NU; ++j) { d->ctrl[j] = u[j]; ctrl_sq += u[j] * u[j]; }
            for (int s = 0; s < FRAME_SKIP; ++s) {
                mj_step(m, d);
                if (!isfinite(d->qpos[0]) || d->warning[mjWARN_BADQPOS].number ||
                    d->warning[mjWARN_BADQVEL].number || d->warning[mjWARN_BADQACC].number) {
                    ok = 0; break;
                }
                for (int c = 0; c < d->ncon; ++c) {
                    double dist = d->contact[c].dist;
                    if (dist < min_dist_seen) min_dist_seen = dist;
                    if (dist < -pen_thresh) { double ex = -pen_thresh - dist; pen_excess += ex * ex; }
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
            double R_tail = (x_hist[H_tail] - x_hist[0]) / DT_STEP - CTRL_W * ctrl_sq;
            double vx_end = (k > 0) ? (x_hist[H_tail] - x_hist[H_tail - k]) / ((double)k * DT_STEP) : 0.0;
            out_tail_val[i] = R_tail + term_tail * vx_end
                            - pen_weight * (pen_excess * inv_sub)
                            - jv_weight * (jv_excess * inv_sub);
        } else {
            out_tail_val[i] = -1e18;
        }
        out_ok[i] = ok;
    }
}

void engine_eval_fine(
    ExitEngine *eng,
    const double *s0,
    const double *w0,
    const double *U,
    int K,
    int H,
    int k_vx,
    double term_eff,
    double max_jv,
    double jv_soft,
    double jv_weight,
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
        double ctrl_sq = 0.0, max_jv_seen = 0.0, min_dist_seen = 1e9;
        double pen_excess = 0.0, jv_excess = 0.0;
        int ok = 1;
        const double *u_base = U + (size_t)i * (size_t)H * NU;
        for (int step = 0; step < H; ++step) {
            const double *u = u_base + (size_t)step * NU;
            for (int j = 0; j < NU; ++j) { d->ctrl[j] = u[j]; ctrl_sq += u[j] * u[j]; }
            for (int s = 0; s < sub; ++s) {
                mj_step(m, d);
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
            double vx_end = (k > 0) ? (x_hist[H] - x_hist[H - k]) / ((double)k * DT_STEP) : 0.0;
            out_R_val[i] = R_raw + term_eff * vx_end
                         - pen_weight * (pen_excess * inv_sub)
                         - jv_weight * (jv_excess * inv_sub);
            out_R_raw[i] = R_raw;
        } else {
            out_R_val[i] = -1e18;
            out_R_raw[i] = -1e18;
        }
        out_ok[i] = ok;
    }
}

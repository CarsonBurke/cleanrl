/* Fast OpenMP MuJoCo rollout kernel for HalfCheetah-v4 physical ceiling (v4).
 *
 * Links directly against libmujoco.so.2.3.3. Each OpenMP thread owns persistent
 * coarse (h=0.01) and fine (h=0.005) mjData buffers; zero heap allocation or
 * trajectory copyout per call. Tracks displacement, terminal velocity, joint
 * speed, and contact penetration directly inside the mj_step loop.
 */
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <omp.h>
#include "mujoco/mujoco.h"

#define NQ 9
#define NV 9
#define NU 6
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
} RolloutEngine;

RolloutEngine *engine_create(const char *xml_path, int nthreads) {
    char err[1024] = "";
    mjModel *mc = mj_loadXML(xml_path, NULL, err, sizeof(err));
    if (!mc) return NULL;
    mjModel *mf = mj_loadXML(xml_path, NULL, err, sizeof(err));
    if (!mf) {
        mj_deleteModel(mc);
        return NULL;
    }
    mf->opt.timestep = mc->opt.timestep * 0.5;

    RolloutEngine *eng = (RolloutEngine *)calloc(1, sizeof(RolloutEngine));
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

void engine_destroy(RolloutEngine *eng) {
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

void engine_eval(
    RolloutEngine *eng,
    int is_fine,
    const double *s0,          /* [18]: qpos[9], qvel[9] */
    const double *w0,          /* [9]: qacc_warmstart[9] */
    const double *U,           /* [N, H, 6] contiguous, already clipped [-1,1] */
    int N,
    int H,
    int k_vx,
    double term_eff,
    double max_jv,
    double pen_thresh,
    double pen_weight,
    double *out_R_val,         /* [N] */
    double *out_R_raw,         /* [N] */
    double *out_max_jv,        /* [N] */
    double *out_min_dist,      /* [N] */
    int *out_ok                /* [N] */
) {
    const mjModel *m = is_fine ? eng->mf : eng->mc;
    mjData **datas = is_fine ? eng->df : eng->dc;
    const int sub = is_fine ? (FRAME_SKIP * 2) : FRAME_SKIP;
    const double inv_sub = 1.0 / (double)sub;
    const int k = (k_vx < H) ? k_vx : H;
    const int H_clamped = (H <= MAX_H) ? H : MAX_H;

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

        const double *u_base = U + (size_t)i * (size_t)H * NU;
        for (int step = 0; step < H_clamped; ++step) {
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
                /* Skip contact check on (step==0, s==0): reflects pre-step s0 */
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
                /* Early abort only on catastrophic blowup */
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
            double R_val = R_raw + term_eff * vx_end - pen_weight * (pen_excess * inv_sub);
            out_R_val[i] = R_val;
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

/* Fast OpenMP MuJoCo Hybrid Box-iLQR + Successive-Halving Rollout Kernel (v7).
 *
 * Combines:
 *  1. Successive-Halving coarse+fine rollout evaluation (from v6) for global
 *     contact-mode discovery.
 *  2. Parallel Multi-Start Proximal Box-iLQR (Tassa et al. 2014) in C+OpenMP:
 *     - Exact 5-substep macro-step FD Jacobians (eps=1e-5, L1-hot 28-double restore)
 *     - Proximal state trust-region W (W[rootx]=0 so K_t never brakes forward speed)
 *     - Soft joint-velocity barrier in stage cost
 *     - Active-set Projected-Newton 6x6 Box-QP (zero tanh saturation)
 *     - Closed-loop backtracking line search with dt-robust min(R_c, R_f) acceptance.
 */
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <omp.h>
#include "mujoco/mujoco.h"

#define NQ 9
#define NV 9
#define NX 18
#define NU 6
#define STATE_DIM 27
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
} HybridEngine;

HybridEngine *engine_create(const char *xml_path, int nthreads) {
    char err[1024] = "";
    mjModel *mc = mj_loadXML(xml_path, NULL, err, sizeof(err));
    if (!mc) return NULL;
    mjModel *mf = mj_loadXML(xml_path, NULL, err, sizeof(err));
    if (!mf) {
        mj_deleteModel(mc);
        return NULL;
    }
    mf->opt.timestep = mc->opt.timestep * 0.5;

    HybridEngine *eng = (HybridEngine *)calloc(1, sizeof(HybridEngine));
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

void engine_destroy(HybridEngine *eng) {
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

/* Eval one open-loop trajectory on m/d (coarse or fine), returning R_val, R_raw, ok. */
static int eval_single_traj(
    const mjModel *m, mjData *d, int is_fine,
    const double *s0, const double *w0, const double *U, int H,
    int k_vx, double term_eff, double max_jv, double pen_thresh, double pen_weight,
    double *out_R_val, double *out_R_raw,
    double *s_hist, double *w_hist /* optional: [H+1, 18] and [H+1, 9] */
) {
    const int sub = is_fine ? (FRAME_SKIP * 2) : FRAME_SKIP;
    const double inv_sub = 1.0 / (double)sub;
    const int k = (k_vx < H) ? k_vx : H;
    double x_hist[MAX_H + 1];

    memcpy(d->qpos, s0, NQ * sizeof(double));
    memcpy(d->qvel, s0 + NQ, NV * sizeof(double));
    memcpy(d->qacc_warmstart, w0, NV * sizeof(double));
    d->time = 0.0;
    memset(d->warning, 0, sizeof(d->warning));

    if (s_hist) {
        memcpy(s_hist, d->qpos, NQ * sizeof(double));
        memcpy(s_hist + NQ, d->qvel, NV * sizeof(double));
    }
    if (w_hist) memcpy(w_hist, d->qacc_warmstart, NV * sizeof(double));

    x_hist[0] = d->qpos[0];
    double ctrl_sq = 0.0, max_jv_seen = 0.0, min_dist_seen = 1e9, pen_excess = 0.0;
    int ok = 1;

    for (int step = 0; step < H; ++step) {
        const double *u = U + (size_t)step * NU;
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
        if (s_hist) {
            double *sh = s_hist + (size_t)(step + 1) * NX;
            memcpy(sh, d->qpos, NQ * sizeof(double));
            memcpy(sh + NQ, d->qvel, NV * sizeof(double));
        }
        if (w_hist) {
            memcpy(w_hist + (size_t)(step + 1) * NV, d->qacc_warmstart, NV * sizeof(double));
        }
    }
    if (ok && max_jv_seen > max_jv) ok = 0;
    if (ok) {
        double R_raw = (x_hist[H] - x_hist[0]) / DT_STEP - CTRL_W * ctrl_sq;
        double vx_end = (k > 0) ? (x_hist[H] - x_hist[H - k]) / ((double)k * DT_STEP) : 0.0;
        *out_R_raw = R_raw;
        *out_R_val = R_raw + term_eff * vx_end - pen_weight * (pen_excess * inv_sub);
    } else {
        *out_R_raw = -1e18;
        *out_R_val = -1e18;
    }
    return ok;
}

/* Cholesky solve for small SPD matrix M[n x n] (n <= 6), M * X = B (B is [n x rhs]).
 * Returns 1 if SPD succeeded, 0 otherwise. */
static int chol_solve_small(const double *M, int n, const double *B, int rhs, double *X) {
    double L[NU * NU];
    memset(L, 0, sizeof(L));
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j <= i; ++j) {
            double sum = M[i * n + j];
            for (int k = 0; k < j; ++k) sum -= L[i * n + k] * L[j * n + k];
            if (i == j) {
                if (!(sum > 1e-12) || !isfinite(sum)) return 0;
                L[i * n + j] = sqrt(sum);
            } else {
                L[i * n + j] = sum / L[j * n + j];
            }
        }
    }
    for (int r = 0; r < rhs; ++r) {
        double y[NU];
        for (int i = 0; i < n; ++i) {
            double sum = B[i * rhs + r];
            for (int k = 0; k < i; ++k) sum -= L[i * n + k] * y[k];
            y[i] = sum / L[i * n + i];
        }
        for (int i = n - 1; i >= 0; --i) {
            double sum = y[i];
            for (int k = i + 1; k < n; ++k) sum -= L[k * n + i] * X[k * rhs + r];
            X[i * rhs + r] = sum / L[i * n + i];
        }
    }
    return 1;
}

/* Compute 5-substep macro-step FD Jacobian (A[18x18], B[18x6]) around (s, w, u). */
static void macro_step_fd(
    const mjModel *m, mjData *d,
    const double *s_nom, const double *w_nom, double t_nom, const double *u_nom,
    const double *s_next_nom, double eps,
    double *A, double *B
) {
    const double inv_eps = 1.0 / eps;
    /* State perturbations */
    for (int j = 0; j < NX; ++j) {
        memcpy(d->qpos, s_nom, NQ * sizeof(double));
        memcpy(d->qvel, s_nom + NQ, NV * sizeof(double));
        memcpy(d->qacc_warmstart, w_nom, NV * sizeof(double));
        d->time = t_nom;
        memset(d->warning, 0, sizeof(d->warning));
        if (j < NQ) d->qpos[j] += eps;
        else d->qvel[j - NQ] += eps;
        memcpy(d->ctrl, u_nom, NU * sizeof(double));
        for (int s = 0; s < FRAME_SKIP; ++s) mj_step(m, d);
        for (int r = 0; r < NQ; ++r) A[r * NX + j] = (d->qpos[r] - s_next_nom[r]) * inv_eps;
        for (int r = 0; r < NV; ++r) A[(NQ + r) * NX + j] = (d->qvel[r] - s_next_nom[NQ + r]) * inv_eps;
    }
    /* Control perturbations */
    for (int j = 0; j < NU; ++j) {
        memcpy(d->qpos, s_nom, NQ * sizeof(double));
        memcpy(d->qvel, s_nom + NQ, NV * sizeof(double));
        memcpy(d->qacc_warmstart, w_nom, NV * sizeof(double));
        d->time = t_nom;
        memset(d->warning, 0, sizeof(d->warning));
        memcpy(d->ctrl, u_nom, NU * sizeof(double));
        d->ctrl[j] += (u_nom[j] > 0.5) ? -eps : eps;
        double sign = (u_nom[j] > 0.5) ? -inv_eps : inv_eps;
        for (int s = 0; s < FRAME_SKIP; ++s) mj_step(m, d);
        for (int r = 0; r < NQ; ++r) B[r * NU + j] = (d->qpos[r] - s_next_nom[r]) * sign;
        for (int r = 0; r < NV; ++r) B[(NQ + r) * NU + j] = (d->qvel[r] - s_next_nom[NQ + r]) * sign;
    }
    /* Soft norm cap on A to prevent Lyapunov explosion across stiff impacts */
    double fnorm2 = 0.0;
    for (int i = 0; i < NX * NX; ++i) fnorm2 += A[i] * A[i];
    if (fnorm2 > 3600.0) { /* ||A||_F > 60 */
        double sc = 60.0 / sqrt(fnorm2);
        for (int i = 0; i < NX * NX; ++i) A[i] *= sc;
    }
}

/* Parallel Multi-Start Proximal Box-iLQR polish over M candidate trajectories. */
void engine_ilqr_polish(
    HybridEngine *eng,
    const double *s0,
    const double *w0,
    double *U_batch,           /* [M, H, 6] modified in place with best dt-robust traj */
    int M,
    int H,
    int n_iters,
    int k_vx,
    double term_eff,
    double max_jv,
    double pen_thresh,
    double pen_weight,
    double *out_rob_score,     /* [M] */
    int *out_ok                /* [M] */
) {
    const mjModel *mc = eng->mc;
    const mjModel *mf = eng->mf;
    mjData **dc_arr = eng->dc;
    mjData **df_arr = eng->df;
    const int k_tail = (k_vx < H) ? k_vx : H;

    /* Proximal state trust-region diagonal W: W[rootx]=0 so K_t never brakes x */
    double W_diag[NX];
    W_diag[0] = 0.0;   /* rootx */
    W_diag[1] = 0.5;   /* rootz */
    W_diag[2] = 0.2;   /* rooty */
    for (int j = 3; j < 9; ++j) W_diag[j] = 0.5;
    W_diag[9] = 0.01;  /* vx */
    W_diag[10] = 0.05; /* vz */
    W_diag[11] = 0.02; /* wy */
    for (int j = 12; j < 18; ++j) W_diag[j] = 0.05;

    const double alphas[5] = {1.0, 0.5, 0.25, 0.1, 0.03};
    const double jv_soft = max_jv - 5.0;
    const double w_jv = 0.5;

    #pragma omp parallel for num_threads(eng->nthreads) schedule(dynamic, 1)
    for (int m_idx = 0; m_idx < M; ++m_idx) {
        const int tid = omp_get_thread_num();
        mjData *dc = dc_arr[tid];
        mjData *df = df_arr[tid];

        double *U_nom = U_batch + (size_t)m_idx * (size_t)H * NU;
        double U_try[MAX_H * NU];
        double s_nom[(MAX_H + 1) * NX];
        double w_nom[(MAX_H + 1) * NV];
        double A_all[MAX_H * NX * NX];
        double B_all[MAX_H * NX * NU];
        double k_ff[MAX_H * NU];
        double K_fb[MAX_H * NU * NX];

        double rc, rrc, rf, rrf;
        int ok_c = eval_single_traj(mc, dc, 0, s0, w0, U_nom, H, k_vx, term_eff, max_jv, pen_thresh, pen_weight, &rc, &rrc, s_nom, w_nom);
        int ok_f = ok_c ? eval_single_traj(mf, df, 1, s0, w0, U_nom, H, k_vx, term_eff, max_jv, pen_thresh, pen_weight, &rf, &rrf, NULL, NULL) : 0;
        if (!ok_c || !ok_f) {
            out_rob_score[m_idx] = -1e18;
            out_ok[m_idx] = 0;
            continue;
        }
        double best_rob = (rc < rf) ? rc : rf;
        double mu = 1.0;

        for (int it = 0; it < n_iters; ++it) {
            /* 1. Compute macro-step FD Jacobians along nominal trajectory */
            for (int t = 0; t < H; ++t) {
                macro_step_fd(
                    mc, dc,
                    s_nom + t * NX, w_nom + t * NV, (double)t * DT_STEP, U_nom + t * NU,
                    s_nom + (t + 1) * NX, 1e-5,
                    A_all + t * NX * NX, B_all + t * NX * NU
                );
            }

            /* 2. Backward Riccati pass (minimization of J = -R_val) */
            int bw_ok = 0;
            for (int attempt = 0; attempt < 4 && !bw_ok; ++attempt) {
                double Vx[NX], Vxx[NX * NX];
                memset(Vx, 0, sizeof(Vx));
                memset(Vxx, 0, sizeof(Vxx));
                Vx[0] = -(1.0 / DT_STEP) - (k_tail > 0 ? term_eff / ((double)k_tail * DT_STEP) : 0.0);

                bw_ok = 1;
                for (int t = H - 1; t >= 0; --t) {
                    const double *A = A_all + t * NX * NX;
                    const double *B = B_all + t * NX * NU;
                    const double *st = s_nom + t * NX;
                    const double *ut = U_nom + t * NU;

                    double lx[NX], lxx_d[NX], lu[NU];
                    memset(lx, 0, sizeof(lx));
                    for (int j = 0; j < NX; ++j) lxx_d[j] = W_diag[j];
                    if (k_tail > 0 && t == H - k_tail) {
                        lx[0] += term_eff / ((double)k_tail * DT_STEP);
                    }
                    for (int j = 3; j < NV; ++j) {
                        double v = st[NQ + j];
                        double av = fabs(v);
                        if (av > jv_soft) {
                            double ex = av - jv_soft;
                            lx[NQ + j] += 2.0 * w_jv * ex * (v >= 0.0 ? 1.0 : -1.0);
                            lxx_d[NQ + j] += 2.0 * w_jv;
                        }
                    }
                    for (int j = 0; j < NU; ++j) lu[j] = 2.0 * CTRL_W * ut[j];

                    /* Vxx_reg = Vxx + mu * diag(W_diag) */
                    double Vreg[NX * NX];
                    memcpy(Vreg, Vxx, sizeof(Vreg));
                    for (int j = 0; j < NX; ++j) Vreg[j * NX + j] += mu * W_diag[j];

                    /* Qx = lx + A^T Vx; Qu = lu + B^T Vx */
                    double Qx[NX], Qu[NU];
                    for (int j = 0; j < NX; ++j) {
                        double s = lx[j];
                        for (int r = 0; r < NX; ++r) s += A[r * NX + j] * Vx[r];
                        Qx[j] = s;
                    }
                    for (int j = 0; j < NU; ++j) {
                        double s = lu[j];
                        for (int r = 0; r < NX; ++r) s += B[r * NU + j] * Vx[r];
                        Qu[j] = s;
                    }

                    /* VregA = Vreg * A [NX x NX], VregB = Vreg * B [NX x NU] */
                    double VregA[NX * NX], VregB[NX * NU];
                    for (int i = 0; i < NX; ++i) {
                        for (int j = 0; j < NX; ++j) {
                            double s = 0.0;
                            for (int r = 0; r < NX; ++r) s += Vreg[i * NX + r] * A[r * NX + j];
                            VregA[i * NX + j] = s;
                        }
                        for (int j = 0; j < NU; ++j) {
                            double s = 0.0;
                            for (int r = 0; r < NX; ++r) s += Vreg[i * NX + r] * B[r * NU + j];
                            VregB[i * NU + j] = s;
                        }
                    }

                    /* Qxx = diag(lxx_d) + A^T VregA, Qux = B^T VregA, Quu = 2*CTRL_W*I + mu*I + B^T VregB */
                    double Qxx[NX * NX], Qux[NU * NX], Quu[NU * NU];
                    for (int i = 0; i < NX; ++i) {
                        for (int j = 0; j < NX; ++j) {
                            double s = (i == j) ? lxx_d[i] : 0.0;
                            for (int r = 0; r < NX; ++r) s += A[r * NX + i] * VregA[r * NX + j];
                            Qxx[i * NX + j] = s;
                        }
                    }
                    for (int i = 0; i < NU; ++i) {
                        for (int j = 0; j < NX; ++j) {
                            double s = 0.0;
                            for (int r = 0; r < NX; ++r) s += B[r * NU + i] * VregA[r * NX + j];
                            Qux[i * NX + j] = s;
                        }
                        for (int j = 0; j < NU; ++j) {
                            double s = (i == j) ? (2.0 * CTRL_W + mu * 0.2) : 0.0;
                            for (int r = 0; r < NX; ++r) s += B[r * NU + i] * VregB[r * NU + j];
                            Quu[i * NU + j] = s;
                        }
                    }

                    /* Box-QP active-set solve for k_t and K_t (u_t + k_t in [-1, 1]) */
                    int clamped[NU];
                    for (int j = 0; j < NU; ++j) {
                        clamped[j] = ((ut[j] >= 1.0 - 1e-6 && Qu[j] < 0.0) ||
                                      (ut[j] <= -1.0 + 1e-6 && Qu[j] > 0.0)) ? 1 : 0;
                    }
                    double kt[NU], Kt[NU * NX];
                    memset(kt, 0, sizeof(kt));
                    memset(Kt, 0, sizeof(Kt));

                    for (int qp_it = 0; qp_it < 2; ++qp_it) {
                        int free_idx[NU], nf = 0;
                        for (int j = 0; j < NU; ++j) if (!clamped[j]) free_idx[nf++] = j;
                        if (nf == 0) break;
                        double Qff[NU * NU], rhs_k[NU], sol_k[NU];
                        for (int i = 0; i < nf; ++i) {
                            rhs_k[i] = -Qu[free_idx[i]];
                            for (int j = 0; j < nf; ++j) Qff[i * nf + j] = Quu[free_idx[i] * NU + free_idx[j]];
                        }
                        if (!chol_solve_small(Qff, nf, rhs_k, 1, sol_k)) {
                            bw_ok = 0;
                            break;
                        }
                        int changed = 0;
                        memset(kt, 0, sizeof(kt));
                        for (int i = 0; i < nf; ++i) {
                            int j = free_idx[i];
                            double un = ut[j] + sol_k[i];
                            if (un > 1.0) { kt[j] = 1.0 - ut[j]; clamped[j] = 1; changed = 1; }
                            else if (un < -1.0) { kt[j] = -1.0 - ut[j]; clamped[j] = 1; changed = 1; }
                            else { kt[j] = sol_k[i]; }
                        }
                        if (!changed || qp_it == 1) {
                            /* Solve K_F = -Qff^{-1} Qux_F on final free set */
                            int nf2 = 0;
                            for (int j = 0; j < NU; ++j) if (!clamped[j]) free_idx[nf2++] = j;
                            if (nf2 > 0) {
                                double Qff2[NU * NU], rhs_K[NU * NX], sol_K[NU * NX];
                                for (int i = 0; i < nf2; ++i) {
                                    for (int j = 0; j < nf2; ++j) Qff2[i * nf2 + j] = Quu[free_idx[i] * NU + free_idx[j]];
                                    for (int j = 0; j < NX; ++j) rhs_K[i * NX + j] = -Qux[free_idx[i] * NX + j];
                                }
                                if (!chol_solve_small(Qff2, nf2, rhs_K, NX, sol_K)) {
                                    bw_ok = 0;
                                    break;
                                }
                                memset(Kt, 0, sizeof(Kt));
                                for (int i = 0; i < nf2; ++i) {
                                    memcpy(Kt + free_idx[i] * NX, sol_K + i * NX, NX * sizeof(double));
                                }
                            }
                            break;
                        }
                    }
                    if (!bw_ok) break;

                    memcpy(k_ff + t * NU, kt, NU * sizeof(double));
                    memcpy(K_fb + t * NU * NX, Kt, NU * NX * sizeof(double));

                    /* General Riccati update: Vx, Vxx */
                    double Quu_k[NU], Quu_K[NU * NX];
                    for (int i = 0; i < NU; ++i) {
                        double s = 0.0;
                        for (int j = 0; j < NU; ++j) s += Quu[i * NU + j] * kt[j];
                        Quu_k[i] = s;
                        for (int j = 0; j < NX; ++j) {
                            double sj = 0.0;
                            for (int r = 0; r < NU; ++r) sj += Quu[i * NU + r] * Kt[r * NX + j];
                            Quu_K[i * NX + j] = sj;
                        }
                    }
                    for (int i = 0; i < NX; ++i) {
                        double s = Qx[i];
                        for (int r = 0; r < NU; ++r) {
                            s += Kt[r * NX + i] * (Quu_k[r] + Qu[r]) + Qux[r * NX + i] * kt[r];
                        }
                        Vx[i] = s;
                    }
                    for (int i = 0; i < NX; ++i) {
                        for (int j = 0; j < NX; ++j) {
                            double s = Qxx[i * NX + j];
                            for (int r = 0; r < NU; ++r) {
                                s += Kt[r * NX + i] * (Quu_K[r * NX + j] + Qux[r * NX + j])
                                   + Qux[r * NX + i] * Kt[r * NX + j];
                            }
                            Vxx[i * NX + j] = s;
                        }
                    }
                    /* Symmetrize & cap Vxx norm */
                    double vn2 = 0.0;
                    for (int i = 0; i < NX; ++i) {
                        for (int j = i; j < NX; ++j) {
                            double avg = 0.5 * (Vxx[i * NX + j] + Vxx[j * NX + i]);
                            Vxx[i * NX + j] = Vxx[j * NX + i] = avg;
                            vn2 += (i == j ? 1.0 : 2.0) * avg * avg;
                        }
                    }
                    if (vn2 > 1e10) {
                        double sc = 1e5 / sqrt(vn2);
                        for (int i = 0; i < NX * NX; ++i) Vxx[i] *= sc;
                    }
                }
                if (!bw_ok) mu *= 5.0;
            }
            if (!bw_ok) break;

            /* 3. Closed-loop backtracking line search with dt-robust acceptance */
            int accepted = 0;
            for (int a_idx = 0; a_idx < 5; ++a_idx) {
                double alpha = alphas[a_idx];
                /* Closed-loop forward rollout on coarse model */
                memcpy(dc->qpos, s0, NQ * sizeof(double));
                memcpy(dc->qvel, s0 + NQ, NV * sizeof(double));
                memcpy(dc->qacc_warmstart, w0, NV * sizeof(double));
                dc->time = 0.0;
                memset(dc->warning, 0, sizeof(dc->warning));

                int cl_ok = 1;
                for (int t = 0; t < H; ++t) {
                    const double *sn = s_nom + t * NX;
                    const double *un = U_nom + t * NU;
                    const double *kt = k_ff + t * NU;
                    const double *Kt = K_fb + t * NU * NX;
                    double ds[NX];
                    for (int j = 0; j < NQ; ++j) ds[j] = dc->qpos[j] - sn[j];
                    for (int j = 0; j < NV; ++j) ds[NQ + j] = dc->qvel[j] - sn[NQ + j];
                    double *ut = U_try + t * NU;
                    for (int j = 0; j < NU; ++j) {
                        double v = un[j] + alpha * kt[j];
                        for (int r = 0; r < NX; ++r) v += Kt[j * NX + r] * ds[r];
                        ut[j] = clamp1(v);
                        dc->ctrl[j] = ut[j];
                    }
                    for (int s = 0; s < FRAME_SKIP; ++s) {
                        mj_step(mc, dc);
                        if (!isfinite(dc->qpos[0]) ||
                            dc->warning[mjWARN_BADQPOS].number ||
                            dc->warning[mjWARN_BADQVEL].number ||
                            dc->warning[mjWARN_BADQACC].number) {
                            cl_ok = 0;
                            break;
                        }
                    }
                    if (!cl_ok) break;
                }
                if (!cl_ok) continue;

                double s_try[(MAX_H + 1) * NX], w_try[(MAX_H + 1) * NV];
                double rc_try, rrc_try, rf_try, rrf_try;
                int ok_ct = eval_single_traj(mc, dc, 0, s0, w0, U_try, H, k_vx, term_eff, max_jv, pen_thresh, pen_weight, &rc_try, &rrc_try, s_try, w_try);
                if (!ok_ct || rc_try <= best_rob + 1e-4) continue;

                /* Only run h/2 check when coarse improved */
                int ok_ft = eval_single_traj(mf, df, 1, s0, w0, U_try, H, k_vx, term_eff, max_jv, pen_thresh, pen_weight, &rf_try, &rrf_try, NULL, NULL);
                if (!ok_ft) continue;
                double rob_try = (rc_try < rf_try) ? rc_try : rf_try;
                if (rob_try > best_rob + 1e-4) {
                    best_rob = rob_try;
                    memcpy(U_nom, U_try, (size_t)H * NU * sizeof(double));
                    memcpy(s_nom, s_try, (size_t)(H + 1) * NX * sizeof(double));
                    memcpy(w_nom, w_try, (size_t)(H + 1) * NV * sizeof(double));
                    mu = (mu * 0.5 > 1e-2) ? mu * 0.5 : 1e-2;
                    accepted = 1;
                    break;
                }
            }
            if (!accepted) {
                mu *= 4.0;
                if (mu > 1e5) break;
            }
        }
        out_rob_score[m_idx] = best_rob;
        out_ok[m_idx] = 1;
    }
}

/* Re-export v6's 3-stage halving evaluator on the same HybridEngine */
void engine_eval_stage1(
    HybridEngine *eng, const double *s0, const double *w0, const double *U,
    int N, int H_full, int H1, int k_vx, double term_mid,
    double max_jv, double pen_thresh, double pen_weight,
    double *out_mid_state, double *out_mid_acc, double *out_score_mid, int *out_ok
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
        double ctrl_sq = 0.0, max_jv_seen = 0.0, min_dist_seen = 1e9, pen_excess = 0.0;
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
                }
                if (max_jv_seen > 80.0 || min_dist_seen < -0.10) { ok = 0; break; }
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
        ma[0] = ctrl_sq; ma[1] = max_jv_seen; ma[2] = min_dist_seen; ma[3] = pen_excess;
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
    HybridEngine *eng, double x0, const double *U, const double *mid_state, const double *mid_acc,
    const int *indices, int N2, int H_full, int H1, int k_vx, double term_eff,
    double max_jv, double pen_thresh, double pen_weight,
    double *out_R_val, double *out_R_raw, int *out_ok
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
        const double *ma = mid_acc + (size_t)i * 4;
        double ctrl_sq = ma[0], max_jv_seen = ma[1], min_dist_seen = ma[2], pen_excess = ma[3];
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
                }
                if (max_jv_seen > 80.0 || min_dist_seen < -0.10) { ok = 0; break; }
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
    HybridEngine *eng, const double *s0, const double *w0, const double *U,
    int K, int H, int k_vx, double term_eff, double max_jv, double pen_thresh, double pen_weight,
    double *out_R_val, double *out_R_raw, int *out_ok
) {
    const mjModel *mf = eng->mf;
    mjData **df_arr = eng->df;
    #pragma omp parallel for num_threads(eng->nthreads) schedule(dynamic, 4)
    for (int i = 0; i < K; ++i) {
        const int tid = omp_get_thread_num();
        out_ok[i] = eval_single_traj(
            mf, df_arr[tid], 1, s0, w0, U + (size_t)i * (size_t)H * NU,
            H, k_vx, term_eff, max_jv, pen_thresh, pen_weight,
            &out_R_val[i], &out_R_raw[i], NULL, NULL
        );
    }
}

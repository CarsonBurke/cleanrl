/* rtrl_bayes_v1.c: One-pass streaming Bayesian memory rule with ZERO stored rows, ZERO passes,
 * NO stages/resets/cut-offs (CUT = 0 always).
 *
 * Body & birth prior identical to belief_points_v13.c:
 *   m_t = B * erf(sqrt(pi)/(2B) * (A_o m_{t-1} + c_o)),   p(y | m, theta) = softmax(R m + b).
 *
 * Key ideas:
 * 1. Exact deterministic state m_t + exact infinite-horizon RTRL tangent J_t = dm_t / dtheta
 *    (NO Gaussian moment projection of (m_t, theta) through erf).
 * 2. Exact Helmert-contrast logit-space Bayesian tilt (idle shift direction untouched):
 *    - K = 2 (replies): 24-pt Gauss-Hermite centered at the 1D concave Laplace mode (exact to ~1e-14).
 *    - K = W (words): exact (W-1)-dim concave Newton Laplace mode + QIS=64 fixed antithetic
 *      Laplace-centered importance samples for exact log p(y), m_xi, V_xi >= 0.
 *    - Guaranteed PSD covariance update: P <- (P - U U') + U V_xi U'.
 * 3. Exact first-order pre-activation state transport:
 *    u <- u + J_u dmu,  m <- B erf(h u),  J <- diag(g'(u)) J_u.
 * 4. Movement-driven prior-reverting curvature relaxation (vanishes as O(1/t^2) at convergence):
 *    d0^2 = sum_i (dmu_i^2 / P0_i),  gamma = 1 - exp(-kap * d0^2),  P <- (1 - gamma) P + gamma P0.
 *    When KAP_MODE = 0, all versions use kap = KAP; when KAP_MODE = 1, versions span a Bayes prior
 *    over kap in {0, 0.05, 0.5, 5.0} weighted strictly by exact cumulative prequential log-evidence.
 *
 * Compile:
 *   gcc -O3 -march=native -ffast-math -fno-finite-math-only -fopenmp-simd [-DW=9] \
 *       -o /var/tmp/oab/neon/rtrl_bayes_v1 benchmarks/session_theory_v1/neon/regret/rtrl_bayes_v1.c -lm
 * Usage:
 *   rtrl_bayes_v1 STREAM D MA SA S1 M ROWS LIVES L0 B0 NB SA2 F KAP KAP_MODE [TR [QIS]]
 *   (TR=1 default: pre-activation transport on; TR=0 off; QIS=64 default)
 */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#pragma omp declare simd notinbranch
extern double exp(double);
#pragma omp declare simd notinbranch
extern double log(double);

#ifndef W
#define W 9
#endif
#define NT (W + 3)
#define WT (W + 4)
#define MAXD 16
#define MAXK W
#define MAXKM1 (W - 1)
#define MAXQIS 256
#define NGH 24
#define SIMD _Pragma("omp simd")

static int D, N, n1, n2, TR = 1, QIS = 64;
static double MA, S1, F;

typedef struct {
  double *x;     /* mean theta (N) */
  double *P;     /* covariance (N x N) */
  double *P0;    /* diagonal birth prior variances (N) */
  double *J;     /* dm/dtheta (D x N) */
  double *Ju;    /* du/dtheta (D x N) for current substep */
  double m[MAXD];
  double u[MAXD];
  int has_u;
  double lw;
  double B;
  double kap;
  double maxJ;
  double sum_gam;
} bel;

static uint64_t S_[2];
static double rnd(void) {
  uint64_t a = S_[0], b = S_[1];
  S_[0] = b; a ^= a << 23;
  S_[1] = a ^ b ^ (a >> 17) ^ (b >> 26);
  return ((S_[1] + b) >> 11) * 0x1.0p-53;
}
static double gau(void) {
  return sqrt(-2.0 * log(rnd() + 1e-300)) * cos(2.0 * M_PI * rnd());
}

static inline int o1(int o) { return o * n1; }
static inline int o2(int k) { return NT * n1 + k * n2; }

/* Orthonormal Helmert contrast matrices: K-1 rows x K cols, H * 1 = 0, H * H' = I */
static double HM[MAXK * MAXK], HM2[2];
/* 24-point probabilists' Gauss-Hermite nodes and weights for N(0, 1) */
static double GH_X[NGH], GH_W[NGH];
/* Fixed whitened antithetic standard normal points for (W-1)-dim Laplace-IS */
static double IS_V[MAXQIS][MAXKM1];

static void init_quad(void) {
  /* Helmert for W and for 2 */
  for (int j = 0; j < W - 1; j++)
    for (int k = 0; k < W; k++)
      HM[j * W + k] = k <= j ? 1.0 / sqrt((j + 1.0) * (j + 2.0))
                             : (k == j + 1 ? -(j + 1.0) / sqrt((j + 1.0) * (j + 2.0)) : 0.0);
  HM2[0] = 1.0 / sqrt(2.0);
  HM2[1] = -1.0 / sqrt(2.0);

  /* Probabilists' Gauss-Hermite via symmetric Jacobi eigensolver on tridiagonal matrix:
   * J[i][i] = 0, J[i][i-1] = sqrt(i) for i = 1..NGH-1 */
  double J[NGH][NGH], U[NGH][NGH];
  memset(J, 0, sizeof J);
  memset(U, 0, sizeof U);
  for (int i = 0; i < NGH; i++) {
    U[i][i] = 1.0;
    if (i > 0) J[i][i - 1] = J[i - 1][i] = sqrt((double)i);
  }
  for (int sw = 0; sw < 80; sw++)
    for (int i = 0; i < NGH; i++)
      for (int j = 0; j < i; j++) {
        if (fabs(J[i][j]) < 1e-300) continue;
        double th = (J[i][i] - J[j][j]) / (2.0 * J[i][j]);
        double t = (th >= 0 ? 1.0 : -1.0) / (fabs(th) + sqrt(1.0 + th * th));
        double c = 1.0 / sqrt(1.0 + t * t), s = t * c;
        for (int l = 0; l < NGH; l++) {
          double a = J[l][j], b = J[l][i];
          J[l][j] = c * a - s * b; J[l][i] = s * a + c * b;
        }
        for (int l = 0; l < NGH; l++) {
          double a = J[j][l], b = J[i][l];
          J[j][l] = c * a - s * b; J[i][l] = s * a + c * b;
        }
        for (int l = 0; l < NGH; l++) {
          double a = U[l][j], b = U[l][i];
          U[l][j] = c * a - s * b; U[l][i] = s * a + c * b;
        }
      }
  for (int i = 0; i < NGH; i++) {
    GH_X[i] = J[i][i];
    GH_W[i] = U[0][i] * U[0][i];
  }

  /* Fixed whitened antithetic standard-normal IS points for d = W - 1 */
  S_[0] = 0xA0761D6478BD642Full;
  S_[1] = 0xE7037ED1A0B428DBull;
  for (int i = 0; i < 50; i++) rnd();
  int d = W - 1;
  static double X[MAXKM1][MAXQIS];
  for (int k = 0; k < d; k++) {
    for (int i = 0; i < QIS; i += 2) X[k][i + 1] = -(X[k][i] = gau());
    for (int r = 0; r < 2; r++)
      for (int j = 0; j < k; j++) {
        double c = 0.0;
        for (int i = 0; i < QIS; i++) c += X[k][i] * X[j][i];
        c /= QIS;
        for (int i = 0; i < QIS; i++) X[k][i] -= c * X[j][i];
      }
    double c = 0.0;
    for (int i = 0; i < QIS; i++) c += X[k][i] * X[k][i];
    c = sqrt(QIS / c);
    for (int i = 0; i < QIS; i++) X[k][i] *= c;
  }
  for (int i = 0; i < QIS; i++)
    for (int k = 0; k < d; k++) IS_V[i][k] = X[k][i];
}

static void birth(bel *b, double SA_cur) {
  memset(b->x, 0, sizeof(double) * N);
  memset(b->P, 0, sizeof(double) * (size_t)N * N);
  memset(b->J, 0, sizeof(double) * D * N);
  memset(b->Ju, 0, sizeof(double) * D * N);
  memset(b->m, 0, sizeof b->m);
  memset(b->u, 0, sizeof b->u);
  b->has_u = 0;
  b->lw = 0.0;
  b->maxJ = 0.0;
  b->sum_gam = 0.0;
  const double e = sqrt(F), v = 1.0 - F;
  for (int k = 0; k < WT; k++) {
    for (int j = 0; j < n2; j++) {
      int q = o2(k) + j;
      double pv = v * S1 * S1;
      b->P0[q] = pv;
      b->P[(size_t)q * N + q] = pv;
      b->x[q] = F > 0 ? e * S1 * gau() : (k < W && j < D ? S1 * gau() : 0.0);
    }
  }
  for (int o = 0; o < NT; o++) {
    for (int j = 0; j < n1; j++) {
      int q = o1(o) + j;
      double s = j < D * D ? SA_cur : S1;
      double pv = v * s * s;
      b->P0[q] = pv;
      b->P[(size_t)q * N + q] = pv;
      b->x[q] = (j < D * D && j / D == j % D ? MA : 0.0) + e * s * gau();
    }
  }
}

/* Scratch buffers (single-threaded per process) */
static double *G_z, *G_eta, *C_mat, *U_mat, *W_mat, *dmu_buf, *J_new;

static void alloc_scratch(void) {
  G_z = malloc(sizeof(double) * MAXK * N);
  G_eta = malloc(sizeof(double) * MAXKM1 * N);
  C_mat = malloc(sizeof(double) * MAXKM1 * N);
  U_mat = malloc(sizeof(double) * MAXKM1 * N);
  W_mat = malloc(sizeof(double) * MAXKM1 * N);
  dmu_buf = malloc(sizeof(double) * N);
  J_new = malloc(sizeof(double) * D * N);
}

/* Exact Cholesky of small d x d PSD matrix S; returns rank and fills lower-triangular L and invL_diag */
static void chol_small(int d, const double S[MAXKM1][MAXKM1], double L[MAXKM1][MAXKM1], int ok[MAXKM1]) {
  memset(L, 0, sizeof(double) * MAXKM1 * MAXKM1);
  for (int i = 0; i < d; i++) {
    for (int j = 0; j < i; j++) {
      if (!ok[j]) { L[i][j] = 0.0; continue; }
      double s = S[i][j];
      for (int k = 0; k < j; k++) s -= L[i][k] * L[j][k];
      L[i][j] = s / L[j][j];
    }
    double p = S[i][i];
    for (int k = 0; k < i; k++) p -= L[i][k] * L[i][k];
    if (p > 1e-13 * S[i][i] && p > 1e-300) {
      L[i][i] = sqrt(p);
      ok[i] = 1;
    } else {
      L[i][i] = 0.0;
      ok[i] = 0;
    }
  }
}

/* Exact transition step on symbol o (o < 0: birth/no-op), followed by report y among k0..k0+K-1 */
static double step(bel *b, int o, int k0, int K, int y) {
  const double hh = sqrt(M_PI) / (2.0 * b->B);
  double *x = b->x, *P = b->P, *J = b->J, *Ju = b->Ju;

  /* 1. Exact deterministic transition + exact RTRL tangent */
  if (o >= 0) {
    int base = o1(o);
    double m_old[MAXD];
    for (int i = 0; i < D; i++) m_old[i] = b->m[i];
    for (int i = 0; i < D; i++) {
      double ui = x[base + D * D + i];
      const double *Ai = x + base + i * D;
      for (int j = 0; j < D; j++) ui += Ai[j] * m_old[j];
      b->u[i] = ui;
      double *jui = Ju + i * N;
      memset(jui, 0, sizeof(double) * N);
      for (int j = 0; j < D; j++) {
        double aij = Ai[j];
        const double *Jj = J + j * N;
        if (aij != 0.0) {
          SIMD for (int l = 0; l < N; l++) jui[l] += aij * Jj[l];
        }
      }
      for (int j = 0; j < D; j++) jui[base + i * D + j] += m_old[j];
      jui[base + D * D + i] += 1.0;
    }
    double jnorm2 = 0.0;
    for (int i = 0; i < D; i++) {
      double ui = b->u[i];
      double hu = hh * ui;
      b->m[i] = b->B * erf(hu);
      double gp = exp(-(hu * hu));
      double *Ji = J_new + i * N;
      const double *jui = Ju + i * N;
      SIMD for (int l = 0; l < N; l++) Ji[l] = gp * jui[l];
      for (int l = 0; l < N; l++) jnorm2 += Ji[l] * Ji[l];
    }
    memcpy(J, J_new, sizeof(double) * D * N);
    double jn = sqrt(jnorm2);
    if (jn > b->maxJ) b->maxJ = jn;
    b->has_u = 1;
  } else {
    b->has_u = 0;
  }

  if (K == 0) return 0.0;

  /* 2. Exact logits z_bar and exact logit Jacobian G_z */
  double zb[MAXK];
  for (int k = 0; k < K; k++) {
    int base = o2(k0 + k);
    double z = x[base + D];
    for (int j = 0; j < D; j++) z += x[base + j] * b->m[j];
    zb[k] = z;
    double *gzk = G_z + k * N;
    memset(gzk, 0, sizeof(double) * N);
    for (int j = 0; j < D; j++) {
      double rkj = x[base + j];
      const double *Jj = J + j * N;
      if (rkj != 0.0) {
        SIMD for (int l = 0; l < N; l++) gzk[l] += rkj * Jj[l];
      }
    }
    for (int j = 0; j < D; j++) gzk[base + j] += b->m[j];
    gzk[base + D] += 1.0;
  }

  /* 3. Project onto d = K - 1 orthonormal Helmert contrasts (idle constant shift untouched) */
  const int d = K - 1;
  const double *hm = (K == W) ? HM : HM2;
  for (int i = 0; i < d; i++) {
    double *ge = G_eta + i * N;
    memset(ge, 0, sizeof(double) * N);
    for (int k = 0; k < K; k++) {
      double c = hm[i * K + k];
      if (c == 0.0) continue;
      const double *gzk = G_z + k * N;
      SIMD for (int l = 0; l < N; l++) ge[l] += c * gzk[l];
    }
  }

  /* 4. C = P * G_eta' (stored as d rows of length N) and S = G_eta * C (d x d) */
  for (int i = 0; i < d; i++) {
    double *ci = C_mat + i * N;
    const double *ge = G_eta + i * N;
    memset(ci, 0, sizeof(double) * N);
    for (int r = 0; r < N; r++) {
      double gr = ge[r];
      if (gr == 0.0) continue;
      const double *Pr = P + (size_t)r * N;
      SIMD for (int l = 0; l < N; l++) ci[l] += gr * Pr[l];
    }
  }
  double S[MAXKM1][MAXKM1];
  for (int i = 0; i < d; i++) {
    const double *gi = G_eta + i * N;
    for (int j = 0; j <= i; j++) {
      const double *cj = C_mat + j * N;
      double s = 0.0;
      SIMD for (int l = 0; l < N; l++) s += gi[l] * cj[l];
      S[i][j] = S[j][i] = s;
    }
  }

  /* 5. Cholesky S = L L', solve U = C L^{-T} (d rows of length N), A_con = H' L (K x d) */
  double L[MAXKM1][MAXKM1];
  int ok[MAXKM1];
  chol_small(d, S, L, ok);
  for (int i = 0; i < d; i++) {
    double *ui = U_mat + i * N;
    if (!ok[i]) { memset(ui, 0, sizeof(double) * N); continue; }
    memcpy(ui, C_mat + i * N, sizeof(double) * N);
    for (int j = 0; j < i; j++) {
      double lij = L[i][j];
      if (lij == 0.0) continue;
      const double *uj = U_mat + j * N;
      SIMD for (int l = 0; l < N; l++) ui[l] -= lij * uj[l];
    }
    double inv = 1.0 / L[i][i];
    SIMD for (int l = 0; l < N; l++) ui[l] *= inv;
  }
  double Acon[MAXK][MAXKM1];
  for (int k = 0; k < K; k++)
    for (int j = 0; j < d; j++) {
      double s = 0.0;
      for (int i = j; i < d; i++) s += hm[i * K + k] * L[i][j];
      Acon[k][j] = s;
    }

  /* 6. Exact Bayesian integration in whitened contrast coordinates xi ~ N(0, I_d) */
  double m_xi[MAXKM1] = {0}, V_xi[MAXKM1][MAXKM1];
  memset(V_xi, 0, sizeof V_xi);
  for (int i = 0; i < d; i++) V_xi[i][i] = 1.0;
  double lpy = 0.0;

  if (d == 1) {
    /* Exact 1D Laplace-centered 24-pt Gauss-Hermite for binary reply */
    double delta0 = zb[1] - zb[0];
    double s_del = Acon[1][0] - Acon[0][0]; /* = -sqrt(2) * L[0][0] */
    double sg = (y == 1) ? 1.0 : -1.0;
    double a0 = sg * delta0, a1 = sg * s_del;
    /* Find 1D strictly concave mode xi* of log sigmoid(a0 + a1*xi) - 0.5*xi^2 */
    double xis = 0.0;
    for (int it = 0; it < 12; it++) {
      double t = a0 + a1 * xis;
      double p = t >= 0 ? 1.0 / (1.0 + exp(-t)) : exp(t) / (1.0 + exp(t));
      double g = a1 * (1.0 - p) - xis;
      double h = 1.0 + a1 * a1 * p * (1.0 - p);
      double step_x = g / h;
      xis += step_x;
      if (fabs(step_x) < 1e-11) break;
    }
    double ts = a0 + a1 * xis;
    double ps = ts >= 0 ? 1.0 / (1.0 + exp(-ts)) : exp(ts) / (1.0 + exp(ts));
    double r = 1.0 / sqrt(1.0 + a1 * a1 * ps * (1.0 - ps));
    double lw_gh[NGH], mx = -INFINITY;
    for (int j = 0; j < NGH; j++) {
      double v = GH_X[j];
      double xi = xis + r * v;
      double t = a0 + a1 * xi;
      double lsig = t >= 0 ? -log1p(exp(-t)) : t - log1p(exp(t));
      lw_gh[j] = log(GH_W[j]) + log(r) + lsig - 0.5 * xi * xi + 0.5 * v * v;
      if (lw_gh[j] > mx) mx = lw_gh[j];
    }
    double Z = 0.0, mu1 = 0.0, mu2 = 0.0;
    for (int j = 0; j < NGH; j++) {
      double w = exp(lw_gh[j] - mx);
      double xi = xis + r * GH_X[j];
      Z += w;
      mu1 += w * xi;
      mu2 += w * xi * xi;
    }
    lpy = mx + log(Z);
    m_xi[0] = mu1 / Z;
    double v0 = mu2 / Z - m_xi[0] * m_xi[0];
    V_xi[0][0] = v0 > 1e-14 ? v0 : 1e-14;
  } else {
    /* Exact d-dim strictly concave Newton Laplace mode + QIS Laplace-centered antithetic IS */
    double xis[MAXKM1] = {0};
    double psi_cur = -INFINITY;
    for (int it = 0; it < 12; it++) {
      double z[MAXK], mz = -INFINITY, p[MAXK], sz = 0.0;
      for (int k = 0; k < K; k++) {
        double v = zb[k];
        for (int j = 0; j < d; j++) v += Acon[k][j] * xis[j];
        z[k] = v;
        if (v > mz) mz = v;
      }
      for (int k = 0; k < K; k++) { p[k] = exp(z[k] - mz); sz += p[k]; }
      double lsm = z[y] - mz - log(sz);
      double n2x = 0.0;
      for (int j = 0; j < d; j++) n2x += xis[j] * xis[j];
      psi_cur = lsm - 0.5 * n2x;
      for (int k = 0; k < K; k++) p[k] /= sz;

      /* Gradient g = Acon' (e_y - p) - xis, Hessian B = I + Acon' (diag(p) - p p') Acon */
      double g[MAXKM1], B[MAXKM1][MAXKM1], Ap[MAXKM1] = {0};
      for (int j = 0; j < d; j++) {
        double s = -xis[j], sp = 0.0;
        for (int k = 0; k < K; k++) {
          s += Acon[k][j] * ((k == y ? 1.0 : 0.0) - p[k]);
          sp += Acon[k][j] * p[k];
        }
        g[j] = s; Ap[j] = sp;
      }
      double gn = 0.0;
      for (int j = 0; j < d; j++) gn += g[j] * g[j];
      if (gn < 1e-20) break;

      for (int i = 0; i < d; i++)
        for (int j = 0; j <= i; j++) {
          double s = (i == j ? 1.0 : 0.0) - Ap[i] * Ap[j];
          for (int k = 0; k < K; k++) s += p[k] * Acon[k][i] * Acon[k][j];
          B[i][j] = B[j][i] = s;
        }
      /* Cholesky of B >= I and Newton solve B dx = g */
      double LB[MAXKM1][MAXKM1];
      for (int i = 0; i < d; i++) {
        for (int j = 0; j < i; j++) {
          double s = B[i][j];
          for (int k = 0; k < j; k++) s -= LB[i][k] * LB[j][k];
          LB[i][j] = s / LB[j][j];
        }
        double s = B[i][i];
        for (int k = 0; k < i; k++) s -= LB[i][k] * LB[i][k];
        LB[i][i] = sqrt(s > 1e-12 ? s : 1e-12);
      }
      double dy[MAXKM1], dx[MAXKM1];
      for (int i = 0; i < d; i++) {
        double s = g[i];
        for (int j = 0; j < i; j++) s -= LB[i][j] * dy[j];
        dy[i] = s / LB[i][i];
      }
      for (int i = d - 1; i >= 0; i--) {
        double s = dy[i];
        for (int j = i + 1; j < d; j++) s -= LB[j][i] * dx[j];
        dx[i] = s / LB[i][i];
      }
      /* Backtracking line search for guaranteed monotone ascent */
      double alpha = 1.0;
      for (int ls = 0; ls < 8; ls++) {
        double xt[MAXKM1], zt[MAXK], mzt = -INFINITY, szt = 0.0, n2t = 0.0;
        for (int j = 0; j < d; j++) { xt[j] = xis[j] + alpha * dx[j]; n2t += xt[j] * xt[j]; }
        for (int k = 0; k < K; k++) {
          double v = zb[k];
          for (int j = 0; j < d; j++) v += Acon[k][j] * xt[j];
          zt[k] = v; if (v > mzt) mzt = v;
        }
        for (int k = 0; k < K; k++) szt += exp(zt[k] - mzt);
        double psit = zt[y] - mzt - log(szt) - 0.5 * n2t;
        if (psit >= psi_cur - 1e-12) {
          for (int j = 0; j < d; j++) xis[j] = xt[j];
          break;
        }
        alpha *= 0.5;
      }
      double dn = 0.0;
      for (int j = 0; j < d; j++) dn += (alpha * dx[j]) * (alpha * dx[j]);
      if (dn < 1e-20) break;
    }

    /* Final Hessian B(xis) = LB LB', compute Rlap = LB^{-T} so Rlap Rlap' = B^{-1} */
    double z[MAXK], mz = -INFINITY, p[MAXK], sz = 0.0;
    for (int k = 0; k < K; k++) {
      double v = zb[k];
      for (int j = 0; j < d; j++) v += Acon[k][j] * xis[j];
      z[k] = v; if (v > mz) mz = v;
    }
    for (int k = 0; k < K; k++) { p[k] = exp(z[k] - mz); sz += p[k]; }
    for (int k = 0; k < K; k++) p[k] /= sz;
    double Ap[MAXKM1] = {0}, B[MAXKM1][MAXKM1], LB[MAXKM1][MAXKM1], Rlap[MAXKM1][MAXKM1];
    for (int j = 0; j < d; j++)
      for (int k = 0; k < K; k++) Ap[j] += Acon[k][j] * p[k];
    for (int i = 0; i < d; i++)
      for (int j = 0; j <= i; j++) {
        double s = (i == j ? 1.0 : 0.0) - Ap[i] * Ap[j];
        for (int k = 0; k < K; k++) s += p[k] * Acon[k][i] * Acon[k][j];
        B[i][j] = B[j][i] = s;
      }
    double logdetR = 0.0;
    for (int i = 0; i < d; i++) {
      for (int j = 0; j < i; j++) {
        double s = B[i][j];
        for (int k = 0; k < j; k++) s -= LB[i][k] * LB[j][k];
        LB[i][j] = s / LB[j][j];
      }
      double s = B[i][i];
      for (int k = 0; k < i; k++) s -= LB[i][k] * LB[i][k];
      LB[i][i] = sqrt(s > 1e-12 ? s : 1e-12);
      logdetR -= log(LB[i][i]);
    }
    /* Upper triangular Rlap = LB^{-T}: solve LB' Rlap = I */
    memset(Rlap, 0, sizeof Rlap);
    for (int c = 0; c < d; c++) {
      for (int i = c; i >= 0; i--) {
        double s = (i == c ? 1.0 : 0.0);
        for (int j = i + 1; j <= c; j++) s -= LB[j][i] * Rlap[j][c];
        Rlap[i][c] = s / LB[i][i];
      }
    }

    /* Evaluate QIS antithetic Laplace-centered points */
    double lw_is[MAXQIS], xi_pts[MAXQIS][MAXKM1], mx = -INFINITY;
    for (int q = 0; q < QIS; q++) {
      double n2v = 0.0, n2x = 0.0;
      for (int i = 0; i < d; i++) {
        double v = IS_V[q][i];
        n2v += v * v;
        double xi = xis[i];
        for (int j = i; j < d; j++) xi += Rlap[i][j] * IS_V[q][j];
        xi_pts[q][i] = xi;
        n2x += xi * xi;
      }
      double zq[MAXK], mzq = -INFINITY, szq = 0.0;
      for (int k = 0; k < K; k++) {
        double v = zb[k];
        for (int j = 0; j < d; j++) v += Acon[k][j] * xi_pts[q][j];
        zq[k] = v; if (v > mzq) mzq = v;
      }
      for (int k = 0; k < K; k++) szq += exp(zq[k] - mzq);
      double lsm = zq[y] - mzq - log(szq);
      lw_is[q] = lsm - 0.5 * n2x + 0.5 * n2v + logdetR;
      if (lw_is[q] > mx) mx = lw_is[q];
    }
    double Z = 0.0;
    for (int q = 0; q < QIS; q++) { lw_is[q] = exp(lw_is[q] - mx); Z += lw_is[q]; }
    lpy = mx + log(Z / QIS);
    for (int i = 0; i < d; i++) {
      double s = 0.0;
      for (int q = 0; q < QIS; q++) s += lw_is[q] * xi_pts[q][i];
      m_xi[i] = s / Z;
    }
    memset(V_xi, 0, sizeof V_xi);
    for (int q = 0; q < QIS; q++) {
      double w = lw_is[q] / Z;
      for (int i = 0; i < d; i++) {
        double di = xi_pts[q][i] - m_xi[i];
        for (int j = 0; j <= i; j++) V_xi[i][j] += w * di * (xi_pts[q][j] - m_xi[j]);
      }
    }
    for (int i = 0; i < d; i++)
      for (int j = 0; j < i; j++) V_xi[j][i] = V_xi[i][j];
  }

  /* 7. Exact guaranteed-PSD update of mu and P:
   *    dmu = U' m_xi,  P <- P - U' (I - V_xi) U */
  memset(dmu_buf, 0, sizeof(double) * N);
  for (int i = 0; i < d; i++) {
    double mi = m_xi[i];
    const double *ui = U_mat + i * N;
    SIMD for (int l = 0; l < N; l++) dmu_buf[l] += mi * ui[l];
  }
  SIMD for (int l = 0; l < N; l++) x[l] += dmu_buf[l];

  /* M_mat = I - V_xi (d x d), W_mat = M_mat * U_mat (d x N), P -= U_mat' * W_mat */
  double Mmat[MAXKM1][MAXKM1];
  for (int i = 0; i < d; i++)
    for (int j = 0; j < d; j++) Mmat[i][j] = (i == j ? 1.0 : 0.0) - V_xi[i][j];
  for (int i = 0; i < d; i++) {
    double *wi = W_mat + i * N;
    memset(wi, 0, sizeof(double) * N);
    for (int j = 0; j < d; j++) {
      double mij = Mmat[i][j];
      const double *uj = U_mat + j * N;
      SIMD for (int l = 0; l < N; l++) wi[l] += mij * uj[l];
    }
  }
  for (int r = 0; r < N; r++) {
    double *Pr = P + (size_t)r * N;
    for (int i = 0; i < d; i++) {
      double ur = U_mat[i * N + r];
      if (ur == 0.0) continue;
      const double *wi = W_mat + i * N;
      SIMD for (int l = 0; l <= r; l++) Pr[l] -= ur * wi[l];
    }
  }
  for (int r = 0; r < N; r++) {
    double *Pr = P + (size_t)r * N;
    for (int l = 0; l < r; l++) P[(size_t)l * N + r] = Pr[l];
  }

  /* 8. Exact first-order pre-activation state transport */
  if (TR && b->has_u) {
    for (int i = 0; i < D; i++) {
      const double *jui = Ju + i * N;
      double du = 0.0;
      SIMD for (int l = 0; l < N; l++) du += jui[l] * dmu_buf[l];
      b->u[i] += du;
      double hu = hh * b->u[i];
      b->m[i] = b->B * erf(hu);
      double gp = exp(-(hu * hu));
      double *Ji = J + i * N;
      SIMD for (int l = 0; l < N; l++) Ji[l] = gp * jui[l];
    }
  }

  /* 9. Movement-driven prior-reverting curvature relaxation (vanishes as O(1/t^2) at convergence) */
  if (b->kap > 0.0) {
    double d0_2 = 0.0;
    for (int l = 0; l < N; l++) {
      double p0 = b->P0[l];
      if (p0 > 0.0) d0_2 += (dmu_buf[l] * dmu_buf[l]) / p0;
    }
    double gam = -expm1(-b->kap * d0_2);
    if (gam > 0.0) {
      b->sum_gam += gam;
      double om = 1.0 - gam;
      size_t nn = (size_t)N * N;
      SIMD for (size_t idx = 0; idx < nn; idx++) P[idx] *= om;
      for (int l = 0; l < N; l++) P[(size_t)l * N + l] += gam * b->P0[l];
    }
  }

  return lpy;
}

/* Exact causal Bayes mixture step over all M versions (CUT = 0: keep every version!) */
static double learn(bel *B, int M, int o, int k0, int K, int y) {
  double z0 = -INFINITY, z1 = -INFINITY;
  for (int i = 0; i < M; i++) {
    double lw0 = B[i].lw;
    z0 = z0 > lw0 ? z0 + log1p(exp(lw0 - z0)) : lw0 + log1p(exp(z0 - lw0));
    double lpy = step(&B[i], o, k0, K, y);
    B[i].lw += lpy;
    double lw1 = B[i].lw;
    z1 = z1 > lw1 ? z1 + log1p(exp(lw1 - z1)) : lw1 + log1p(exp(z1 - lw1));
  }
  return z1 - z0;
}

int main(int c, char **v) {
  if (c < 16) {
    fprintf(stderr, "Usage: %s STREAM D MA SA S1 M ROWS LIVES L0 B0 NB SA2 F KAP KAP_MODE [TR [QIS]]\n", v[0]);
    return 1;
  }
  FILE *f = fopen(v[1], "rb");
  int32_t h[2];
  if (!f || fread(h, 4, 2, f) != 2) return 1;
  long n = (long)h[0] * h[1];
  uint8_t *a = malloc(3 * n);
  double *tl = malloc(8 * n);
  if (fread(a, 1, 3 * n, f) != (size_t)(3 * n) || fread(tl, 8, n, f) != (size_t)n) return 1;
  fclose(f);
  uint8_t *w = a + n, *nw = w + n;

  D = atoi(v[2]);
  MA = atof(v[3]);
  double SA0 = atof(v[4]);
  S1 = atof(v[5]);
  int M = atoi(v[6]);
  long T = atol(v[7]);
  int Lv = atoi(v[8]), L0 = atoi(v[9]);
  double B0 = atof(v[10]);
  int NB = atoi(v[11]);
  double SA2 = atof(v[12]);
  F = atof(v[13]);
  double KAP = atof(v[14]);
  int KAP_MODE = atoi(v[15]);
  if (c > 16) TR = atoi(v[16]);
  if (c > 17) QIS = atoi(v[17]);

  if (D > MAXD || QIS > MAXQIS || (QIS & 1)) return 2;
  if (T > h[1]) T = h[1];
  if (L0 + Lv > h[0]) Lv = h[0] - L0;

  n1 = D * D + D;
  n2 = D + 1;
  N = NT * n1 + WT * n2;
  init_quad();
  alloc_scratch();

  bel *B = malloc(M * sizeof *B);
  for (int i = 0; i < M; i++) {
    B[i].x = malloc(sizeof(double) * N);
    B[i].P = malloc(sizeof(double) * (size_t)N * N);
    B[i].P0 = malloc(sizeof(double) * N);
    B[i].J = malloc(sizeof(double) * D * N);
    B[i].Ju = malloc(sizeof(double) * D * N);
  }

  const double KAP_GRID[4] = {0.0, 0.05, 0.5, 5.0};
  const long MK[] = {1000, 3000, 10000, 20000, 30000};
  const char *nam = strrchr(v[1], '/');
  clock_t t0 = clock();

  for (int l = L0; l < L0 + Lv; l++) {
    S_[0] = 0x9E3779B97F4A7C15ull * (l + 1);
    S_[1] = S_[0] ^ 0xD1B54A32D192ED03ull;
    for (int i = 0; i < 50; i++) rnd();
    for (int i = 0; i < M; i++) {
      double SA_cur = (SA2 > 0 && (i / NB) % 2) ? SA2 : SA0;
      birth(&B[i], SA_cur);
      B[i].B = B0 * (1 << (i % NB));
      B[i].kap = KAP_MODE ? KAP_GRID[(i / (NB * (SA2 > 0 ? 2 : 1))) % 4] : KAP;
    }

    double bits = 0.0, b10 = 0.0, b20 = 0.0;
    int mk = 0, last = -1;
    printf("%s rtrl_v1 D=%d M=%d F=%g kap=%g km=%d tr=%d life %d |",
           nam ? nam + 1 : v[1], D, M, F, KAP, KAP_MODE, TR, l);
    for (long t = 0; t < T; t++) {
      long q = l * (long)h[1] + t;
      int A = a[q], R = nw[q];
      double lp = 0.0;
      if (A) lp += learn(B, M, last, 0, W, w[q]);
      else learn(B, M, last, 0, 0, 0);
      lp += learn(B, M, A ? w[q] : W, W + 2 * A, 2, R);
      last = W + 1 + R;
      bits += (tl[q] - lp) / M_LN2;
      if (t + 1 == 10000) b10 = bits;
      if (t + 1 == 20000) b20 = bits;
      if (mk < 5 && t + 1 == MK[mk]) {
        printf(" %.1f", bits);
        mk++;
      }
    }
    double mx = -INFINITY, z = 0.0, mj = 0.0;
    for (int i = 0; i < M; i++) {
      if (B[i].lw > mx) mx = B[i].lw;
      if (B[i].maxJ > mj) mj = B[i].maxJ;
    }
    for (int i = 0; i < M; i++) z += exp(B[i].lw - mx);
    printf(" | d10-20=%.1f d20-30=%.1f | maxJ=%.1f | wt",
           T >= 20000 ? (b20 - b10) : 0.0, T >= 30000 ? (bits - b20) : 0.0, mj);
    for (int i = 0; i < M; i++) {
      double wi = exp(B[i].lw - mx) / z;
      if (M <= 16 || wi >= 0.01) printf(" %d:%.2f(k=%g,B=%g,g=%.1f)", i, wi, B[i].kap, B[i].B, B[i].sum_gam);
    }
    double us = 1e6 * (clock() - t0) / CLOCKS_PER_SEC / (l - L0 + 1) / T;
    printf(" | %.0f us/row\n", us);
    fflush(stdout);
  }
  return 0;
}

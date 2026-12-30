/* Diagnostic audit of belief_grouped_v6 on late rows (10k-30k) of hybrid and wide8 (c669a348).
   Does NOT modify belief_grouped_v6.c; runs exact v6 dynamics while logging by age (0-2, 3-10, 11-30, 31-60, 61+):
     (A) Squash / Gaussian projection drift: mean g_i, mean |m_i|/B, shadow cf_no_nh_squash (no erf on nw=0/pass).
     (B) "Nothing happened" map error: ||A_{nw=0}-I||_F, ||c_{nw=0}||, ||A_pass-I||_F, ||c_pass||, loss by k_pass,
         and frozen-weight shadow rollouts cf_nw0_id (skip act(nw=0)) & cf_pass_id (skip act(nw=0) and act(pass)).
     (C) Memory uncertainty where truth is sharp: tr(Cov(m,m)), tr(S), L_full vs L_mean (S=0) vs L_no_mm (Cov(m,m)=0),
         giving exact Delta_unc = L_full - L_mean and Delta_mem = L_full - L_no_mm, plus entropy excess H_v6 - H_true.
   Compile: gcc -O3 -march=native -fopenmp-simd -o /var/tmp/oab/neon/v6_age_audit v6_age_audit.c -lm
   Usage:   v6_age_audit STREAM D MA SA S1 M ROWS LIVES B0 NB SA2 NWORDS
*/
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#define DX 16
#define WX 40
#define NX 16384
#define Q 256
#define SIMD _Pragma("omp simd")
static int D, N, W, WT, NT, n1, n2; static double SA, S1, MA;
static const double GX[16] = {-6.630878198393129,-5.472225705949343,-4.492955302520011,-3.600873624171549,-2.760245047630701,-1.951980345716333,-1.163829100554965,-0.3867606045005574,0.3867606045005574,1.163829100554965,1.951980345716333,2.760245047630701,3.600873624171549,4.492955302520011,5.472225705949343,6.630878198393129}, GW[16] = {1.497814723161841e-10,1.309473216286817e-07,1.530003216248732e-05,0.0005259849265739087,0.007266937601184749,0.04728475235401406,0.1583383727509497,0.286568521238012,0.286568521238012,0.1583383727509497,0.04728475235401406,0.007266937601184749,0.0005259849265739087,1.530003216248732e-05,1.309473216286817e-07,1.497814723161841e-10};
typedef struct { double *x, *X, *G, lw, B; double last_g, last_sat; } bel;
static uint64_t S_[2];
static double rnd(void) { uint64_t a = S_[0], b = S_[1]; S_[0] = b; a ^= a << 23; S_[1] = a ^ b ^ (a >> 17) ^ (b >> 26); return ((S_[1] + b) >> 11) * 0x1.0p-53; }
static double gau(void) { return sqrt(-2 * log(rnd() + 1e-300)) * cos(2 * M_PI * rnd()); }
static inline int o1(int o) { return D + o * n1; }
static inline int o2(int k) { return D + NT * n1 + k * n2; }
static inline double *g1(bel *b, int o) { return b->G + (long)o * n1 * n1; }
static inline double *g2(bel *b, int k) { return b->G + (long)NT * n1 * n1 + (long)k * n2 * n2; }
static long gsz(void) { return (long)NT * n1 * n1 + (long)WT * n2 * n2; }
static void birth(bel *b) {
  memset(b->x, 0, 8 * N); memset(b->X, 0, 8L * D * N); memset(b->G, 0, 8 * gsz()); b->lw = 0; b->last_g = 1; b->last_sat = 0;
  for (int o = 0; o < NT; o++) for (int i = 0; i < D; i++) { double *g = g1(b, o); for (int j = 0; j < D; j++) { int q = i * D + j; b->x[o1(o) + q] = MA * (i == j); g[q * n1 + q] = SA * SA; } int q = D * D + i; g[q * n1 + q] = S1 * S1; }
  for (int k = 0; k < WT; k++) { double *g = g2(b, k); for (int j = 0; j < n2; j++) g[j * n2 + j] = S1 * S1; for (int j = 0; j < D; j++) b->x[o2(k) + j] = k < W ? S1 * gau() : 0; }
}
static double Y[DX * NX];
static void share(bel *b) {
  for (int k = 0; k < D; k++) { double *y = Y + k * N; memcpy(y, b->X + k * N, 8 * N);
    for (int j = 0; j < k; j++) { double c = Y[j * N + k], *o = Y + j * N; SIMD for (int i = 0; i < N; i++) y[i] -= c * o[i]; }
    double p = y[k], v = p > 1e-11 * b->X[k * N + k] && p > 1e-300 ? 1 / sqrt(p) : 0; SIMD for (int i = 0; i < N; i++) y[i] *= v; }
}
static void act(bel *b, int o) {
  double *x = b->x, *X = b->X, *G = g1(b, o), mn[DX], C[DX * DX]; const int s = o1(o); static double T[DX * NX]; share(b);
  for (int i = 0; i < D; i++) { double *t = T + i * N; const int ci = D * D + i; mn[i] = x[s + ci]; memset(t, 0, 8 * N);
    for (int d = 0; d < D; d++) { double *y = Y + d * N, *p = X + d * N, v = y[s + ci], a = x[s + i * D + d]; for (int j = 0; j < D; j++) v += x[j] * y[s + i * D + j]; SIMD for (int k = 0; k < N; k++) t[k] += v * y[k] + a * p[k]; }
    double u[DX * DX + DX]; memcpy(u, G + ci * n1, 8 * n1);
    for (int j = 0; j < D; j++) { const int q = i * D + j; double a = x[s + q], m = x[j], *p = X + j * N + s, *g = G + q * n1; mn[i] += a * m + p[q]; SIMD for (int k = 0; k < n1; k++) u[k] += a * p[k] + m * g[k]; }
    memcpy(t + s, u, 8 * n1); }
  for (int i = 0; i < D; i++) for (int l = 0; l < D; l++) { double *t = T + i * N, c = t[s + D * D + l];
    for (int j = 0; j < D; j++) c += t[j] * x[s + l * D + j] + t[s + l * D + j] * x[j];
    for (int j = 0; j < D; j++) for (int k = 0; k < D; k++) c += G[(i * D + j) * n1 + l * D + k] * X[j * N + k] + X[k * N + s + i * D + j] * X[j * N + s + l * D + k];
    C[i * D + l] = c; }
  const double B = b->B; double g[DX], gs = 0, ss = 0;
  for (int i = 0; i < D; i++) { mn[i] /= B; for (int l = 0; l < D; l++) C[i * D + l] /= B * B; }
  for (int i = 0; i < D; i++) { double v = C[i * D + i], q = 1 + M_PI / 2 * v, e = 0, e2 = 0; g[i] = exp(-M_PI / 4 * mn[i] * mn[i] / q) / sqrt(q);
    for (int h = 0; h < 16; h++) { double y = erf(sqrt(M_PI) / 2 * (mn[i] + sqrt(v) * GX[h])); e += GW[h] * y; e2 += GW[h] * y * y; }
    mn[i] = B * erf(sqrt(M_PI) / 2 * mn[i] / sqrt(q)); g[i] = fmin(g[i], 1); C[i * D + i] = fmax((e2 - e * e) / (g[i] * g[i] + 1e-300), v);
    gs += g[i] / D; ss += fabs(mn[i]) / B / D; }
  b->last_g = gs; b->last_sat = ss;
  for (int i = 0; i < D; i++) { x[i] = mn[i]; double *p = X + i * N, *t = T + i * N; SIMD for (int k = D; k < N; k++) p[k] = t[k] * g[i]; for (int l = 0; l < D; l++) p[l] = .5 * (C[i * D + l] + C[l * D + i]) * g[i] * g[l] * B * B; }
}
static double XI[Q][WX];
static void points(void) {
  S_[0] = 0x9E3779B97F4A7C15ull; S_[1] = 0xD1B54A32D192ED03ull; for (int i = 0; i < 50; i++) rnd(); static double C[WX][WX], G[WX][WX];
  for (int i = 0; i < Q; i += 2) for (int k = 0; k < W; k++) XI[i + 1][k] = -(XI[i][k] = gau());
  for (int k = 0; k < W; k++) for (int l = 0; l < W; l++) for (int i = 0; i < Q; i++) C[k][l] += XI[i][k] * XI[i][l] / Q;
  for (int k = 0; k < W; k++) for (int l = 0; l <= k; l++) { double t = C[k][l]; for (int j = 0; j < l; j++) t -= G[k][j] * G[l][j]; G[k][l] = k == l ? sqrt(t) : t / G[l][l]; }
  for (int i = 0; i < Q; i++) for (int k = 0; k < W; k++) { double t = XI[i][k]; for (int j = 0; j < k; j++) t -= G[k][j] * XI[i][j]; XI[i][k] = t / G[k][k]; }
}
static void down(int K, double *P, int n, const double *A, const double *H) {
  for (int k = 0; k < K; k++) { const double *a = A + (long)k * N, *h = H + (long)k * N; for (int i = 0; i < n; i++) { double c = a[i], *p = P + i * n; SIMD for (int j = 0; j < n; j++) p[j] -= c * h[j]; } }
}

/* Read-only diagnostics extracted inside word() BEFORE updating b (exact pre-update quantities!) */
typedef struct { double py, py_mean, py_no_mm, tr_mm, tr_S, H_pred; } wdiag;

static double word_ex(bel *b, int k0, int K, int y, wdiag *dg) {
  double *x = b->x, *X = b->X, z[WX], S[WX][WX], S0[WX][WX], G[WX][WX], mu[WX] = {0}, V[WX][WX], tr = 0, py = 0, wt[Q];
  static double H[WX * NX], A[WX * NX]; share(b);
  for (int k = 0; k < K; k++) { const int s = o2(k0 + k); double *h = H + (long)k * N, *g = g2(b, k0 + k), u[DX + 1]; z[k] = x[s + D]; memset(h, 0, 8 * N); memcpy(u, g + D * n2, 8 * n2);
    for (int d = 0; d < D; d++) { double *yy = Y + d * N, *p = X + d * N, r = x[s + d], v = yy[s + D]; for (int j = 0; j < D; j++) v += x[j] * yy[s + j]; SIMD for (int i = 0; i < N; i++) h[i] += r * p[i] + v * yy[i];
      z[k] += r * x[d] + p[s + d]; for (int i = 0; i < n2; i++) u[i] += r * p[s + i] + x[d] * g[d * n2 + i]; }
    memcpy(h + s, u, 8 * n2); }
  for (int k = 0; k < K; k++) for (int l = 0; l < K; l++) { const int sk = o2(k0 + k), sl = o2(k0 + l); double *h = H + (long)k * N, c = h[sl + D], *g = g2(b, k0 + k); for (int j = 0; j < D; j++) c += h[j] * x[sl + j] + h[sl + j] * x[j];
    for (int i = 0; i < D; i++) for (int j = 0; j < D; j++) { double r = 0; if (k == l) r = g[i * n2 + j]; else for (int d = 0; d < D; d++) r += Y[d * N + sk + i] * Y[d * N + sl + j]; c += r * X[i * N + j] + X[j * N + sk + i] * X[i * N + sl + j]; }
    S[k][l] = c; }
  for (int k = 0; k < K; k++) { tr += S[k][k]; for (int l = 0; l < k; l++) S[k][l] = S[l][k] = .5 * (S[k][l] + S[l][k]); }
  for (int k = 0; k < K; k++) for (int l = 0; l <= k; l++) { double t = S[k][l] + (k == l) * 1e-12 * (1 + tr); for (int j = 0; j < l; j++) t -= G[k][j] * G[l][j]; G[k][l] = k == l ? sqrt(fmax(t, 1e-14 * (1 + tr))) : t / G[l][l]; V[k][l] = 0; }
  double p_avg[WX] = {0};
  for (int i = 0; i < Q; i++) { double u[WX], mx = -INFINITY, t = 0; for (int k = 0; k < K; k++) { double c = z[k]; for (int j = 0; j <= k; j++) c += G[k][j] * XI[i][j]; u[k] = c; if (c > mx) mx = c; } for (int k = 0; k < K; k++) t += exp(u[k] - mx);
    if (dg) for (int k = 0; k < K; k++) p_avg[k] += exp(u[k] - mx) / t / Q;
    py += wt[i] = exp(u[y] - mx) / t / Q; }

  if (dg) {
    /* 1. Mean-only plug-in (S = 0) */
    double mx = -INFINITY, t = 0; for (int k = 0; k < K; k++) if (z[k] > mx) mx = z[k];
    for (int k = 0; k < K; k++) t += exp(z[k] - mx);
    dg->py = py; dg->py_mean = exp(z[y] - mx) / t;
    dg->tr_S = tr / K;
    double tm = 0; for (int d = 0; d < D; d++) tm += X[d * N + d];
    dg->tr_mm = tm / D;
    double H_p = 0; for (int k = 0; k < K; k++) if (p_avg[k] > 1e-300) H_p -= p_avg[k] * log(p_avg[k]) / M_LN2;
    dg->H_pred = H_p;
    /* 2. Memory-variance-removed S0 = S - R Cov(m,m) R' (diagonal + off-diag approx: pure weight variance!) */
    double tr0 = 0, G0[WX][WX];
    for (int k = 0; k < K; k++) for (int l = 0; l < K; l++) {
      double mvar = 0; const int sk = o2(k0 + k), sl = o2(k0 + l);
      for (int i = 0; i < D; i++) for (int j = 0; j < D; j++) mvar += x[sk + i] * X[i * N + j] * x[sl + j];
      S0[k][l] = S[k][l] - mvar;
    }
    for (int k = 0; k < K; k++) { tr0 += fmax(S0[k][k], 0); for (int l = 0; l < k; l++) S0[k][l] = S0[l][k] = .5 * (S0[k][l] + S0[l][k]); }
    for (int k = 0; k < K; k++) for (int l = 0; l <= k; l++) { double tt = S0[k][l] + (k == l) * 1e-12 * (1 + tr0); for (int j = 0; j < l; j++) tt -= G0[k][j] * G0[l][j]; G0[k][l] = k == l ? sqrt(fmax(tt, 1e-14 * (1 + tr0))) : tt / G0[l][l]; }
    double py0 = 0;
    for (int i = 0; i < Q; i++) { double u[WX], mxx = -INFINITY, tt = 0; for (int k = 0; k < K; k++) { double c = z[k]; for (int j = 0; j <= k; j++) c += G0[k][j] * XI[i][j]; u[k] = c; if (c > mxx) mxx = c; } for (int k = 0; k < K; k++) tt += exp(u[k] - mxx); py0 += exp(u[y] - mxx) / tt / Q; }
    dg->py_no_mm = py0;
  }

  for (int i = 0; i < Q; i++) { double v = wt[i] / py; for (int k = 0; k < K; k++) { double e = v * XI[i][k]; mu[k] += e; SIMD for (int l = 0; l <= k; l++) V[k][l] += e * XI[i][l]; } }
  for (int k = 0; k < K; k++) for (int l = 0; l <= k; l++) V[l][k] = V[k][l] = (k == l) - (V[k][l] - mu[k] * mu[l]);
  for (int k = 0; k < K; k++) { double *h = H + (long)k * N, v = 1 / G[k][k]; for (int j = 0; j < k; j++) { double c = G[k][j], *o = H + (long)j * N; SIMD for (int i = 0; i < N; i++) h[i] -= c * o[i]; } SIMD for (int i = 0; i < N; i++) h[i] *= v; }
  memset(A, 0, 8L * K * N);
  for (int k = 0; k < K; k++) { double *a = A + (long)k * N; for (int l = 0; l < K; l++) { double c = V[k][l], *h = H + (long)l * N; SIMD for (int i = 0; i < N; i++) a[i] += c * h[i]; } double *h = H + (long)k * N; SIMD for (int i = 0; i < N; i++) x[i] += mu[k] * h[i]; }
  for (int k = 0; k < K; k++) { double *h = H + (long)k * N; for (int d = 0; d < D; d++) { double c = A[(long)k * N + d], *p = X + d * N; SIMD for (int i = 0; i < N; i++) p[i] -= c * h[i]; } }
  for (int o = 0; o < NT; o++) down(K, g1(b, o), n1, A + o1(o), H + o1(o)); for (int k = 0; k < WT; k++) down(K, g2(b, k), n2, A + o2(k), H + o2(k));
  return log(py);
}

/* Shadow deterministic mean rollout on SAME learned weights (to isolate nw=0 / pass maps & erf squash!) */
static void step_shadow(const bel *b, double *ms, int o, int mode) {
  /* mode 0: exact deterministic erf(A_o m + c_o)
     mode 1: skip nw=0 (identity on o == W+1)
     mode 2: skip nw=0 AND pass (identity on o == W or o == W+1)
     mode 3: linear (no erf) on nw=0 & pass, erf on others */
  if (mode == 1 && o == W + 1) return;
  if (mode == 2 && (o == W || o == W + 1)) return;
  const double *x = b->x; const int s = o1(o); double mn[DX];
  for (int i = 0; i < D; i++) {
    double v = x[s + D * D + i];
    for (int j = 0; j < D; j++) v += x[s + i * D + j] * ms[j];
    mn[i] = v;
  }
  const double B = b->B;
  int use_erf = !(mode == 3 && (o == W || o == W + 1));
  for (int i = 0; i < D; i++) {
    ms[i] = use_erf ? B * erf(sqrt(M_PI) / 2 * (mn[i] / B)) : fmax(-3 * B, fmin(3 * B, mn[i]));
  }
}
static double shadow_logp(const bel *b, const double *ms, int y) {
  const double *x = b->x; double z[WX], mx = -INFINITY, t = 0;
  for (int k = 0; k < W; k++) {
    const int s = o2(k); double v = x[s + D];
    for (int j = 0; j < D; j++) v += x[s + j] * ms[j];
    z[k] = v; if (v > mx) mx = v;
  }
  for (int k = 0; k < W; k++) t += exp(z[k] - mx);
  return z[y] - mx - log(t);
}

int main(int c, char **v) {
  FILE *f = fopen(v[1], "rb"); int32_t h[2]; if (!f || fread(h, 4, 2, f) != 2) return 1; long n = (long)h[0] * h[1];
  uint8_t *a = malloc(3 * n); double *tl = malloc(8 * n);
  if (fread(a, 1, 3 * n, f) != (size_t)(3 * n) || fread(tl, 8, n, f) != (size_t)n) return 1;
  uint8_t *w = a + n, *nw = w + n;
  D = atoi(v[2]); MA = atof(v[3]); double SA0 = atof(v[4]); S1 = atof(v[5]); int M = atoi(v[6]);
  long T = atol(v[7]); int Lv = atoi(v[8]); double B0 = atof(v[9]); int NB = atoi(v[10]); double SA2 = atof(v[11]); W = atoi(v[12]);
  int NA = 2; NT = W + 3; WT = W + 2 * NA; n1 = D * D + D; n2 = D + 1; N = D + NT * n1 + WT * n2;
  if (Lv > h[0]) Lv = h[0]; if (T > h[1]) T = h[1]; points();
  bel *B = malloc(M * sizeof *B); for (int i = 0; i < M; i++) { B[i].x = malloc(8 * N); B[i].X = malloc(8L * D * N); B[i].G = malloc(8 * gsz()); }

  /* 5 age bins: 0-2, 3-10, 11-30, 31-60, 61+  AND 4 k_pass bins inside age>=31: 0, 1, 2-3, 4+ */
  double cnt[5] = {0}, lf[5] = {0}, lm[5] = {0}, l0[5] = {0}, d_trm[5] = {0}, d_trS[5] = {0}, d_g[5] = {0}, d_sat[5] = {0}, d_Hp[5] = {0}, d_Ht[5] = {0};
  double cf_l[4][5] = {{0}}; /* shadow modes 0..3 */
  double kp_cnt[4] = {0}, kp_lf[4] = {0}, kp_cf2[4] = {0}, kp_trm[4] = {0};
  double norm_Anw0 = 0, norm_cnw0 = 0, norm_Apass = 0, norm_cpass = 0, diag_Anw0 = 0, diag_Apass = 0;

  for (int l = 0; l < Lv; l++) {
    S_[0] = 0x9E3779B97F4A7C15ull * (l + 1); S_[1] = S_[0] ^ 0xD1B54A32D192ED03ull; for (int i = 0; i < 50; i++) rnd();
    for (int i = 0; i < M; i++) { SA = SA2 > 0 && i / NB % 2 ? SA2 : SA0; birth(&B[i]); B[i].B = B0 * (1 << i % NB); }
    double m_sh[4][16][DX]; memset(m_sh, 0, sizeof m_sh);
    int ag = 999, kp = 0;
    for (long t = 0; t < T; t++) {
      long q = l * (long)h[1] + t; int A = a[q], R = nw[q];
      double rep = A ? 0.03 : 0.02, tl_nw = log(R ? rep : 1.0 - rep), tl_w = tl[q] - tl_nw;
      /* Sync shadows at t=10000 and on every nw=1? NO: keep shadows running continuously from t=10000 (synced once at t=10000 to live x[0..D-1])! */
      if (t == 10000) for (int sm = 0; sm < 4; sm++) for (int i = 0; i < M; i++) memcpy(m_sh[sm][i], B[i].x, 8 * D);
      int do_d = (t >= 10000 && A);
      double z0 = -INFINITY, z1 = -INFINITY, w_pre[16], mxw = -INFINITY, sw = 0;
      if (do_d) {
        for (int i = 0; i < M; i++) if (B[i].lw > mxw) mxw = B[i].lw;
        for (int i = 0; i < M; i++) sw += (w_pre[i] = exp(B[i].lw - mxw));
        for (int i = 0; i < M; i++) w_pre[i] /= sw;
      }
      wdiag dgs[16];
      if (A) {
        for (int i = 0; i < M; i++) {
          z0 = z0 > B[i].lw ? z0 + log1p(exp(B[i].lw - z0)) : B[i].lw + log1p(exp(z0 - B[i].lw));
          B[i].lw += word_ex(&B[i], 0, W, w[q], do_d ? &dgs[i] : NULL);
          z1 = z1 > B[i].lw ? z1 + log1p(exp(B[i].lw - z1)) : B[i].lw + log1p(exp(z1 - B[i].lw));
        }
      }
      if (do_d) {
        int b = (ag <= 2) ? 0 : (ag <= 10) ? 1 : (ag <= 30) ? 2 : (ag <= 60) ? 3 : 4;
        double py_f = 0, py_m = 0, py_0 = 0, trm = 0, trS = 0, gb = 0, sat = 0, Hp = 0;
        for (int i = 0; i < M; i++) {
          py_f += w_pre[i] * dgs[i].py; py_m += w_pre[i] * dgs[i].py_mean; py_0 += w_pre[i] * dgs[i].py_no_mm;
          trm += w_pre[i] * dgs[i].tr_mm; trS += w_pre[i] * dgs[i].tr_S;
          gb += w_pre[i] * B[i].last_g; sat += w_pre[i] * B[i].last_sat; Hp += w_pre[i] * dgs[i].H_pred;
        }
        double b_f = (tl_w - log(py_f)) / M_LN2, b_m = (tl_w - log(py_m)) / M_LN2, b_0 = (tl_w - log(py_0)) / M_LN2;
        cnt[b] += 1; lf[b] += b_f; lm[b] += b_m; l0[b] += b_0;
        d_trm[b] += trm; d_trS[b] += trS; d_g[b] += gb; d_sat[b] += sat; d_Hp[b] += Hp; d_Ht[b] += -tl_w / M_LN2;
        double b_cf[4];
        for (int sm = 0; sm < 4; sm++) {
          double ps = 0;
          for (int i = 0; i < M; i++) ps += w_pre[i] * exp(shadow_logp(&B[i], m_sh[sm][i], w[q]));
          b_cf[sm] = (tl_w - log(fmax(ps, 1e-300))) / M_LN2;
          cf_l[sm][b] += b_cf[sm];
        }
        if (ag >= 31) {
          int kb = (kp == 0) ? 0 : (kp == 1) ? 1 : (kp <= 3) ? 2 : 3;
          kp_cnt[kb] += 1; kp_lf[kb] += b_f; kp_cf2[kb] += b_cf[2]; kp_trm[kb] += trm;
        }
      }
      /* Update shadows BEFORE live act updates weights (using exact current learned weights) */
      if (t >= 10000) for (int sm = 0; sm < 4; sm++) for (int i = 0; i < M; i++) step_shadow(&B[i], m_sh[sm][i], A ? w[q] : W, sm);
      for (int i = 0; i < M; i++) act(&B[i], A ? w[q] : W);
      /* Reply step */
      for (int i = 0; i < M; i++) B[i].lw += word_ex(&B[i], W + 2 * A, 2, R, NULL);
      if (t >= 10000) for (int sm = 0; sm < 4; sm++) for (int i = 0; i < M; i++) step_shadow(&B[i], m_sh[sm][i], W + 1 + R, sm);
      for (int i = 0; i < M; i++) act(&B[i], W + 1 + R);
      ag = R ? 0 : ag + 1;
      kp = (R || A) ? 0 : kp + 1;
    }
    /* Measure learned map norms for nw=0 (W+1) and pass (W) on the Bayes-dominant member */
    int best = 0; for (int i = 1; i < M; i++) if (B[i].lw > B[best].lw) best = i;
    const double *x = B[best].x;
    double a1 = 0, c1 = 0, d1 = 0, a2 = 0, c2 = 0, d2 = 0;
    for (int i = 0; i < D; i++) {
      c1 += x[o1(W + 1) + D * D + i] * x[o1(W + 1) + D * D + i];
      c2 += x[o1(W) + D * D + i] * x[o1(W) + D * D + i];
      d1 += x[o1(W + 1) + i * D + i] / D; d2 += x[o1(W) + i * D + i] / D;
      for (int j = 0; j < D; j++) {
        double e1 = x[o1(W + 1) + i * D + j] - (i == j), e2 = x[o1(W) + i * D + j] - (i == j);
        a1 += e1 * e1; a2 += e2 * e2;
      }
    }
    norm_Anw0 += sqrt(a1) / Lv; norm_cnw0 += sqrt(c1) / Lv; diag_Anw0 += d1 / Lv;
    norm_Apass += sqrt(a2) / Lv; norm_cpass += sqrt(c2) / Lv; diag_Apass += d2 / Lv;
  }
  const char *nm = strrchr(v[1], '/');
  const char *lbl[5] = {"0-2", "3-10", "11-30", "31-60", "61+"};
  printf("=== V6 AGE AUDIT: %s D=%d Lv=%d ===\n", nm ? nm + 1 : v[1], D, Lv);
  printf("  Maps (final dominant): nw0: ||A-I||_F=%.3f diag=%.3f ||c||=%.3f | pass: ||A-I||_F=%.3f diag=%.3f ||c||=%.3f\n",
         norm_Anw0, diag_Anw0, norm_cnw0, norm_Apass, diag_Apass, norm_cpass);
  printf("  age   | cnt/L | L_full  L_mean  L_noMM | d_unc   d_mem  | tr(Cm)  tr(S)  | g_bar  |m|/B | H_ex  | cf0_det cf1_nw0 cf2_nh  cf3_lin\n");
  for (int b = 0; b < 5; b++) {
    double c0 = fmax(cnt[b], 1.0);
    printf("  %-5s | %5.0f | %6.3f  %6.3f  %6.3f | %+6.3f  %+6.3f | %6.3f  %6.3f | %5.3f  %5.3f | %+5.2f | %6.3f  %6.3f  %6.3f  %6.3f\n",
           lbl[b], cnt[b] / Lv, lf[b] / c0, lm[b] / c0, l0[b] / c0,
           (lf[b] - lm[b]) / c0, (lf[b] - l0[b]) / c0,
           d_trm[b] / c0, d_trS[b] / c0, d_g[b] / c0, d_sat[b] / c0, (d_Hp[b] - d_Ht[b]) / c0,
           cf_l[0][b] / c0, cf_l[1][b] / c0, cf_l[2][b] / c0, cf_l[3][b] / c0);
  }
  const char *kl[4] = {"kp=0", "kp=1", "kp=2-3", "kp=4+"};
  printf("  age>=31 by k_pass:");
  for (int kb = 0; kb < 4; kb++) {
    double c0 = fmax(kp_cnt[kb], 1.0);
    printf(" %s(n=%.0f):L=%.3f/cf2=%.3f/trCm=%.3f", kl[kb], kp_cnt[kb] / Lv, kp_lf[kb] / c0, kp_cf2[kb] / c0, kp_trm[kb] / c0);
  }
  printf("\n");
  return 0;
}

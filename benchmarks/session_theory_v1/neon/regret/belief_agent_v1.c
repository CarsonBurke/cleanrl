/* First acting agent on the joint belief over memory and weights (belief_points_v9.c, unchanged).
State: f = the belief's own chances of what taking would show (W numbers). No names, no basis: another labelling of the memory
gives the same f. In a hidden chain f is linear in the chances of the hidden contents, so its mean landing under each act is
linear in f. Both learnt from lived rows only:
  landing   E f' = M_a f, least squares over the lived rows of act a, born as "nothing moves" with the weight of one row;
  worth     h = w.f, average pay g, for what the agent would do TODAY on every lived row (380), born 0, weight of one row.
Take when price < pay forecast + (M_1 f - M_0 f).w. No bonus, no noise, nothing drawn. The prices are those lived; their law is not told.
Loss: against the best agent told body and hidden content (as 384-406). MODE belief|told: whose f. LOOK 1|0: worth or pay only.
Limit: h linear in f prices knowing only where knowing changes what taking can show.
Two births count as one row each; that is a choice.
gcc -O3 -march=native -ffast-math -fno-finite-math-only -fopenmp-simd -o belief_agent_v1 belief_agent_v1.c -lm
belief_agent_v1 MODE LOOK SEED ROWS LIVES L0 D Q [swap] */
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
#define W 9                                                  /* words; -DW=12 for another alphabet */
#endif
#define NT (W + 3)
#define WT (W + 4)
#define NN 1024
#define NS 128
#define QX 2048
#define SIMD _Pragma("omp simd")
static int D, N, n1, n2, Q; static double SA, S1, MA, F;
typedef struct { double *x, *P, lw, B; } bel;
static uint64_t S_[2];
static double rnd(void) { uint64_t a = S_[0], b = S_[1]; S_[0] = b; a ^= a << 23; S_[1] = a ^ b ^ (a >> 17) ^ (b >> 26); return ((S_[1] + b) >> 11) * 0x1.0p-53; }
static double gau(void) { return sqrt(-2 * log(rnd() + 1e-300)) * cos(2 * M_PI * rnd()); }
static inline int o1(int o) { return D + o * n1; }
static inline int o2(int k) { return D + NT * n1 + k * n2; }
static void birth(bel *b) {
  memset(b->x, 0, 8 * N); memset(b->P, 0, 8L * N * N); b->lw = 0; const double e = sqrt(F), v = 1 - F;
  for (int k = 0; k < WT; k++) for (int j = 0; j < n2; j++) { int q = o2(k) + j; b->P[q * N + q] = v * S1 * S1; b->x[q] = F > 0 ? e * S1 * gau() : k < W && j < D ? S1 * gau() : 0; }
  for (int o = 0; o < NT; o++) for (int j = 0; j < n1; j++) { int q = o1(o) + j; double s = j < D * D ? SA : S1; b->P[q * N + q] = v * s * s; b->x[q] = (j < D * D && j / D == j % D ? MA : 0) + e * s * gau(); }
}
static float XI[NS][QX]; static double XD[NS][QX]; static void rot(double *R, int K); static double RO[QX][W * W], RO2[QX][4];
static void points(int n) {                                   /* n = most coordinates ever used; the first k rows serve k */
  S_[0] = 0xA0761D6478BD642Full; S_[1] = 0xE7037ED1A0B428DBull; for (int i = 0; i < 50; i++) rnd(); static double X[NS][QX];
  for (int k = 0; k < n; k++) { for (int i = 0; i < Q; i += 2) X[k][i + 1] = -(X[k][i] = gau());
    for (int r = 0; r < 2; r++) for (int j = 0; j < k; j++) { double c = 0; for (int i = 0; i < Q; i++) c += X[k][i] * X[j][i]; c /= Q; for (int i = 0; i < Q; i++) X[k][i] -= c * X[j][i]; }
    double c = 0; for (int i = 0; i < Q; i++) c += X[k][i] * X[k][i]; c = sqrt(Q / c); for (int i = 0; i < Q; i++) XI[k][i] = XD[k][i] = X[k][i] *= c; }
  for (int i = 0; i < Q; i++) { rot(RO[i], W); rot(RO2[i], 2); }
}
#define KX W
#define EX (2 * KX)
static void rot(double *R, int K) { for (int k = 0; k < K; k++) { for (int j = 0; j < K; j++) R[k * K + j] = gau(); for (int r = 0; r < 2; r++) for (int l = 0; l < k; l++) { double c = 0; for (int j = 0; j < K; j++) c += R[k * K + j] * R[l * K + j]; for (int j = 0; j < K; j++) R[k * K + j] -= c * R[l * K + j]; }
    double c = 0; for (int j = 0; j < K; j++) c += R[k * K + j] * R[k * K + j]; c = 1 / sqrt(c); for (int j = 0; j < K; j++) R[k * K + j] *= c; } }
/* symbol o acts (o < 0: none, memory stays), then the report y among readout rows k0 .. k0+K-1 (K = 0: nothing is reported) */
static double PR[W];
static double step(bel *b, int o, int k0, int K, int y) {
  double *x = b->x, *P = b->P; int s[NS], n = 0; const int d1 = D + n1, d2 = K * n2; static double Y[NS * NN], A[NS * NN], V[NS * NS], U[NS][QX], mp[16][QX];
  for (int i = 0; i < D; i++) s[n++] = i; for (int j = 0; j < n1; j++) s[n++] = o1(o < 0 ? 0 : o) + j; for (int k = 0; k < K; k++) for (int j = 0; j < n2; j++) s[n++] = o2(k0 + k) + j;
  static double Lc[NS][NS];
  for (int k = 0; k < n; k++) { double *yy = Y + k * N; memcpy(yy, P + s[k] * N, 8 * N);
    for (int j = 0; j < k; j++) { double c = Y[j * N + s[k]], *q = Y + j * N; if (c != 0) SIMD for (int i = 0; i < N; i++) yy[i] -= c * q[i]; }
    double p = yy[s[k]], v = p > 1e-11 * P[s[k] * N + s[k]] && p > 1e-300 ? 1 / sqrt(p) : 0; SIMD for (int i = 0; i < N; i++) yy[i] *= v; }
  for (int k = 0; k < n; k++) for (int j = 0; j <= k; j++) Lc[k][j] = Y[j * N + s[k]];
  for (int k = 0; k < n; k++) { double *u = U[k]; for (int i = 0; i < Q; i++) u[i] = x[s[k]]; for (int j = 0; j <= k && j < d1; j++) { double c = Lc[k][j], *q = XD[j]; if (c != 0) SIMD for (int i = 0; i < Q; i++) u[i] += c * q[i]; } }
  const double hh = sqrt(M_PI) / 2 / b->B;
  for (int i = 0; i < D; i++) for (int q = 0; q < Q; q++) { double t = o < 0 ? U[i][q] : U[D + D * D + i][q]; if (o >= 0) { for (int j = 0; j < D; j++) t += U[D + i * D + j][q] * U[j][q]; t = b->B * erf(hh * t); } mp[i][q] = t; }
  double mu[NS] = {0}, mm[16] = {0}, C[16][NS] = {{0}}, CM[16][16] = {{0}}, lpy = 0; memset(V, 0, 8L * n * n);   /* V: second moments first, then I - covariance */
  if (!K) for (int q = 0; q < Q; q++) for (int i = 0; i < D; i++) { mm[i] += mp[i][q] / Q; for (int k = 0; k < d1; k++) C[i][k] += mp[i][q] * XD[k][q] / Q; for (int l = 0; l < D; l++) CM[i][l] += mp[i][q] * mp[l][q] / Q; }
  else {
    static double G[QX][NS * KX], lw[QX][EX]; const double sc = sqrt(K); double mx = -INFINITY;
    for (int q = 0; q < Q; q++) {                              /* U_q: how the K scores read the d2 whitened readout numbers */
      double T[KX][NS], S[KX][KX], zb[KX], *g = G[q], R1[17]; for (int j = 0; j < D; j++) R1[j] = mp[j][q]; R1[D] = 1;
      for (int k = 0; k < K; k++) { zb[k] = 0; for (int a = 0; a < d2; a++) T[k][a] = 0; for (int j = 0; j < n2; j++) { int r = d1 + k * n2 + j; zb[k] += R1[j] * U[r][q]; for (int a = 0; a <= k * n2 + j; a++) T[k][a] += R1[j] * Lc[r][d1 + a]; } }
      for (int k = 0; k < K; k++) for (int l = 0; l <= k; l++) { double c = 0; for (int a = 0; a < (l + 1) * n2; a++) c += T[k][a] * T[l][a]; S[k][l] = c; }
      for (int k = 0; k < K; k++) { double dg = S[k][k]; for (int l = 0; l <= k; l++) { double t = S[k][l]; for (int j = 0; j < l; j++) t -= S[k][j] * S[l][j]; S[k][l] = k == l ? (t > 1e-13 * dg && t > 1e-300 ? sqrt(t) : 0) : S[l][l] > 0 ? t / S[l][l] : 0; }
        for (int a = 0; a < d2; a++) { double t = T[k][a]; for (int j = 0; j < k; j++) t -= S[k][j] * g[a * K + j]; g[a * K + k] = S[k][k] > 0 ? t / S[k][k] : 0; } }
      const double *ro = K == KX ? RO[q] : RO2[q];
      double z[KX][EX], m[EX], t[EX] = {0}; const int E = 2 * K;
      for (int k = 0; k < K; k++) for (int e = 0; e < K; e++) { double c = 0; for (int j = 0; j <= k; j++) c += S[k][j] * ro[e * K + j]; z[k][2 * e] = zb[k] + sc * c; z[k][2 * e + 1] = zb[k] - sc * c; }
      for (int e = 0; e < E; e++) m[e] = z[0][e]; for (int k = 1; k < K; k++) SIMD for (int e = 0; e < E; e++) m[e] = m[e] > z[k][e] ? m[e] : z[k][e];
      for (int k = 0; k < K; k++) SIMD for (int e = 0; e < E; e++) t[e] += exp(z[k][e] - m[e]);
      if (y < 0) { for (int k = 0; k < K; k++) { double c = 0; SIMD for (int e = 0; e < E; e++) c += exp(z[k][e] - m[e]) / t[e]; PR[k] += c / (Q * E); } continue; }
      SIMD for (int e = 0; e < E; e++) lw[q][e] = z[y][e] - m[e] - log(t[e]);
      for (int e = 0; e < E; e++) if (lw[q][e] > mx) mx = lw[q][e]; }
    if (y < 0) return 0;
    double tot = 0; for (int q = 0; q < Q; q++) for (int e = 0; e < 2 * K; e++) tot += lw[q][e] = exp(lw[q][e] - mx); lpy = mx + log(tot / (Q * 2 * K));
    for (int q = 0; q < Q; q++) { const double *ro = K == KX ? RO[q] : RO2[q], *g = G[q]; double w0 = 0, e1[KX] = {0}, E2[KX][KX] = {{0}}, xi[NS];
      for (int e = 0; e < 2 * K; e++) { double w = lw[q][e] / tot, sg = e & 1 ? -sc : sc; const double *r = ro + (e >> 1) * K; w0 += w; for (int j = 0; j < K; j++) { e1[j] += w * sg * r[j]; for (int l = 0; l < K; l++) E2[j][l] += w * K * r[j] * r[l]; } }
      for (int j = 0; j < K; j++) E2[j][j] -= w0;               /* E[eps eps'] - I, zero on average over reports */
      for (int k = 0; k < d1; k++) xi[k] = XD[k][q]; double ue[NS], GE[NS * KX]; for (int a = 0; a < d2; a++) { double c = 0; for (int j = 0; j < K; j++) c += g[a * K + j] * e1[j]; ue[a] = c; for (int l = 0; l < K; l++) { double t = 0; for (int j = 0; j < K; j++) t += g[a * K + j] * E2[j][l]; GE[a * K + l] = t; } }
      for (int k = 0; k < d1; k++) { double c = w0 * xi[k]; mu[k] += c; for (int l = 0; l <= k; l++) V[k * n + l] += c * xi[l]; }
      for (int a = 0; a < d2; a++) { mu[d1 + a] += ue[a]; double *vv = V + (d1 + a) * n; for (int k = 0; k < d1; k++) vv[k] += ue[a] * xi[k]; for (int c = 0; c <= a; c++) { double t = 0; for (int l = 0; l < K; l++) t += GE[a * K + l] * g[c * K + l]; vv[d1 + c] += t; } }
      for (int i = 0; i < D; i++) { double c = mp[i][q]; mm[i] += w0 * c; for (int k = 0; k < d1; k++) C[i][k] += w0 * c * xi[k]; for (int a = 0; a < d2; a++) C[i][d1 + a] += c * ue[a]; for (int l = 0; l < D; l++) CM[i][l] += w0 * c * mp[l][q]; } }
    for (int a = d1; a < n; a++) V[a * n + a] += 1;
    for (int k = 0; k < n; k++) for (int l = 0; l <= k; l++) V[l * n + k] = V[k * n + l] = (k == l) - (V[k * n + l] - mu[k] * mu[l]); }
  for (int i = 0; i < D; i++) { for (int k = 0; k < n; k++) C[i][k] -= mm[i] * mu[k]; for (int l = 0; l < D; l++) CM[i][l] -= mm[i] * mm[l]; }
  if (K) { memset(A, 0, 8L * n * N); for (int k = 0; k < n; k++) { double *a = A + k * N; for (int l = 0; l < n; l++) { double c = V[k * n + l], *q = Y + l * N; SIMD for (int i = 0; i < N; i++) a[i] += c * q[i]; } double c = mu[k], *q = Y + k * N; SIMD for (int i = 0; i < N; i++) x[i] += c * q[i]; }
    for (int i = D; i < N; i++) { double *p = P + i * N; for (int k = 0; k < n; k++) { double c = A[k * N + i], *q = Y + k * N; if (c != 0) SIMD for (int j = D; j < N; j++) p[j] -= c * q[j]; } } }
  for (int i = 0; i < D; i++) { double *p = P + i * N; memset(p, 0, 8 * N); for (int k = 0; k < n; k++) { double c = C[i][k], *q = Y + k * N; SIMD for (int j = D; j < N; j++) p[j] += c * q[j]; } for (int j = D; j < N; j++) P[j * N + i] = p[j]; x[i] = mm[i]; }
  for (int i = 0; i < D; i++) for (int l = 0; l < D; l++) P[i * N + l] = CM[i][l];
  return lpy;
}
static double learn(bel *B, int M, int o, int k0, int K, int y) {
  double z0 = -INFINITY, z1 = -INFINITY;
  for (int i = 0; i < M; i++) { z0 = z0 > B[i].lw ? z0 + log1p(exp(B[i].lw - z0)) : B[i].lw + log1p(exp(z0 - B[i].lw)); B[i].lw += step(&B[i], o, k0, K, y); z1 = z1 > B[i].lw ? z1 + log1p(exp(B[i].lw - z1)) : B[i].lw + log1p(exp(z1 - B[i].lw)); }
  return z1 - z0;
}
static const double QH = .3, SHOW = .3, REP[2] = {.02, .03}, VAL[3] = {0, 1, 1 / .3}; static int SW[3]; static double TR[3][W];
static double cut(double d) { return d < 0 ? 0 : d > 1 ? 1 : d; }
static void best(double *ds) {
  double h[3] = {0}, b[3] = {QH, 1, 0};
  for (int it = 0; it < 400000; it++) { double v[3];
    for (int i = 0; i < 3; i++) { double q0 = (1 - REP[0]) * h[i] + REP[0] * h[SW[i]], st = i ? h[i] : (1 - SHOW) * h[0] + SHOW * (QH * h[1] + (1 - QH) * h[2]);
      double sr = i ? h[SW[i]] : (1 - SHOW) * h[SW[0]] + SHOW * (QH * h[SW[1]] + (1 - QH) * h[SW[2]]), d = .1 + .8 * b[i] + (1 - REP[1]) * st + REP[1] * sr - q0;
      ds[i] = d; v[i] = q0 + (d <= 0 ? 0 : d >= 1 ? d - .5 : .5 * d * d); }
    double v0 = v[0]; for (int i = 0; i < 3; i++) h[i] = .5 * h[i] + .5 * (v[i] - v0); }
}
static void solve(int n, int m, double *A, double *B) {       /* B <- A^-1 B, partial pivoting */
  for (int c = 0; c < n; c++) { int p = c; for (int i = c + 1; i < n; i++) if (fabs(A[i * n + c]) > fabs(A[p * n + c])) p = i;
    if (p != c) { for (int j = 0; j < n; j++) { double t = A[c * n + j]; A[c * n + j] = A[p * n + j]; A[p * n + j] = t; } for (int j = 0; j < m; j++) { double t = B[c * m + j]; B[c * m + j] = B[p * m + j]; B[p * m + j] = t; } }
    for (int i = 0; i < n; i++) if (i != c) { double f = A[i * n + c] / A[c * n + c]; if (f == 0) continue; for (int j = c; j < n; j++) A[i * n + j] -= f * A[c * n + j]; for (int j = 0; j < m; j++) B[i * m + j] -= f * B[c * m + j]; } }
  for (int i = 0; i < n; i++) for (int j = 0; j < m; j++) B[i * m + j] /= A[i * n + i];
}
#define ML 200000
static double PC[ML], FR[ML][W], SS[2][W][W], XX[2][W][W], MV[2][W][W], wo[W], gm;
static double payoff(const double *f) { double r = 0; for (int k = 0; k < W; k++) r += VAL[k / 3] * f[k]; return r; }
static double lean(const double *f) { double c = 0; for (int i = 0; i < W; i++) { double t = 0; for (int j = 0; j < W; j++) t += (MV[1][i][j] - MV[0][i][j]) * f[j]; c += wo[i] * t; } return payoff(f) + c; }
static void worth(long t) {
  for (int a = 0; a < 2; a++) { double A[W * W], B[W * W]; for (int i = 0; i < W * W; i++) { A[i] = (&SS[a][0][0])[i] + (i % (W + 1) == 0); B[i] = (&XX[a][0][0])[i] + (i % (W + 1) == 0); } solve(W, W, A, B); for (int i = 0; i < W; i++) for (int j = 0; j < W; j++) MV[a][j][i] = B[i * W + j]; }
  enum { V = W + 1 }; double A[V * V], y[V]; memset(A, 0, sizeof A); memset(y, 0, sizeof y);
  static double DF[W][W], F2[2][W][W]; memset(F2, 0, sizeof F2); memset(DF, 0, sizeof DF);
  for (long q = 0; q < t; q++) { const double *f = FR[q]; double r = payoff(f), d = lean(f) > PC[q], p = d * (r - PC[q]);
    for (int i = 0; i < W; i++) { y[i] += p * f[i]; A[i * V + W] += f[i]; for (int j = 0; j < W; j++) { F2[0][i][j] += (1 - d) * f[i] * f[j]; F2[1][i][j] += d * f[i] * f[j]; } } }
  for (int i = 0; i < W; i++) for (int j = 0; j < W; j++) { double c = F2[0][i][j] + F2[1][i][j] + (i == j); for (int l = 0; l < W; l++) c -= F2[0][i][l] * MV[0][j][l] + F2[1][i][l] * MV[1][j][l]; A[i * V + j] = c; }
  for (int j = 0; j < W; j++) A[W * V + j] = 1;                 /* a constant in h changes nothing */
  solve(V, 1, A, y); memcpy(wo, y, sizeof wo); gm = y[W];
}
int main(int c, char **v) {
  if (c < 9) return 1; const int told = !strcmp(v[1], "told"), look = atoi(v[2]); const long seed = atol(v[3]), T = atol(v[4]); const int L = atoi(v[5]), L0 = atoi(v[6]); D = atoi(v[7]); Q = atoi(v[8]); if (T > ML) return 2;
  if (c > 9 && !strcmp(v[9], "swap")) { SW[1] = 2; SW[2] = 1; } MA = S1 = 1; F = 0; const int M = 8, NB = 4;
  n1 = D * D + D; n2 = D + 1; N = D + NT * n1 + WT * n2; int nm = D + n1 + W * n2; if (N > NN || nm > NS || Q > QX || Q < 4 * (D + n1) || Q % 2 || D > 16) return 2; points(D + n1);
  bel *B = malloc(M * sizeof *B); for (int i = 0; i < M; i++) { B[i].x = malloc(8 * N); B[i].P = malloc(8L * N * N); }
  double ds[3], pb[3] = {QH, 1, 0}; best(ds);
  for (int d = 0; d < 2; d++) for (int y = 0; y < 2; y++) TR[0][(y ? 2 : 0) * 3 + 1 + d] = SHOW * (d ? 1 - QH : QH) * ((y ? .1 : .9) + (d ? 0 : (y ? .8 : -.8)));
  TR[0][0] = 1 - SHOW; for (int s = 1; s < 3; s++) { TR[s][3] = .1 + .8 * pb[s]; TR[s][0] = 1 - TR[s][3]; }
  const long MK[] = {300, 1000, 3000, 10000, 30000, 100000}; clock_t t0 = clock();
  for (int l = L0; l < L0 + L; l++) {
    S_[0] = 0x9E3779B97F4A7C15ull * (l + 1); S_[1] = S_[0] ^ 0xD1B54A32D192ED03ull; for (int i = 0; i < 50; i++) rnd();
    for (int i = 0; i < M; i++) { SA = i / NB % 2 ? .3 : 1; birth(&B[i]); B[i].B = 1 << i % NB; }
    S_[0] = 0x9E3779B97F4A7C15ull * (seed * 100003 + l + 1); S_[1] = S_[0] ^ 0xD1B54A32D192ED03ull; for (int i = 0; i < 50; i++) rnd();
    memset(SS, 0, sizeof SS); memset(XX, 0, sizeof XX); memset(MV, 0, sizeof MV); for (int i = 0; i < W; i++) MV[0][i][i] = MV[1][i][i] = 1; memset(wo, 0, sizeof wo);
    double loss = 0, bits = 0, ld[3] = {0}, ll[3] = {0}, lb[3] = {0}, hp = 0; int s = 0, bit = rnd() < QH, m = 0, last = -1, a = 0; long next = 1;
    printf("%s%s look=%d D=%d seed %ld life %d | loss", v[1], SW[1] ? " swap" : " 384", look, D, seed, l);
    for (long t = 0; t < T; t++) { double *f = FR[t]; PC[t] = 0;
      if (told) memcpy(f, TR[s], 8 * W);
      else { double mx = -INFINITY, z = 0; for (int i = 0; i < M; i++) if (B[i].lw > mx) mx = B[i].lw; for (int k = 0; k < W; k++) f[k] = 0;
        for (int i = 0; i < M; i++) { double g = exp(B[i].lw - mx); z += g; if (g < 1e-9) continue; memset(PR, 0, sizeof PR); step(&B[i], last, 0, W, -1); for (int k = 0; k < W; k++) f[k] += g * PR[k]; } for (int k = 0; k < W; k++) f[k] /= z; }
      if (t) for (int i = 0; i < W; i++) for (int j = 0; j < W; j++) { SS[a][i][j] += FR[t - 1][i] * FR[t - 1][j]; XX[a][i][j] += FR[t - 1][i] * f[j]; }
      if (look && t >= next) { worth(t); next = t + 1 + t / 200; }
      double pi = cut(lean(f)), pr = rnd(), gap = ds[s] - pr; a = pi > pr; PC[t] = pr; double now = a ? (gap < 0 ? -gap : 0) : (gap > 0 ? gap : 0); loss += now;
      if (t >= T / 2) { ld[s] += pi; ll[s] += now; lb[s]++; hp += s == 1 && !a; }
      int w = 0, s2 = s, s0 = s;
      if (a) { int show = s == 0 && rnd() < SHOW, y = rnd() < (bit ? .9 : .1); if (s == 0) { w = (show && y ? 2 : 0) * 3 + (show ? (bit ? 1 : 2) : 0); if (show) s2 = bit ? 1 : 2; } else w = (y ? 1 : 0) * 3; }
      int R = rnd() < REP[a]; if (R) { double u = rnd(); if (SW[1] && s2) { s2 = SW[s2]; bit = !bit; } else { s2 = 0; bit = u < QH; } }
      if (!told) { double tl = log((a ? TR[s0][w] : 1) * (R ? REP[a] : 1 - REP[a])), lp = 0;
        if (a) lp += learn(B, M, last, 0, W, w); else learn(B, M, last, 0, 0, 0);
        lp += learn(B, M, a ? w : W, W + 2 * a, 2, R); last = W + 1 + R; bits += (tl - lp) / M_LN2; }
      s = s2; if (m < 6 && t + 1 == MK[m]) { printf(" %.1f", loss); m++; } }
    printf(" | bits %.0f | later half: threshold (loss) U %.2f (%.1f) H %.2f (%.1f) L %.2f (%.1f), passes at H %.0f of %.0f | best %.2f %.2f %.2f | %.0f us/row\n", bits, ld[0] / lb[0], ll[0], ld[1] / lb[1], ll[1], ld[2] / lb[2], ll[2], hp, lb[1], ds[0], ds[1], ds[2], 1e6 * (clock() - t0) / CLOCKS_PER_SEC / (l - L0 + 1) / T); fflush(stdout); }
  return 0;
}

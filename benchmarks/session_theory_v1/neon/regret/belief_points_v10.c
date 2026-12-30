/* v10: as v9, but a version whose weight falls under CUT (1e-9) of the best one is dropped for good. By 398 (PruneBudget.lean) true
chance of ever dropping the right one is at most CUT per other version, were the weights exact; they are approximate, so it is run.
Last argument CUT; 0 keeps all. Below, text of v9: as v8, but points only where the body is not linear. Given (m, A_o, c_o) the word scores are linear in the readout, so the
readout is integrated exactly; the K scores then get 2K points, +-sqrt(K) along a random frame, per outer point: mean and
covariance exact at each. In v8 512 points over ~35 numbers let one surprising row put its weight on a single point: false
certainty, then NaN (seed 4). The balance is kept. Below, text of v8:
The belief read at finite distance: no derivative of the memory step anywhere.
One Gaussian over memory m and all weights. A symbol o and the report after it touch s = (m, A_o, c_o, the readout rows in
use), n numbers. Q fixed points xi (mean 0, covariance I to rounding, many radii) give s = mean + L xi, L L' = Cov(s). At each
point the memory moves exactly, m' = B erf(sqrt(pi)/2 (A m + c) / B), and the report's chance p is exact. Weights p / sum p
then give mean and covariance of (xi, m'); everything not in s follows by its regression on s, exact for a Gaussian. The
belief is made Gaussian again only here, after the report. Averaged over its own forecast a report moves no mean and
(remaining variance + variance of the new mean) = old variance, exactly, for every old coordinate. A wide belief is read far
out, a narrow one near its centre, where this becomes the first-order rule; nothing switches.
Why: rules reading only derivatives at the centre can lock while the belief is wide (411, 413, 419). Known limit: one Gaussian
that starts exactly on a symmetric point still loses linearly (412). F = 0: starts as in v6, only the word readouts' means
differ. F > 0: off-centre as in v7, spread split into F between the starts' means and 1-F inside; in v7 that was worse. No guarantee is known for many weights. The reply is learnt like any word (v6).
gcc -O3 -march=native -ffast-math -fno-finite-math-only -fopenmp-simd -o belief_points_v9 belief_points_v9.c -lm
belief_points_v9 STREAM D MA SA S1 M ROWS LIVES L0 B0 NB SA2 F Q   (starts as v3: range B0 2^(i mod NB), map spread SA or SA2) */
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
      SIMD for (int e = 0; e < E; e++) lw[q][e] = z[y][e] - m[e] - log(t[e]);
      for (int e = 0; e < E; e++) if (lw[q][e] > mx) mx = lw[q][e]; }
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
static double CUT = 1e-9; static long steps;
static double learn(bel *B, int M, int o, int k0, int K, int y) {
  double z0 = -INFINITY, z1 = -INFINITY;
  double top = -INFINITY; for (int i = 0; i < M; i++) top = top > B[i].lw ? top : B[i].lw;
  for (int i = 0; i < M; i++) if (B[i].lw < top + log(CUT)) B[i].lw = -INFINITY;
  for (int i = 0; i < M; i++) if (B[i].lw > -INFINITY) { steps++; z0 = z0 > B[i].lw ? z0 + log1p(exp(B[i].lw - z0)) : B[i].lw + log1p(exp(z0 - B[i].lw)); B[i].lw += step(&B[i], o, k0, K, y); z1 = z1 > B[i].lw ? z1 + log1p(exp(B[i].lw - z1)) : B[i].lw + log1p(exp(z1 - B[i].lw)); }
  return z1 - z0;
}
int main(int c, char **v) {
  if (c < 15) return 1; FILE *f = fopen(v[1], "rb"); int32_t h[2]; if (!f || fread(h, 4, 2, f) != 2) return 1; long n = (long)h[0] * h[1]; uint8_t *a = malloc(3 * n); double *tl = malloc(8 * n);
  if (fread(a, 1, 3 * n, f) != (size_t)(3 * n) || fread(tl, 8, n, f) != (size_t)n) return 1; uint8_t *w = a + n, *nw = w + n;
  D = atoi(v[2]); MA = atof(v[3]); double SA0 = atof(v[4]); S1 = atof(v[5]); int M = atoi(v[6]); long T = atol(v[7]); int Lv = atoi(v[8]), L0 = atoi(v[9]); double B0 = atof(v[10]); int NB = atoi(v[11]); double SA2 = atof(v[12]); F = atof(v[13]); Q = atoi(v[14]); if (c > 15) CUT = atof(v[15]);
  n1 = D * D + D; n2 = D + 1; N = D + NT * n1 + WT * n2; int nm = D + n1 + W * n2; if (N > NN || nm > NS || Q > QX || Q < 4 * (D + n1) || Q % 2 || D > 16) return 2; if (T > h[1]) T = h[1]; if (L0 + Lv > h[0]) Lv = h[0] - L0; points(D + n1);
  bel *B = malloc(M * sizeof *B); for (int i = 0; i < M; i++) { B[i].x = malloc(8 * N); B[i].P = malloc(8L * N * N); }
  const long MK[] = {1000, 3000, 10000, 30000}; clock_t t0 = clock(); const char *nam = strrchr(v[1], '/');
  for (int l = L0; l < L0 + Lv; l++) {
    S_[0] = 0x9E3779B97F4A7C15ull * (l + 1); S_[1] = S_[0] ^ 0xD1B54A32D192ED03ull; for (int i = 0; i < 50; i++) rnd();
    for (int i = 0; i < M; i++) { SA = SA2 > 0 && i / NB % 2 ? SA2 : SA0; birth(&B[i]); B[i].B = B0 * (1 << i % NB); } double bits = 0; int m = 0, last = -1;
    printf("%s v10 F=%g D=%d Q=%d life %d |", nam ? nam + 1 : v[1], F, D, Q, l);
    for (long t = 0; t < T; t++) { long q = l * (long)h[1] + t; int A = a[q], R = nw[q]; double lp = 0;
      if (A) lp += learn(B, M, last, 0, W, w[q]); else learn(B, M, last, 0, 0, 0);
      lp += learn(B, M, A ? w[q] : W, W + 2 * A, 2, R); last = W + 1 + R; bits += (tl[q] - lp) / M_LN2;
      if (m < 4 && t + 1 == MK[m]) { printf(" %.1f", bits); m++; } }
    double mx = -INFINITY, z = 0; for (int i = 0; i < M; i++) if (B[i].lw > mx) mx = B[i].lw; for (int i = 0; i < M; i++) z += exp(B[i].lw - mx); printf(" | weight"); for (int i = 0; i < M; i++) printf(" %.2f", exp(B[i].lw - mx) / z); printf(" | versions carried %.2f | %.0f us/row\n", steps / 2.0 / T / (l - L0 + 1), 1e6 * (clock() - t0) / CLOCKS_PER_SEC / (l - L0 + 1) / T); fflush(stdout);
  }
  return 0;
}

/* The belief read at finite distance: no derivative of the memory step anywhere.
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
gcc -O3 -march=native -fopenmp-simd -o belief_points_v8 belief_points_v8.c -lm
belief_points_v8 STREAM D MA SA S1 M ROWS LIVES L0 B0 NB SA2 F Q   (starts as v3: range B0 2^(i mod NB), map spread SA or SA2) */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#define W 9
#define NT 12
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
static float XI[NS][QX];
static void points(int n) {                                   /* n = most coordinates ever used; the first k rows serve k */
  S_[0] = 0xA0761D6478BD642Full; S_[1] = 0xE7037ED1A0B428DBull; for (int i = 0; i < 50; i++) rnd(); static double X[NS][QX];
  for (int k = 0; k < n; k++) { for (int i = 0; i < Q; i += 2) X[k][i + 1] = -(X[k][i] = gau());
    for (int r = 0; r < 2; r++) for (int j = 0; j < k; j++) { double c = 0; for (int i = 0; i < Q; i++) c += X[k][i] * X[j][i]; c /= Q; for (int i = 0; i < Q; i++) X[k][i] -= c * X[j][i]; }
    double c = 0; for (int i = 0; i < Q; i++) c += X[k][i] * X[k][i]; c = sqrt(Q / c); for (int i = 0; i < Q; i++) XI[k][i] = X[k][i] *= c; }
}
/* symbol o acts (o < 0: none, memory stays), then the report y among readout rows k0 .. k0+K-1 (K = 0: nothing is reported); returns log forecast */
static double step(bel *b, int o, int k0, int K, int y) {
  double *x = b->x, *P = b->P; int s[NS], n = 0; static double Y[NS * NN], V[NS * NS], A[NS * NN]; static float U[NS][QX], Z[QX], mp[16][QX], z[WT][QX], wt[QX]; double mu[NS] = {0}, tr = 0;
  for (int i = 0; i < D; i++) s[n++] = i; for (int j = 0; j < n1; j++) s[n++] = o1(o < 0 ? 0 : o) + j; for (int k = 0; k < K; k++) for (int j = 0; j < n2; j++) s[n++] = o2(k0 + k) + j;
  double Lc[NS][NS];
  for (int k = 0; k < n; k++) { double *yy = Y + k * N; memcpy(yy, P + s[k] * N, 8 * N);
    for (int j = 0; j < k; j++) { double c = Y[j * N + s[k]], *q = Y + j * N; if (c != 0) SIMD for (int i = 0; i < N; i++) yy[i] -= c * q[i]; }
    double p = yy[s[k]], v = p > 1e-11 * P[s[k] * N + s[k]] && p > 1e-300 ? 1 / sqrt(p) : 0; SIMD for (int i = 0; i < N; i++) yy[i] *= v; }
  for (int k = 0; k < n; k++) for (int j = 0; j <= k; j++) Lc[k][j] = Y[j * N + s[k]];
  for (int k = 0; k < n; k++) { float *u = U[k], c0 = x[s[k]]; for (int i = 0; i < Q; i++) u[i] = c0; for (int j = 0; j <= k; j++) { float c = Lc[k][j], *q = XI[j]; if (c != 0) SIMD for (int i = 0; i < Q; i++) u[i] += c * q[i]; } }
  if (o < 0) for (int i = 0; i < D; i++) memcpy(mp[i], U[i], 4 * Q);
  else for (int i = 0; i < D; i++) { float *t = mp[i], *c = U[D + D * D + i]; memcpy(t, c, 4 * Q); for (int j = 0; j < D; j++) { float *a = U[D + i * D + j], *m = U[j]; SIMD for (int q = 0; q < Q; q++) t[q] += a[q] * m[q]; }
    const float h = sqrt(M_PI) / 2 / b->B, B = b->B; for (int q = 0; q < Q; q++) t[q] = B * erff(h * t[q]); }
  double py = 1; for (int q = 0; q < Q; q++) wt[q] = 1.f / Q;
  if (K) { for (int k = 0; k < K; k++) { float *t = z[k]; memcpy(t, U[D + n1 + k * n2 + D], 4 * Q); for (int j = 0; j < D; j++) { float *r = U[D + n1 + k * n2 + j], *m = mp[j]; SIMD for (int q = 0; q < Q; q++) t[q] += r[q] * m[q]; } }
    memcpy(Z, z[0], 4 * Q); for (int k = 1; k < K; k++) SIMD for (int q = 0; q < Q; q++) Z[q] = Z[q] > z[k][q] ? Z[q] : z[k][q];
    float t[QX] = {0}; for (int k = 0; k < K; k++) SIMD for (int q = 0; q < Q; q++) t[q] += expf(z[k][q] - Z[q]);
    py = 0; for (int q = 0; q < Q; q++) py += wt[q] = expf(z[y][q] - Z[q]) / t[q] / Q; for (int q = 0; q < Q; q++) wt[q] /= py; }
  double mm[16] = {0}, C[16][NS], CM[16][16]; static float wx[QX];
  for (int k = 0; k < n; k++) { double c = 0; for (int q = 0; q < Q; q++) c += (double)wt[q] * XI[k][q]; mu[k] = c; }
  for (int k = 0; k < n; k++) { SIMD for (int q = 0; q < Q; q++) wx[q] = wt[q] * XI[k][q]; for (int l = 0; l <= k; l++) { double c = 0; float *r = XI[l];
      _Pragma("omp simd reduction(+:c)") for (int q = 0; q < Q; q++) c += wx[q] * r[q]; V[k * n + l] = V[l * n + k] = K ? (k == l) - (c - mu[k] * mu[l]) : 0; } }
  for (int i = 0; i < D; i++) for (int q = 0; q < Q; q++) mm[i] += (double)wt[q] * mp[i][q];
  for (int i = 0; i < D; i++) { for (int k = 0; k < n; k++) { double c = 0; for (int q = 0; q < Q; q++) c += (double)wt[q] * (mp[i][q] - mm[i]) * XI[k][q]; C[i][k] = c; }
    for (int l = 0; l < D; l++) { double c = 0; for (int q = 0; q < Q; q++) c += (double)wt[q] * (mp[i][q] - mm[i]) * (mp[l][q] - mm[l]); CM[i][l] = c; } }
  if (K) { memset(A, 0, 8L * n * N); for (int k = 0; k < n; k++) { double *a = A + k * N; for (int l = 0; l < n; l++) { double c = V[k * n + l], *q = Y + l * N; SIMD for (int i = 0; i < N; i++) a[i] += c * q[i]; } double c = mu[k], *q = Y + k * N; SIMD for (int i = 0; i < N; i++) x[i] += c * q[i]; }
    for (int i = D; i < N; i++) { double *p = P + i * N; for (int k = 0; k < n; k++) { double c = A[k * N + i], *q = Y + k * N; if (c != 0) SIMD for (int j = D; j < N; j++) p[j] -= c * q[j]; } } }
  for (int i = 0; i < D; i++) { double *p = P + i * N; memset(p, 0, 8 * N); for (int k = 0; k < n; k++) { double c = C[i][k], *q = Y + k * N; SIMD for (int j = D; j < N; j++) p[j] += c * q[j]; } for (int j = D; j < N; j++) P[j * N + i] = p[j]; x[i] = mm[i]; }
  for (int i = 0; i < D; i++) for (int l = 0; l < D; l++) P[i * N + l] = CM[i][l];
  (void)tr; return log(py);
}
static double learn(bel *B, int M, int o, int k0, int K, int y) {
  double z0 = -INFINITY, z1 = -INFINITY;
  for (int i = 0; i < M; i++) { z0 = z0 > B[i].lw ? z0 + log1p(exp(B[i].lw - z0)) : B[i].lw + log1p(exp(z0 - B[i].lw)); B[i].lw += step(&B[i], o, k0, K, y); z1 = z1 > B[i].lw ? z1 + log1p(exp(B[i].lw - z1)) : B[i].lw + log1p(exp(z1 - B[i].lw)); }
  return z1 - z0;
}
int main(int c, char **v) {
  if (c < 15) return 1; FILE *f = fopen(v[1], "rb"); int32_t h[2]; if (!f || fread(h, 4, 2, f) != 2) return 1; long n = (long)h[0] * h[1]; uint8_t *a = malloc(3 * n); double *tl = malloc(8 * n);
  if (fread(a, 1, 3 * n, f) != (size_t)(3 * n) || fread(tl, 8, n, f) != (size_t)n) return 1; uint8_t *w = a + n, *nw = w + n;
  D = atoi(v[2]); MA = atof(v[3]); double SA0 = atof(v[4]); S1 = atof(v[5]); int M = atoi(v[6]); long T = atol(v[7]); int Lv = atoi(v[8]), L0 = atoi(v[9]); double B0 = atof(v[10]); int NB = atoi(v[11]); double SA2 = atof(v[12]); F = atof(v[13]); Q = atoi(v[14]);
  n1 = D * D + D; n2 = D + 1; N = D + NT * n1 + WT * n2; int nm = D + n1 + W * n2; if (N > NN || nm > NS || Q > QX || Q < 4 * nm || Q % 2 || D > 16) return 2; if (T > h[1]) T = h[1]; if (L0 + Lv > h[0]) Lv = h[0] - L0; points(nm);
  bel *B = malloc(M * sizeof *B); for (int i = 0; i < M; i++) { B[i].x = malloc(8 * N); B[i].P = malloc(8L * N * N); }
  const long MK[] = {1000, 3000, 10000, 30000}; clock_t t0 = clock(); const char *nam = strrchr(v[1], '/');
  for (int l = L0; l < L0 + Lv; l++) {
    S_[0] = 0x9E3779B97F4A7C15ull * (l + 1); S_[1] = S_[0] ^ 0xD1B54A32D192ED03ull; for (int i = 0; i < 50; i++) rnd();
    for (int i = 0; i < M; i++) { SA = SA2 > 0 && i / NB % 2 ? SA2 : SA0; birth(&B[i]); B[i].B = B0 * (1 << i % NB); } double bits = 0; int m = 0, last = -1;
    printf("%s v8 F=%g D=%d Q=%d life %d |", nam ? nam + 1 : v[1], F, D, Q, l);
    for (long t = 0; t < T; t++) { long q = l * (long)h[1] + t; int A = a[q], R = nw[q]; double lp = 0;
      if (A) lp += learn(B, M, last, 0, W, w[q]); else learn(B, M, last, 0, 0, 0);
      lp += learn(B, M, A ? w[q] : W, W + 2 * A, 2, R); last = W + 1 + R; bits += (tl[q] - lp) / M_LN2;
      if (m < 4 && t + 1 == MK[m]) { printf(" %.1f", bits); m++; } }
    double mx = -INFINITY, z = 0; for (int i = 0; i < M; i++) if (B[i].lw > mx) mx = B[i].lw; for (int i = 0; i < M; i++) z += exp(B[i].lw - mx); printf(" | weight"); for (int i = 0; i < M; i++) printf(" %.2f", exp(B[i].lw - mx) / z); printf(" | %.0f us/row\n", 1e6 * (clock() - t0) / CLOCKS_PER_SEC / (l - L0 + 1) / T); fflush(stdout);
  }
  return 0;
}

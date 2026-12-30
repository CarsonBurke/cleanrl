/* One joint Gaussian belief over memory AND weights, updated by its own uncertainty: no learning rate, no replay, no fade.
Memory m has D numbers in (-1, 1). Symbol o acts as m <- g(A_o m + c_o), g(u) = erf(sqrt(pi)/2 u), slope 1 at 0. The bound
keeps an unlearnt memory from growing without limit (belief_affine_v1, without g, did) and gives separate contents a place
to sit, at the ends; near 0 the memory is linear and can fade. Words: softmax(R m + b). Unknown: m, every A_o, c_o, R, b.
Symbol step: mean and covariance of u = A m + c are exact for a Gaussian belief (products included); through g the mean and
its covariance with all else are exact for Gaussian u, variances by 16-point quadrature, cross terms to first order.
Word step: Laplace in the 9 word scores, against their exact mean and variance; forecast = its nine evidences, normalised.
Approximate: the belief is one Gaussian; M of them with different random mean R (breaks the symmetry) are weighed by Bayes.
Prior sds SA (A about MA times I), S1 (c, R, b) are choices. Flag chance per act: Beta(1/2,1/2), as in v16.
Reads Neon's exported streams, scores each row before learning from it.
gcc -O3 -march=native -fopenmp-simd -o belief_bounded_v1 belief_bounded_v1.c -lm;  belief_bounded_v1 STREAM D MA SA S1 M ROWS [LIVES] */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#define W 9
#define NT 12
static int D, N; static double SA, S1, MA;
static const double GX[16] = {-6.630878198393129,-5.472225705949343,-4.492955302520011,-3.600873624171549,-2.760245047630701,-1.951980345716333,-1.163829100554965,-0.3867606045005574,0.3867606045005574,1.163829100554965,1.951980345716333,2.760245047630701,3.600873624171549,4.492955302520011,5.472225705949343,6.630878198393129}, GW[16] = {1.497814723161841e-10,1.309473216286817e-07,1.530003216248732e-05,0.0005259849265739087,0.007266937601184749,0.04728475235401406,0.1583383727509497,0.286568521238012,0.286568521238012,0.1583383727509497,0.04728475235401406,0.007266937601184749,0.0005259849265739087,1.530003216248732e-05,1.309473216286817e-07,1.497814723161841e-10};
typedef struct { double *x, *P, lw; } bel;                   /* x = m, then per symbol A (row by row) and c, then per word R and b */
static inline int iA(int o, int i, int j) { return D + o * (D * D + D) + i * D + j; }
static inline int iC(int o, int i) { return D + o * (D * D + D) + D * D + i; }
static inline int iR(int k, int j) { return D + NT * (D * D + D) + k * (D + 1) + j; }
static uint64_t S_[2];
static double rnd(void) { uint64_t a = S_[0], b = S_[1]; S_[0] = b; a ^= a << 23; S_[1] = a ^ b ^ (a >> 17) ^ (b >> 26); return ((S_[1] + b) >> 11) * 0x1.0p-53; }
static double gau(void) { return sqrt(-2 * log(rnd() + 1e-300)) * cos(2 * M_PI * rnd()); }
static void birth(bel *b) {
  memset(b->x, 0, 8 * N); memset(b->P, 0, 8L * N * N); b->lw = 0;
  for (int i = D; i < N; i++) b->P[i * N + i] = S1 * S1;
  for (int o = 0; o < NT; o++) for (int i = 0; i < D; i++) for (int j = 0; j < D; j++) { int q = iA(o, i, j); b->x[q] = MA * (i == j); b->P[q * N + q] = SA * SA; }
  for (int k = 0; k < W; k++) for (int j = 0; j < D; j++) b->x[iR(k, j)] = S1 * gau();
}
static void act(bel *b, int o) {
  double *x = b->x, *P = b->P, mn[16], C[256]; static double T[16 * 1024];
  for (int i = 0; i < D; i++) {
    double *t = T + i * N; memcpy(t, P + iC(o, i) * N, 8 * N); mn[i] = x[iC(o, i)];
    for (int j = 0; j < D; j++) { int q = iA(o, i, j); double a = x[q], m = x[j], *pm = P + j * N, *pa = P + q * N; mn[i] += a * m + pa[j];
      #pragma omp simd
      for (int k = 0; k < N; k++) t[k] += a * pm[k] + m * pa[k]; }
  }
  for (int i = 0; i < D; i++) for (int l = 0; l < D; l++) { double s = T[i * N + iC(o, l)];
    for (int j = 0; j < D; j++) { int q = iA(o, l, j); s += T[i * N + j] * x[q] + T[i * N + q] * x[j]; }
    for (int j = 0; j < D; j++) for (int k = 0; k < D; k++) s += P[iA(o, i, j) * N + iA(o, l, k)] * P[j * N + k] + P[iA(o, i, j) * N + k] * P[j * N + iA(o, l, k)];
    C[i * D + l] = s; }
  double g[16];                                              /* E g'(u): scales every covariance with u_i */
  for (int i = 0; i < D; i++) { double v = C[i * D + i], q = 1 + M_PI / 2 * v, e = 0, e2 = 0; g[i] = exp(-M_PI / 4 * mn[i] * mn[i] / q) / sqrt(q);
    for (int h = 0; h < 16; h++) { double y = erf(sqrt(M_PI) / 2 * (mn[i] + sqrt(v) * GX[h])); e += GW[h] * y; e2 += GW[h] * y * y; }
    mn[i] = erf(sqrt(M_PI) / 2 * mn[i] / sqrt(q)); g[i] = fmin(g[i], 1); C[i * D + i] = fmax((e2 - e * e) / (g[i] * g[i] + 1e-300), v); }
  for (int i = 0; i < D; i++) { for (int k = 0; k < N; k++) T[i * N + k] *= g[i]; for (int l = 0; l < D; l++) C[i * D + l] *= g[i] * g[l]; }
  for (int i = 0; i < D; i++) { x[i] = mn[i]; for (int k = D; k < N; k++) P[i * N + k] = P[k * N + i] = T[i * N + k]; for (int l = 0; l < D; l++) P[i * N + l] = .5 * (C[i * D + l] + C[l * D + i]); }
}
static double solve(int n, int m, double *A, double *B) {    /* B <- A^-1 B, returns log |det A| */
  double ld = 0;
  for (int c = 0; c < n; c++) { int p = c; for (int i = c + 1; i < n; i++) if (fabs(A[i * n + c]) > fabs(A[p * n + c])) p = i;
    if (p != c) { for (int j = 0; j < n; j++) { double t = A[c * n + j]; A[c * n + j] = A[p * n + j]; A[p * n + j] = t; } for (int j = 0; j < m; j++) { double t = B[c * m + j]; B[c * m + j] = B[p * m + j]; B[p * m + j] = t; } }
    ld += log(fabs(A[c * n + c])); double v = 1 / A[c * n + c]; for (int j = c; j < n; j++) A[c * n + j] *= v; for (int j = 0; j < m; j++) B[c * m + j] *= v;
    for (int i = 0; i < n; i++) if (i != c) { double f = A[i * n + c]; if (f == 0) continue; for (int j = c; j < n; j++) A[i * n + j] -= f * A[c * n + j]; for (int j = 0; j < m; j++) B[i * m + j] -= f * B[c * m + j]; } }
  return ld;
}
static void soft(const double *z, double *p) { double mx = z[0], s = 0; for (int k = 1; k < W; k++) if (z[k] > mx) mx = z[k]; for (int k = 0; k < W; k++) s += p[k] = exp(z[k] - mx); for (int k = 0; k < W; k++) p[k] /= s; }
static double lap(int y, const double *z0, const double *S, double *lam, double *p) { /* mode in score space; returns log evidence */
  double z[W], obj = -INFINITY; memset(lam, 0, 8 * W); memcpy(z, z0, 8 * W); soft(z, p); obj = log(p[y] + 1e-300);
  for (int it = 0; it < 50; it++) {
    double A[W * W], r[W], u[W], zn[W], pn[W], st = 1, on, e = 0; for (int k = 0; k < W; k++) { u[k] = z[k] - z0[k]; e += p[k] * u[k]; }
    for (int k = 0; k < W; k++) r[k] = p[k] * (u[k] - e) + (k == y) - p[k];
    for (int j = 0; j < W; j++) { double c = 0; for (int l = 0; l < W; l++) c += p[l] * S[l * W + j]; for (int k = 0; k < W; k++) A[k * W + j] = (k == j) + p[k] * (S[k * W + j] - c); }
    solve(W, 1, A, r); double ln[W];
    for (;;) { double q = 0; for (int k = 0; k < W; k++) ln[k] = lam[k] + st * (r[k] - lam[k]); for (int k = 0; k < W; k++) { zn[k] = z0[k]; for (int l = 0; l < W; l++) zn[k] += S[k * W + l] * ln[l]; q += ln[k] * (zn[k] - z0[k]); }
      soft(zn, pn); on = log(pn[y] + 1e-300) - .5 * q; if (on >= obj - 1e-12 || st < 1e-6) break; st *= .5; }
    double gain = on - obj; memcpy(lam, ln, sizeof ln); memcpy(z, zn, sizeof z); memcpy(p, pn, sizeof pn); obj = on; if (gain < 1e-10) break;
  }
  double A[W * W], n0[W]; for (int j = 0; j < W; j++) { double c = 0; for (int l = 0; l < W; l++) c += p[l] * S[l * W + j]; for (int k = 0; k < W; k++) A[k * W + j] = (k == j) + p[k] * (S[k * W + j] - c); }
  return obj - .5 * solve(W, 0, A, n0);
}
static double word(bel *b, int y) {                          /* returns log forecast of y, then learns it */
  double *x = b->x, *P = b->P, z[W], S[W * W], L[W], lam[W], p[W], best[W], pb[W], tot = -INFINITY; static double H[W * 1024], HG[W * 1024];
  for (int k = 0; k < W; k++) { double *h = H + k * N; int bk = iR(k, D); memcpy(h, P + bk * N, 8 * N); z[k] = x[bk];
    for (int j = 0; j < D; j++) { int q = iR(k, j); double r = x[q], m = x[j], *pm = P + j * N, *pr = P + q * N; z[k] += r * m + pr[j];
      #pragma omp simd
      for (int i = 0; i < N; i++) h[i] += r * pm[i] + m * pr[i]; } }
  for (int k = 0; k < W; k++) for (int l = 0; l < W; l++) { double s = H[k * N + iR(l, D)]; for (int j = 0; j < D; j++) s += H[k * N + j] * x[iR(l, j)] + H[k * N + iR(l, j)] * x[j];
    for (int i = 0; i < D; i++) for (int j = 0; j < D; j++) s += P[iR(k, i) * N + iR(l, j)] * P[i * N + j] + P[iR(k, i) * N + j] * P[i * N + iR(l, j)]; S[k * W + l] = s; }
  for (int k = 0; k < W; k++) for (int l = 0; l < k; l++) S[k * W + l] = S[l * W + k] = .5 * (S[k * W + l] + S[l * W + k]);
  for (int k = 0; k < W; k++) { L[k] = lap(k, z, S, lam, p); if (k == y) { memcpy(best, lam, sizeof lam); memcpy(pb, p, sizeof p); } double a = tot > L[k] ? tot : L[k], c = tot > L[k] ? L[k] : tot; tot = a + log1p(exp(c - a)); }
  /* P <- P - H' (S + V^-1)^-1 H = P - H' (I + V S)^-1 V H, V = diag p - p p' at the mode */
  double A[W * W], V[W * W]; for (int j = 0; j < W; j++) { double c = 0; for (int l = 0; l < W; l++) c += pb[l] * S[l * W + j]; for (int k = 0; k < W; k++) { A[k * W + j] = (k == j) + pb[k] * (S[k * W + j] - c); V[k * W + j] = pb[k] * ((k == j) - pb[j]); } }
  solve(W, W, A, V); memset(HG, 0, 8L * W * N);
  for (int k = 0; k < W; k++) for (int l = 0; l < W; l++) { double g = .5 * (V[k * W + l] + V[l * W + k]); double *o = HG + k * N, *h = H + l * N;
    #pragma omp simd
    for (int i = 0; i < N; i++) o[i] += g * h[i]; }
  for (int k = 0; k < W; k++) for (int i = 0; i < N; i++) x[i] += best[k] * H[k * N + i];
  for (int i = 0; i < N; i++) { double *q = P + i * N; for (int k = 0; k < W; k++) { double g = HG[k * N + i], *h = H + k * N;
    #pragma omp simd
    for (int j = 0; j < N; j++) q[j] -= g * h[j]; } }
  return L[y] - tot;
}
int main(int c, char **v) {
  FILE *f = fopen(v[1], "rb"); int32_t h[2]; if (!f || fread(h, 4, 2, f) != 2) return 1; long n = (long)h[0] * h[1]; uint8_t *a = malloc(3 * n); double *tl = malloc(8 * n);
  if (fread(a, 1, 3 * n, f) != (size_t)(3 * n) || fread(tl, 8, n, f) != (size_t)n) return 1; uint8_t *w = a + n, *nw = w + n;
  D = atoi(v[2]); MA = atof(v[3]); SA = atof(v[4]); S1 = atof(v[5]); int M = atoi(v[6]); long T = atol(v[7]); int Lv = c > 8 ? atoi(v[8]) : h[0]; if (T > h[1]) T = h[1];
  N = D + NT * (D * D + D) + W * (D + 1); bel *B = malloc(M * sizeof *B); for (int i = 0; i < M; i++) { B[i].x = malloc(8 * N); B[i].P = malloc(8L * N * N); }
  const long MK[] = {1000, 3000, 10000, 30000}; double s[4] = {0}, wst[4] = {0}; printf("%s D=%d MA=%g SA=%g S1=%g M=%d N=%d |", v[1] + (strlen(v[1]) > 20 ? strlen(v[1]) - 20 : 0), D, MA, SA, S1, M, N); double fin[64];
  for (int l = 0; l < Lv; l++) {
    S_[0] = 0x9E3779B97F4A7C15ull * (l + 1); S_[1] = S_[0] ^ 0xD1B54A32D192ED03ull; for (int i = 0; i < 50; i++) rnd();
    for (int i = 0; i < M; i++) birth(&B[i]); double n1[2] = {0}, nk[2] = {0}, bits = 0; int m = 0;
    for (long t = 0; t < T; t++) { long q = l * (long)h[1] + t; int A = a[q], R = nw[q]; double lp = 0;
      if (A) { double z0 = -INFINITY, z1 = -INFINITY; for (int i = 0; i < M; i++) { z0 = z0 > B[i].lw ? z0 + log1p(exp(B[i].lw - z0)) : B[i].lw + log1p(exp(z0 - B[i].lw)); B[i].lw += word(&B[i], w[q]); z1 = z1 > B[i].lw ? z1 + log1p(exp(B[i].lw - z1)) : B[i].lw + log1p(exp(z1 - B[i].lw)); } lp = z1 - z0; }
      lp += log((R ? nk[A] + .5 : n1[A] - nk[A] + .5) / (n1[A] + 1)); n1[A]++; nk[A] += R; bits += (tl[q] - lp) / M_LN2;
      for (int i = 0; i < M; i++) { act(&B[i], A ? w[q] : 9); act(&B[i], 10 + R); }
      if (m < 4 && t + 1 == MK[m]) { s[m] += bits; if (bits > wst[m]) wst[m] = bits; m++; } }
    fin[l] = bits; fflush(stdout); }
  for (int m = 0; m < 4 && MK[m] <= T; m++) printf(" %ldk %.0f (%.0f)", MK[m] / 1000, s[m] / Lv, wst[m]); printf(" | lives"); for (int l = 0; l < Lv; l++) printf(" %.0f", fin[l]); printf("\n"); return 0;
}

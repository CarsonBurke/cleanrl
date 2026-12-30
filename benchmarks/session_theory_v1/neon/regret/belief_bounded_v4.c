/* One joint Gaussian belief over memory AND weights, updated by its own uncertainty: no learning rate, no replay, no fade.
Memory m has D numbers in (-1, 1). Symbol o acts as m <- g(A_o m + c_o), g(u) = erf(sqrt(pi)/2 u), slope 1 at 0. The bound
keeps an unlearnt memory from growing without limit (belief_affine_v1, without g, did) and gives separate contents a place
to sit, at the ends; near 0 the memory is linear and can fade. Words: softmax(R m + b). Unknown: m, every A_o, c_o, R, b.
Symbol step: mean and covariance of u = A m + c are exact for a Gaussian belief (products included); through g the mean and
its covariance with all else are exact for Gaussian u, variances by 16-point quadrature, cross terms to first order.
Word step: the posterior mean and covariance of the 9 word scores are averages over Q fixed points whose own mean and
covariance are exactly those of the belief. So, averaged over its own forecast, a row leaves the mean where it was and
(remaining variance + variance of the new mean) = old variance, exactly: seeing cannot create certainty. The Laplace step
of belief_bounded_v1 breaks this (Astra: 18% of a variance gone in one binary step).
Approximate: the belief is one Gaussian; M of them with different random mean R (breaks the symmetry) are weighed by Bayes.
Prior sds SA (A about MA times I), S1 (c, R, b) are choices. Flag chance per act: Beta(1/2,1/2), as in v16.
Reads Neon's exported streams, scores each row before learning from it.
gcc -O3 -march=native -fopenmp-simd -o belief_bounded_v4 belief_bounded_v4.c -lm;  belief_bounded_v4 STREAM D MA SA S1 M ROWS LIVES B0 NB SA2 KEEP
The range of the memory is (-B, B), g(u) = B erf(sqrt(pi)/2 u / B). Its size is not known, so start i has B = B0 2^(i mod NB)
and the starts are weighed by Bayes: small B suits separate contents, large B a memory that fades. With SA2, how far maps
tend to be from MA times I is unknown too: starts i with (i / NB) odd have spread SA2 instead of SA.
KEEP, what the covariance may hold (v4). 0: everything. Otherwise the weight groups are made independent GIVEN a shared part,
P_ab = P_as P_ss^-1 P_sb: the nearest such Gaussian in KL(old||new). It is always a valid covariance and leaves the joint
belief of every (shared part, group) exactly as it was, so the word step's balance survives inside each.
1: shared = m and all of R, b; groups = one map per symbol. 2: shared = m; groups = maps, and R, b as one.
3: shared = m; groups = maps, and each word's row of R, b. Here done on the dense matrix to price the LOSS; no speed claim. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#define W 9
#define NT 12
static int D, N; static double SA, S1, MA;
static const double GX[16] = {-6.630878198393129,-5.472225705949343,-4.492955302520011,-3.600873624171549,-2.760245047630701,-1.951980345716333,-1.163829100554965,-0.3867606045005574,0.3867606045005574,1.163829100554965,1.951980345716333,2.760245047630701,3.600873624171549,4.492955302520011,5.472225705949343,6.630878198393129}, GW[16] = {1.497814723161841e-10,1.309473216286817e-07,1.530003216248732e-05,0.0005259849265739087,0.007266937601184749,0.04728475235401406,0.1583383727509497,0.286568521238012,0.286568521238012,0.1583383727509497,0.04728475235401406,0.007266937601184749,0.0005259849265739087,1.530003216248732e-05,1.309473216286817e-07,1.497814723161841e-10};
typedef struct { double *x, *P, lw, B; } bel;                   /* x = m, then per symbol A (row by row) and c, then per word R and b */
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
  const double B = b->B; for (int i = 0; i < D; i++) { mn[i] /= B; for (int l = 0; l < D; l++) C[i * D + l] /= B * B; }
  double g[16];                                              /* E g'(u): scales every covariance with u_i */
  for (int i = 0; i < D; i++) { double v = C[i * D + i], q = 1 + M_PI / 2 * v, e = 0, e2 = 0; g[i] = exp(-M_PI / 4 * mn[i] * mn[i] / q) / sqrt(q);
    for (int h = 0; h < 16; h++) { double y = erf(sqrt(M_PI) / 2 * (mn[i] + sqrt(v) * GX[h])); e += GW[h] * y; e2 += GW[h] * y * y; }
    mn[i] = B * erf(sqrt(M_PI) / 2 * mn[i] / sqrt(q)); g[i] = fmin(g[i], 1); C[i * D + i] = fmax((e2 - e * e) / (g[i] * g[i] + 1e-300), v); }
  for (int i = 0; i < D; i++) { for (int k = 0; k < N; k++) T[i * N + k] *= g[i]; for (int l = 0; l < D; l++) C[i * D + l] *= g[i] * g[l] * B * B; }
  for (int i = 0; i < D; i++) { x[i] = mn[i]; for (int k = D; k < N; k++) P[i * N + k] = P[k * N + i] = T[i * N + k]; for (int l = 0; l < D; l++) P[i * N + l] = .5 * (C[i * D + l] + C[l * D + i]); }
}
static int KEEP;
static int grp(int i) { const int e = D + NT * (D * D + D); return i < D ? -1 : i < e ? (i - D) / (D * D + D) : KEEP == 1 ? -1 : KEEP == 2 ? NT : NT + (i - e) / (D + 1); }
static void keep(bel *b) {
  if (!KEEP) return; static double Y[128 * 1024]; int s[128], ns = 0, g[1024]; double *P = b->P;
  for (int i = 0; i < N; i++) if ((g[i] = grp(i)) < 0) s[ns++] = i;
  for (int k = 0; k < ns; k++) { double *y = Y + k * N; memcpy(y, P + s[k] * N, 8 * N);
    for (int j = 0; j < k; j++) { double c = Y[j * N + s[k]], *o = Y + j * N;
      #pragma omp simd
      for (int i = 0; i < N; i++) y[i] -= c * o[i]; }
    double p = y[s[k]], v = p > 1e-11 * P[s[k] * N + s[k]] && p > 1e-300 ? 1 / sqrt(p) : 0; for (int i = 0; i < N; i++) y[i] *= v; }
  for (int i = 0; i < N; i++) if (g[i] >= 0) { double t[1024] = {0};
    for (int k = 0; k < ns; k++) { double c = Y[k * N + i], *o = Y + k * N;
      #pragma omp simd
      for (int j = 0; j < N; j++) t[j] += c * o[j]; }
    for (int j = 0; j < N; j++) if (g[j] >= 0 && g[j] != g[i]) P[i * N + j] = t[j]; }
}
static void soft(const double *z, double *p) { double mx = z[0], s = 0; for (int k = 1; k < W; k++) if (z[k] > mx) mx = z[k]; for (int k = 0; k < W; k++) s += p[k] = exp(z[k] - mx); for (int k = 0; k < W; k++) p[k] /= s; }
#define Q 256
static double XI[Q][W];                                      /* mean 0, covariance I to rounding */
static void points(void) {
  S_[0] = 0x9E3779B97F4A7C15ull; S_[1] = 0xD1B54A32D192ED03ull; for (int i = 0; i < 50; i++) rnd();
  for (int i = 0; i < Q; i += 2) for (int k = 0; k < W; k++) XI[i + 1][k] = -(XI[i][k] = gau());
  double C[W][W] = {{0}}, G[W][W] = {{0}}; for (int k = 0; k < W; k++) for (int l = 0; l < W; l++) for (int i = 0; i < Q; i++) C[k][l] += XI[i][k] * XI[i][l] / Q;
  for (int k = 0; k < W; k++) for (int l = 0; l <= k; l++) { double t = C[k][l]; for (int j = 0; j < l; j++) t -= G[k][j] * G[l][j]; G[k][l] = k == l ? sqrt(t) : t / G[l][l]; }
  for (int i = 0; i < Q; i++) for (int k = 0; k < W; k++) { double t = XI[i][k]; for (int j = 0; j < k; j++) t -= G[k][j] * XI[i][j]; XI[i][k] = t / G[k][k]; }
}
static double word(bel *b, int y) {                          /* returns log forecast of y, then learns it */
  double *x = b->x, *P = b->P, z[W], S[W * W]; static double H[W * 1024], HG[W * 1024];
  for (int k = 0; k < W; k++) { double *h = H + k * N; int bk = iR(k, D); memcpy(h, P + bk * N, 8 * N); z[k] = x[bk];
    for (int j = 0; j < D; j++) { int q = iR(k, j); double r = x[q], m = x[j], *pm = P + j * N, *pr = P + q * N; z[k] += r * m + pr[j];
      #pragma omp simd
      for (int i = 0; i < N; i++) h[i] += r * pm[i] + m * pr[i]; } }
  for (int k = 0; k < W; k++) for (int l = 0; l < W; l++) { double s = H[k * N + iR(l, D)]; for (int j = 0; j < D; j++) s += H[k * N + j] * x[iR(l, j)] + H[k * N + iR(l, j)] * x[j];
    for (int i = 0; i < D; i++) for (int j = 0; j < D; j++) s += P[iR(k, i) * N + iR(l, j)] * P[i * N + j] + P[iR(k, i) * N + j] * P[i * N + iR(l, j)]; S[k * W + l] = s; }
  for (int k = 0; k < W; k++) for (int l = 0; l < k; l++) S[k * W + l] = S[l * W + k] = .5 * (S[k * W + l] + S[l * W + k]);
  double G[W][W] = {{0}}, tr = 0, mu[W] = {0}, V[W][W] = {{0}}, py = 0, wt[Q]; for (int k = 0; k < W; k++) tr += S[k * W + k];
  for (int k = 0; k < W; k++) for (int l = 0; l <= k; l++) { double t = S[k * W + l] + (k == l) * 1e-12 * (1 + tr); for (int j = 0; j < l; j++) t -= G[k][j] * G[l][j]; G[k][l] = k == l ? sqrt(fmax(t, 1e-14 * (1 + tr))) : t / G[l][l]; }
  for (int i = 0; i < Q; i++) { double u[W], p[W]; for (int k = 0; k < W; k++) { u[k] = z[k]; for (int j = 0; j <= k; j++) u[k] += G[k][j] * XI[i][j]; } soft(u, p); py += wt[i] = p[y] / Q; }
  for (int i = 0; i < Q; i++) { double v = wt[i] / py; for (int k = 0; k < W; k++) { mu[k] += v * XI[i][k]; for (int l = 0; l <= k; l++) V[k][l] += v * XI[i][k] * XI[i][l]; } }
  for (int k = 0; k < W; k++) for (int l = 0; l <= k; l++) V[l][k] = V[k][l] = (k == l) - (V[k][l] - mu[k] * mu[l]);
  /* H <- G^-1 H; then x += H' mu, P -= H' (I - cov) H */
  for (int k = 0; k < W; k++) { double *h = H + k * N, v = 1 / G[k][k]; for (int j = 0; j < k; j++) { double g = G[k][j], *o = H + j * N;
      #pragma omp simd
      for (int i = 0; i < N; i++) h[i] -= g * o[i]; }
    for (int i = 0; i < N; i++) h[i] *= v; }
  memset(HG, 0, 8L * W * N);
  for (int k = 0; k < W; k++) for (int l = 0; l < W; l++) { double g = V[k][l], *o = HG + k * N, *h = H + l * N;
    #pragma omp simd
    for (int i = 0; i < N; i++) o[i] += g * h[i]; }
  for (int k = 0; k < W; k++) for (int i = 0; i < N; i++) x[i] += mu[k] * H[k * N + i];
  for (int i = 0; i < N; i++) { double *q = P + i * N; for (int k = 0; k < W; k++) { double g = HG[k * N + i], *h = H + k * N;
    #pragma omp simd
    for (int j = 0; j < N; j++) q[j] -= g * h[j]; } }
  return log(py);
}
int main(int c, char **v) {
  points(); KEEP = c > 12 ? atoi(v[12]) : 0;
  FILE *f = fopen(v[1], "rb"); int32_t h[2]; if (!f || fread(h, 4, 2, f) != 2) return 1; long n = (long)h[0] * h[1]; uint8_t *a = malloc(3 * n); double *tl = malloc(8 * n);
  if (fread(a, 1, 3 * n, f) != (size_t)(3 * n) || fread(tl, 8, n, f) != (size_t)n) return 1; uint8_t *w = a + n, *nw = w + n;
  D = atoi(v[2]); MA = atof(v[3]); SA = atof(v[4]); S1 = atof(v[5]); int M = atoi(v[6]); long T = atol(v[7]); int Lv = atoi(v[8]), NB = atoi(v[10]); double B0 = atof(v[9]), SA2 = c > 11 ? atof(v[11]) : 0, SA0 = SA, wB[16] = {0}; int NG = SA2 > 0 ? 2 * NB : NB; if (Lv > h[0]) Lv = h[0]; if (T > h[1]) T = h[1];
  N = D + NT * (D * D + D) + W * (D + 1); bel *B = malloc(M * sizeof *B); for (int i = 0; i < M; i++) { B[i].x = malloc(8 * N); B[i].P = malloc(8L * N * N); }
  const long MK[] = {1000, 3000, 10000, 30000}; double s[4] = {0}, wst[4] = {0}; printf("%s D=%d MA=%g SA=%g S1=%g M=%d B0=%g NB=%d N=%d KEEP=%d |", v[1] + (strlen(v[1]) > 20 ? strlen(v[1]) - 20 : 0), D, MA, SA, S1, M, B0, NB, N, KEEP); double fin[64];
  for (int l = 0; l < Lv; l++) {
    S_[0] = 0x9E3779B97F4A7C15ull * (l + 1); S_[1] = S_[0] ^ 0xD1B54A32D192ED03ull; for (int i = 0; i < 50; i++) rnd();
    for (int i = 0; i < M; i++) { SA = SA2 > 0 && i / NB % 2 ? SA2 : SA0; birth(&B[i]); B[i].B = B0 * (1 << i % NB); } double n1[2] = {0}, nk[2] = {0}, bits = 0; int m = 0;
    for (long t = 0; t < T; t++) { long q = l * (long)h[1] + t; int A = a[q], R = nw[q]; double lp = 0;
      if (A) { double z0 = -INFINITY, z1 = -INFINITY; for (int i = 0; i < M; i++) { z0 = z0 > B[i].lw ? z0 + log1p(exp(B[i].lw - z0)) : B[i].lw + log1p(exp(z0 - B[i].lw)); B[i].lw += word(&B[i], w[q]); keep(&B[i]); z1 = z1 > B[i].lw ? z1 + log1p(exp(B[i].lw - z1)) : B[i].lw + log1p(exp(z1 - B[i].lw)); } lp = z1 - z0; }
      lp += log((R ? nk[A] + .5 : n1[A] - nk[A] + .5) / (n1[A] + 1)); n1[A]++; nk[A] += R; bits += (tl[q] - lp) / M_LN2;
      for (int i = 0; i < M; i++) { act(&B[i], A ? w[q] : 9); keep(&B[i]); act(&B[i], 10 + R); keep(&B[i]); }
      if (m < 4 && t + 1 == MK[m]) { s[m] += bits; if (bits > wst[m]) wst[m] = bits; m++; } }
    fin[l] = bits; double mx = -INFINITY, z = 0; for (int i = 0; i < M; i++) if (B[i].lw > mx) mx = B[i].lw; for (int i = 0; i < M; i++) z += exp(B[i].lw - mx); for (int i = 0; i < M; i++) wB[i % NG] += exp(B[i].lw - mx) / z / Lv; }
  for (int m = 0; m < 4 && MK[m] <= T; m++) printf(" %ldk %.0f (%.0f)", MK[m] / 1000, s[m] / Lv, wst[m]); printf(" | lives"); for (int l = 0; l < Lv; l++) printf(" %.0f", fin[l]); printf(" | final weight by B"); for (int i = 0; i < NG; i++) printf(" %.2f", wB[i]); printf("\n"); return 0;
}

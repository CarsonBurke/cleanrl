/* v7: every unknown weight starts off its symmetric point. In v1-v6 all starts had map and shift means exactly at the prior's
centre, where an even effect of a weight can never move it (411, 412). The prior N(mu, s^2) IS the average of N(e, (1-F) s^2)
over e ~ N(mu, F s^2), so each start takes one e and the narrower spread; the prior is unchanged on average over starts.
Applied to maps, shifts and readouts alike. F = 0 for maps and shifts, readouts as before, gives v6 back.
v6: the reply is no longer forecast by a counter told that memory is irrelevant to it (Neon: that flattered v1-v5 against
nets, which must learn it). It is one more observation of the same belief, read out of m by its own two rows per act, and
learnt by the same word step. Otherwise belief_bounded_v4 with KEEP=3, native: work and storage per row grow with the NUMBER of symbols and words, not its square.
The belief holds memory m (D numbers), one weight group per symbol (map A_o, shift c_o) and one per word (row R_k, b_k).
Kept: Cov(m,m), Cov(m, every weight), Cov inside each group. Two groups are independent given m, so what they share is implied:
Cov(a,b) = Cov(a,m) Cov(m,m)^-1 Cov(m,b) = y_a . y_b with y = L^-1 Cov(m, .). Of all Gaussians with that independence it is
the nearest in KL(old||new) and leaves the belief of every (m, group) as it was, so the word step (posterior mean and
covariance of the word scores from fixed points with the belief's own mean and covariance) keeps, inside every (m, group),
remaining variance + variance of the new mean = old variance, averaged over its own forecast.
No bound is known for the symbol step: it drops dependence through products of weights, and Astra has a body where that
loses linearly (411). Starts differ in readout mean, range B of the memory and spread of A, weighed by Bayes.
gcc -O3 -march=native -fopenmp-simd -o belief_grouped_v7 belief_grouped_v7.c -lm
belief_grouped_v7 STREAM D MA SA S1 M ROWS LIVES B0 NB SA2 [NWORDS NACTS F]   (symbols: words, no word, reply 0, reply 1) */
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
static int D, N, W, WT, NT, n1, n2; static double SA, S1, MA, F;    /* n1 = D*D+D weights per map, n2 = D+1 per word */
static const double GX[16] = {-6.630878198393129,-5.472225705949343,-4.492955302520011,-3.600873624171549,-2.760245047630701,-1.951980345716333,-1.163829100554965,-0.3867606045005574,0.3867606045005574,1.163829100554965,1.951980345716333,2.760245047630701,3.600873624171549,4.492955302520011,5.472225705949343,6.630878198393129}, GW[16] = {1.497814723161841e-10,1.309473216286817e-07,1.530003216248732e-05,0.0005259849265739087,0.007266937601184749,0.04728475235401406,0.1583383727509497,0.286568521238012,0.286568521238012,0.1583383727509497,0.04728475235401406,0.007266937601184749,0.0005259849265739087,1.530003216248732e-05,1.309473216286817e-07,1.497814723161841e-10};
typedef struct { double *x, *X, *G, lw, B; } bel;            /* X: D by N, Cov(m, .) with m itself first; G: the groups' own blocks */
static uint64_t S_[2];
static double rnd(void) { uint64_t a = S_[0], b = S_[1]; S_[0] = b; a ^= a << 23; S_[1] = a ^ b ^ (a >> 17) ^ (b >> 26); return ((S_[1] + b) >> 11) * 0x1.0p-53; }
static double gau(void) { return sqrt(-2 * log(rnd() + 1e-300)) * cos(2 * M_PI * rnd()); }
static inline int o1(int o) { return D + o * n1; }            /* where a map's / a word's weights start */
static inline int o2(int k) { return D + NT * n1 + k * n2; }
static inline double *g1(bel *b, int o) { return b->G + (long)o * n1 * n1; }
static inline double *g2(bel *b, int k) { return b->G + (long)NT * n1 * n1 + (long)k * n2 * n2; }
static long gsz(void) { return (long)NT * n1 * n1 + (long)WT * n2 * n2; }
static void birth(bel *b) {
  memset(b->x, 0, 8 * N); memset(b->X, 0, 8L * D * N); memset(b->G, 0, 8 * gsz()); b->lw = 0; const double e = sqrt(F), v = 1 - F;
  for (int k = 0; k < WT; k++) { double *g = g2(b, k); for (int j = 0; j < n2; j++) g[j * n2 + j] = F > 0 ? v * S1 * S1 : S1 * S1;
    for (int j = 0; j < (F > 0 ? n2 : D); j++) b->x[o2(k) + j] = F > 0 ? e * S1 * gau() : k < W ? S1 * gau() : 0; }
  for (int o = 0; o < NT; o++) { double *g = g1(b, o); for (int q = 0; q < n1; q++) { double s = q < D * D ? SA : S1; g[q * n1 + q] = v * s * s; b->x[o1(o) + q] = (q < D * D && q / D == q % D ? MA : 0) + (F > 0 ? e * s * gau() : 0); } }
}
static double Y[DX * NX];
static void share(bel *b) {                                  /* Y = L^-1 Cov(m, .), directions already certain dropped */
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
  const double B = b->B; double g[DX]; for (int i = 0; i < D; i++) { mn[i] /= B; for (int l = 0; l < D; l++) C[i * D + l] /= B * B; }
  for (int i = 0; i < D; i++) { double v = C[i * D + i], q = 1 + M_PI / 2 * v, e = 0, e2 = 0; g[i] = exp(-M_PI / 4 * mn[i] * mn[i] / q) / sqrt(q);
    for (int h = 0; h < 16; h++) { double y = erf(sqrt(M_PI) / 2 * (mn[i] + sqrt(v) * GX[h])); e += GW[h] * y; e2 += GW[h] * y * y; }
    mn[i] = B * erf(sqrt(M_PI) / 2 * mn[i] / sqrt(q)); g[i] = fmin(g[i], 1); C[i * D + i] = fmax((e2 - e * e) / (g[i] * g[i] + 1e-300), v); }
  for (int i = 0; i < D; i++) { x[i] = mn[i]; double *p = X + i * N, *t = T + i * N; SIMD for (int k = D; k < N; k++) p[k] = t[k] * g[i]; for (int l = 0; l < D; l++) p[l] = .5 * (C[i * D + l] + C[l * D + i]) * g[i] * g[l] * B * B; }
}
static double XI[Q][WX];                                     /* fixed points: mean 0, covariance I to rounding */
static void points(void) {
  S_[0] = 0x9E3779B97F4A7C15ull; S_[1] = 0xD1B54A32D192ED03ull; for (int i = 0; i < 50; i++) rnd(); static double C[WX][WX], G[WX][WX];
  for (int i = 0; i < Q; i += 2) for (int k = 0; k < W; k++) XI[i + 1][k] = -(XI[i][k] = gau());
  for (int k = 0; k < W; k++) for (int l = 0; l < W; l++) for (int i = 0; i < Q; i++) C[k][l] += XI[i][k] * XI[i][l] / Q;
  for (int k = 0; k < W; k++) for (int l = 0; l <= k; l++) { double t = C[k][l]; for (int j = 0; j < l; j++) t -= G[k][j] * G[l][j]; G[k][l] = k == l ? sqrt(t) : t / G[l][l]; }
  for (int i = 0; i < Q; i++) for (int k = 0; k < W; k++) { double t = XI[i][k]; for (int j = 0; j < k; j++) t -= G[k][j] * XI[i][j]; XI[i][k] = t / G[k][k]; }
}
static void down(int K, double *P, int n, const double *A, const double *H) {  /* P -= A' H for the n columns starting at A, H */
  for (int k = 0; k < K; k++) { const double *a = A + (long)k * N, *h = H + (long)k * N; for (int i = 0; i < n; i++) { double c = a[i], *p = P + i * n; SIMD for (int j = 0; j < n; j++) p[j] -= c * h[j]; } }
}
static double word(bel *b, int k0, int K, int y) {                          /* returns log forecast of y, then learns it */
  double *x = b->x, *X = b->X, z[WX], S[WX][WX], G[WX][WX], mu[WX] = {0}, V[WX][WX], tr = 0, py = 0, wt[Q]; static double H[WX * NX], A[WX * NX]; share(b);
  for (int k = 0; k < K; k++) { const int s = o2(k0 + k); double *h = H + (long)k * N, *g = g2(b, k0 + k), u[DX + 1]; z[k] = x[s + D]; memset(h, 0, 8 * N); memcpy(u, g + D * n2, 8 * n2);
    for (int d = 0; d < D; d++) { double *yy = Y + d * N, *p = X + d * N, r = x[s + d], v = yy[s + D]; for (int j = 0; j < D; j++) v += x[j] * yy[s + j]; SIMD for (int i = 0; i < N; i++) h[i] += r * p[i] + v * yy[i];
      z[k] += r * x[d] + p[s + d]; for (int i = 0; i < n2; i++) u[i] += r * p[s + i] + x[d] * g[d * n2 + i]; }
    memcpy(h + s, u, 8 * n2); }
  for (int k = 0; k < K; k++) for (int l = 0; l < K; l++) { const int sk = o2(k0 + k), sl = o2(k0 + l); double *h = H + (long)k * N, c = h[sl + D], *g = g2(b, k0 + k); for (int j = 0; j < D; j++) c += h[j] * x[sl + j] + h[sl + j] * x[j];
    for (int i = 0; i < D; i++) for (int j = 0; j < D; j++) { double r = 0; if (k == l) r = g[i * n2 + j]; else for (int d = 0; d < D; d++) r += Y[d * N + sk + i] * Y[d * N + sl + j]; c += r * X[i * N + j] + X[j * N + sk + i] * X[i * N + sl + j]; }
    S[k][l] = c; }
  for (int k = 0; k < K; k++) { tr += S[k][k]; for (int l = 0; l < k; l++) S[k][l] = S[l][k] = .5 * (S[k][l] + S[l][k]); }
  for (int k = 0; k < K; k++) for (int l = 0; l <= k; l++) { double t = S[k][l] + (k == l) * 1e-12 * (1 + tr); for (int j = 0; j < l; j++) t -= G[k][j] * G[l][j]; G[k][l] = k == l ? sqrt(fmax(t, 1e-14 * (1 + tr))) : t / G[l][l]; V[k][l] = 0; }
  for (int i = 0; i < Q; i++) { double u[WX], mx = -INFINITY, t = 0; for (int k = 0; k < K; k++) { double c = z[k]; for (int j = 0; j <= k; j++) c += G[k][j] * XI[i][j]; u[k] = c; if (c > mx) mx = c; } for (int k = 0; k < K; k++) t += exp(u[k] - mx); py += wt[i] = exp(u[y] - mx) / t / Q; }
  for (int i = 0; i < Q; i++) { double v = wt[i] / py; for (int k = 0; k < K; k++) { double e = v * XI[i][k]; mu[k] += e; SIMD for (int l = 0; l <= k; l++) V[k][l] += e * XI[i][l]; } }
  for (int k = 0; k < K; k++) for (int l = 0; l <= k; l++) V[l][k] = V[k][l] = (k == l) - (V[k][l] - mu[k] * mu[l]);
  for (int k = 0; k < K; k++) { double *h = H + (long)k * N, v = 1 / G[k][k]; for (int j = 0; j < k; j++) { double c = G[k][j], *o = H + (long)j * N; SIMD for (int i = 0; i < N; i++) h[i] -= c * o[i]; } SIMD for (int i = 0; i < N; i++) h[i] *= v; }
  memset(A, 0, 8L * K * N);
  for (int k = 0; k < K; k++) { double *a = A + (long)k * N; for (int l = 0; l < K; l++) { double c = V[k][l], *h = H + (long)l * N; SIMD for (int i = 0; i < N; i++) a[i] += c * h[i]; } double *h = H + (long)k * N; SIMD for (int i = 0; i < N; i++) x[i] += mu[k] * h[i]; }
  for (int k = 0; k < K; k++) { double *h = H + (long)k * N; for (int d = 0; d < D; d++) { double c = A[(long)k * N + d], *p = X + d * N; SIMD for (int i = 0; i < N; i++) p[i] -= c * h[i]; } }
  for (int o = 0; o < NT; o++) down(K, g1(b, o), n1, A + o1(o), H + o1(o)); for (int k = 0; k < WT; k++) down(K, g2(b, k), n2, A + o2(k), H + o2(k));
  return log(py);
}
static double learn(bel *B, int M, int k0, int K, int y) {    /* log forecast of the starts weighed by Bayes */
  double z0 = -INFINITY, z1 = -INFINITY;
  for (int i = 0; i < M; i++) { z0 = z0 > B[i].lw ? z0 + log1p(exp(B[i].lw - z0)) : B[i].lw + log1p(exp(z0 - B[i].lw)); B[i].lw += word(&B[i], k0, K, y); z1 = z1 > B[i].lw ? z1 + log1p(exp(B[i].lw - z1)) : B[i].lw + log1p(exp(z1 - B[i].lw)); }
  return z1 - z0;
}
int main(int c, char **v) {
  FILE *f = fopen(v[1], "rb"); int32_t h[2]; if (!f || fread(h, 4, 2, f) != 2) return 1; long n = (long)h[0] * h[1]; uint8_t *a = malloc(3 * n); double *tl = malloc(8 * n);
  if (fread(a, 1, 3 * n, f) != (size_t)(3 * n) || fread(tl, 8, n, f) != (size_t)n) return 1; uint8_t *w = a + n, *nw = w + n;
  D = atoi(v[2]); MA = atof(v[3]); double SA0 = atof(v[4]); S1 = atof(v[5]); int M = atoi(v[6]); long T = atol(v[7]); int Lv = atoi(v[8]); double B0 = atof(v[9]); int NB = atoi(v[10]); double SA2 = atof(v[11]); W = c > 12 ? atoi(v[12]) : 9; int NA = c > 13 ? atoi(v[13]) : 2; F = c > 14 ? atof(v[14]) : 0;
  NT = W + 3; WT = W + 2 * NA; n1 = D * D + D; n2 = D + 1; N = D + NT * n1 + WT * n2; if (D > DX || W > WX || N > NX || Lv > 64 || NA > 32) return 2; if (Lv > h[0]) Lv = h[0]; if (T > h[1]) T = h[1]; points();
  bel *B = malloc(M * sizeof *B); for (int i = 0; i < M; i++) { B[i].x = malloc(8 * N); B[i].X = malloc(8L * D * N); B[i].G = malloc(8 * gsz()); }
  const long MK[] = {1000, 3000, 10000, 30000}; double s[4] = {0}, wst[4] = {0}, fin[64], wB[64] = {0}; const char *nm = strrchr(v[1], '/'); clock_t t0 = clock();
  for (int l = 0; l < Lv; l++) {
    S_[0] = 0x9E3779B97F4A7C15ull * (l + 1); S_[1] = S_[0] ^ 0xD1B54A32D192ED03ull; for (int i = 0; i < 50; i++) rnd();
    for (int i = 0; i < M; i++) { SA = SA2 > 0 && i / NB % 2 ? SA2 : SA0; birth(&B[i]); B[i].B = B0 * (1 << i % NB); } double bits = 0; int m = 0;
    for (long t = 0; t < T; t++) { long q = l * (long)h[1] + t; int A = a[q], R = nw[q]; double lp = 0; if (A >= NA || (A && w[q] >= W)) return 3;
      if (A) lp += learn(B, M, 0, W, w[q]);
      for (int i = 0; i < M; i++) act(&B[i], A ? w[q] : W);
      lp += learn(B, M, W + 2 * A, 2, R); bits += (tl[q] - lp) / M_LN2;
      for (int i = 0; i < M; i++) act(&B[i], W + 1 + R);
      if (m < 4 && t + 1 == MK[m]) { s[m] += bits; if (bits > wst[m]) wst[m] = bits; m++; } }
    fin[l] = bits; double mx = -INFINITY, z = 0; for (int i = 0; i < M; i++) if (B[i].lw > mx) mx = B[i].lw; for (int i = 0; i < M; i++) z += exp(B[i].lw - mx); for (int i = 0; i < M; i++) wB[i] += exp(B[i].lw - mx) / z / Lv; }
  printf("%s v7 F=%g D=%d W=%d M=%d N=%d %.0f us/row |", nm ? nm + 1 : v[1], F, D, W, M, N, 1e6 * (clock() - t0) / CLOCKS_PER_SEC / Lv / T);
  for (int m = 0; m < 4 && MK[m] <= T; m++) printf(" %ldk %.0f (%.0f)", MK[m] / 1000, s[m] / Lv, wst[m]); printf(" | lives"); for (int l = 0; l < Lv; l++) printf(" %.0f", fin[l]); printf(" | final weight"); for (int i = 0; i < M; i++) printf(" %.2f", wB[i]); printf("\n"); return 0;
}

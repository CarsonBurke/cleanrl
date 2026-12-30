/* v12: as v11, but the inner points span the K - 1 score contrasts and not the K scores. Adding one number to every score changes
no chance, so a report says nothing about that direction; in v9 and v11 the frame put points along it and each report moved and
shrank it by accident (found by Astra). Here it is integrated by regression like every other idle direction. Below, text of v11.
v11: points only where a report is not linear, one layer further than v9. Symbol o acts through u = A_o m + c_o alone, D numbers.
Given m, (A_o, c_o, readout) and u are jointly Gaussian, so points are needed over (m, u), 2D dimensions, where v9 spread its cloud
over D^2 + 2D (24 at D = 4). Given (m, u) the maps, shifts and readout are integrated exactly by regression; their width off that
line cannot be lost to the cloud. Q points for m (whitened, in +- pairs), 2D for u at each (+-sqrt(D) along a random frame), 2K for
the K scores at each of those: mean and covariance exact at every layer, so averaged over its own forecast a report moves no mean
and total variance is kept, as in v9. Still exposed: the cloud over (m, u) and the inner frame. Nothing else differs from v9.
gcc -O3 -march=native -ffast-math -fno-finite-math-only -fopenmp-simd [-DW=12] -o belief_points_v12 belief_points_v11.c -lm
belief_points_v12 STREAM D MA SA S1 M ROWS LIVES L0 B0 NB SA2 F Q [CUT]   (CUT as v10, 0 = keep every version, the default) */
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
static float XI[NS][QX]; static double XD[NS][QX]; static void rot(double *R, int K); static double HM[W * W], HM2[4], RO[QX][W * W], RO2[QX][4], ROZ[QX][256];
static void points(int n) {                                   /* n = most coordinates ever used; the first k rows serve k */
  S_[0] = 0xA0761D6478BD642Full; S_[1] = 0xE7037ED1A0B428DBull; for (int i = 0; i < 50; i++) rnd(); static double X[NS][QX];
  for (int k = 0; k < n; k++) { for (int i = 0; i < Q; i += 2) X[k][i + 1] = -(X[k][i] = gau());
    for (int r = 0; r < 2; r++) for (int j = 0; j < k; j++) { double c = 0; for (int i = 0; i < Q; i++) c += X[k][i] * X[j][i]; c /= Q; for (int i = 0; i < Q; i++) X[k][i] -= c * X[j][i]; }
    double c = 0; for (int i = 0; i < Q; i++) c += X[k][i] * X[k][i]; c = sqrt(Q / c); for (int i = 0; i < Q; i++) XI[k][i] = XD[k][i] = X[k][i] *= c; }
  for (int i = 0; i < Q; i++) rot(ROZ[i], D); for (int i = 0; i < 2 * D * Q; i++) { rot(RO[i], W - 1); RO2[i][0] = 1; }
  for (int h = 0; h < 2; h++) { int K = h ? 2 : W; double *hm = h ? HM2 : HM; for (int j = 0; j < K - 1; j++) for (int k = 0; k < K; k++) hm[j * K + k] = k <= j ? 1 / sqrt((j + 1.0) * (j + 2)) : k == j + 1 ? -(j + 1) / sqrt((j + 1.0) * (j + 2)) : 0; }
}
#define KX W
#define EX (2 * KX)
static void rot(double *R, int K) { for (int k = 0; k < K; k++) { for (int j = 0; j < K; j++) R[k * K + j] = gau(); for (int r = 0; r < 2; r++) for (int l = 0; l < k; l++) { double c = 0; for (int j = 0; j < K; j++) c += R[k * K + j] * R[l * K + j]; for (int j = 0; j < K; j++) R[k * K + j] -= c * R[l * K + j]; }
    double c = 0; for (int j = 0; j < K; j++) c += R[k * K + j] * R[k * K + j]; c = 1 / sqrt(c); for (int j = 0; j < K; j++) R[k * K + j] *= c; } }
/* symbol o acts (o < 0: none, memory stays), then the report y among readout rows k0 .. k0+K-1 (K = 0: nothing is reported) */
#define PX 1024
static double step(bel *b, int o, int k0, int K, int y) {
  double *x = b->x, *P = b->P; int s[NS], n = 0; const int d2 = K * n2, nr = n1 + d2, K1 = K - 1, E = 2 * K1, Z = 2 * D; static double Y[NS * NN], A[NS * NN], V[NS * NS];
  for (int i = 0; i < D; i++) s[n++] = i; for (int j = 0; j < n1; j++) s[n++] = o1(o < 0 ? 0 : o) + j; for (int k = 0; k < K; k++) for (int j = 0; j < n2; j++) s[n++] = o2(k0 + k) + j;
  static double Lc[NS][NS];
  for (int k = 0; k < n; k++) { double *yy = Y + k * N; memcpy(yy, P + s[k] * N, 8 * N);
    for (int j = 0; j < k; j++) { double c = Y[j * N + s[k]], *q = Y + j * N; if (c != 0) SIMD for (int i = 0; i < N; i++) yy[i] -= c * q[i]; }
    double p = yy[s[k]], v = p > 1e-11 * P[s[k] * N + s[k]] && p > 1e-300 ? 1 / sqrt(p) : 0; SIMD for (int i = 0; i < N; i++) yy[i] *= v; }
  for (int k = 0; k < n; k++) for (int j = 0; j <= k; j++) Lc[k][j] = Y[j * N + s[k]];
  /* coordinates: xi (D, whitens m), then r = (eta: n1, whitens the map and shift given m; rho: d2, whitens the readout) */
  static double GG[QX][16][NS], mp[PX][16], base[PX][NS], g[PX][KX][NS], lw[PX][EX]; const double hh = sqrt(M_PI) / 2 / b->B, sz = sqrt(D), sc = sqrt(K1); double mx = -INFINITY;
  for (int q = 0; q < Q; q++) {
    double m[17], a[NS], H[16][NS], ub[16], S[16][16], (*G)[NS] = GG[q]; const double *rz = ROZ[q];
    for (int k = 0; k < n; k++) { double c = x[s[k]]; for (int l = 0; l <= k && l < D; l++) c += Lc[k][l] * XD[l][q]; if (k < D) m[k] = c; else a[k - D] = c; } m[D] = 1;
    for (int i = 0; i < D; i++) { memset(G[i], 0, 8 * n1); if (o < 0) continue; ub[i] = 0; for (int l = 0; l < n1; l++) H[i][l] = 0;
      for (int j = 0; j <= D; j++) { int r = j < D ? i * D + j : D * D + i; ub[i] += m[j] * a[r]; SIMD for (int l = 0; l <= r; l++) H[i][l] += m[j] * Lc[D + r][D + l]; } }
    if (o >= 0) for (int i = 0; i < D; i++) { double dg = 0; memcpy(G[i], H[i], 8 * n1); for (int l = 0; l < n1; l++) dg += H[i][l] * H[i][l];
      for (int j = 0; j < i; j++) { double c = 0; for (int l = 0; l < n1; l++) c += G[i][l] * G[j][l]; S[i][j] = c; SIMD for (int l = 0; l < n1; l++) G[i][l] -= c * G[j][l]; }
      double t = 0; for (int l = 0; l < n1; l++) t += G[i][l] * G[i][l]; double r = t > 1e-13 * dg && t > 1e-300 ? sqrt(t) : 0, v = r > 0 ? 1 / r : 0; S[i][i] = r; for (int l = 0; l < n1; l++) G[i][l] *= v; }
    for (int f = 0; f < Z; f++) { const int p = q * Z + f; double ze[16], R1[17], *bs = base[p];
      for (int i = 0; i < D; i++) ze[i] = (f & 1 ? -sz : sz) * rz[(f >> 1) * D + i];
      for (int i = 0; i < D; i++) { double t = m[i]; if (o >= 0) { t = ub[i]; for (int j = 0; j <= i; j++) t += S[i][j] * ze[j]; t = b->B * erf(hh * t); } R1[i] = mp[p][i] = t; } R1[D] = 1;
      memset(bs, 0, 8 * nr); for (int i = 0; i < D; i++) SIMD for (int l = 0; l < n1; l++) bs[l] += G[i][l] * ze[i];
      if (!K) continue;
      double T[KX][NS], C[KX][KX], zb[KX], z[KX][EX], mm[EX], t[EX] = {0};
      for (int k = 0; k < K; k++) { double *tk = T[k]; zb[k] = 0; memset(tk, 0, 8 * nr);
        for (int j = 0; j < n2; j++) { int r = n1 + k * n2 + j; double c = R1[j]; const double *lr = Lc[D + r] + D; zb[k] += c * a[r]; SIMD for (int l = 0; l <= r; l++) tk[l] += c * lr[l]; }
        for (int l = 0; l < n1; l++) zb[k] += tk[l] * bs[l];
        for (int i = 0; i < D; i++) { double c = 0; for (int l = 0; l < n1; l++) c += tk[l] * G[i][l]; SIMD for (int l = 0; l < n1; l++) tk[l] -= c * G[i][l]; } }
      double Tc[KX][NS], zc[KX]; const double *hm = K == KX ? HM : HM2;
      for (int j = 0; j < K1; j++) { memset(Tc[j], 0, 8 * nr); zc[j] = 0; for (int k = 0; k < K; k++) { double c = hm[j * K + k]; if (c == 0) continue; zc[j] += c * zb[k]; SIMD for (int l = 0; l < nr; l++) Tc[j][l] += c * T[k][l]; } }
      for (int k = 0; k < K1; k++) { double dg = 0, *gk = g[p][k]; memcpy(gk, Tc[k], 8 * nr); for (int l = 0; l < nr; l++) dg += gk[l] * gk[l];
        for (int j = 0; j < k; j++) { double c = 0; const double *gj = g[p][j]; for (int l = 0; l < nr; l++) c += gk[l] * gj[l]; C[k][j] = c; SIMD for (int l = 0; l < nr; l++) gk[l] -= c * gj[l]; }
        double u = 0; for (int l = 0; l < nr; l++) u += gk[l] * gk[l]; double r = u > 1e-13 * dg && u > 1e-300 ? sqrt(u) : 0, v = r > 0 ? 1 / r : 0; C[k][k] = r; for (int l = 0; l < nr; l++) gk[l] *= v; }
      const double *ro = K == KX ? RO[p] : RO2[p]; memset(z, 0, sizeof z);
      for (int k = 0; k < K1; k++) { double u[EX]; for (int e = 0; e < K1; e++) { double c = 0; for (int j = 0; j <= k; j++) c += C[k][j] * ro[e * K1 + j]; u[2 * e] = zc[k] + sc * c; u[2 * e + 1] = zc[k] - sc * c; }
        for (int i = 0; i < K; i++) { double c = hm[k * K + i]; SIMD for (int e = 0; e < E; e++) z[i][e] += c * u[e]; } }
      for (int e = 0; e < E; e++) mm[e] = z[0][e]; for (int k = 1; k < K; k++) SIMD for (int e = 0; e < E; e++) mm[e] = mm[e] > z[k][e] ? mm[e] : z[k][e];
      for (int k = 0; k < K; k++) SIMD for (int e = 0; e < E; e++) t[e] += exp(z[k][e] - mm[e]);
      SIMD for (int e = 0; e < E; e++) lw[p][e] = z[y][e] - mm[e] - log(t[e]);
      for (int e = 0; e < E; e++) if (lw[p][e] > mx) mx = lw[p][e]; } }
  const int NP = Q * Z; double mu[NS] = {0}, mm[16] = {0}, C[16][NS] = {{0}}, CM[16][16] = {{0}}, lpy = 0, tot = 0; memset(V, 0, 8L * n * n);
  if (K) { for (int p = 0; p < NP; p++) for (int e = 0; e < E; e++) tot += lw[p][e] = exp(lw[p][e] - mx); lpy = mx + log(tot / (NP * E)); }
  for (int q = 0; q < Q; q++) { double wq = 0;
    for (int f = 0; f < Z; f++) { const int p = q * Z + f; double w0 = K ? 0 : 1.0 / NP, ub[NS], *bs = base[p], a[NS] = {0};
      if (K) { const double *ro = K == KX ? RO[p] : RO2[p]; double e1[KX] = {0}, E2[KX][KX] = {{0}}, GE[KX][NS];
        for (int e = 0; e < E; e++) { double w = lw[p][e] / tot, sg = e & 1 ? -sc : sc; const double *r = ro + (e >> 1) * K1; w0 += w; for (int j = 0; j < K1; j++) { e1[j] += w * sg * r[j]; for (int l = 0; l < K1; l++) E2[j][l] += w * K1 * r[j] * r[l]; } }
        for (int j = 0; j < K1; j++) { E2[j][j] -= w0; SIMD for (int l = 0; l < nr; l++) a[l] += e1[j] * g[p][j][l]; }
        for (int j = 0; j < K1; j++) { memset(GE[j], 0, 8 * nr); for (int i = 0; i < K1; i++) { double c = E2[j][i]; SIMD for (int l = 0; l < nr; l++) GE[j][l] += c * g[p][i][l]; } }
        for (int r = 0; r < nr; r++) { double *vv = V + (D + r) * n + D; for (int j = 0; j < K1; j++) { double c = GE[j][r]; const double *gj = g[p][j]; SIMD for (int l = 0; l <= r; l++) vv[l] += c * gj[l]; } } }
      wq += w0; for (int l = 0; l < nr; l++) ub[l] = w0 * bs[l] + a[l];
      for (int k = 0; k < D; k++) { double c = w0 * XD[k][q]; mu[k] += c; for (int l = 0; l <= k; l++) V[k * n + l] += c * XD[l][q]; }
      for (int r = 0; r < nr; r++) { double *vv = V + (D + r) * n, c = bs[r], d = a[r]; mu[D + r] += ub[r]; for (int k = 0; k < D; k++) vv[k] += ub[r] * XD[k][q]; if (c != 0 || d != 0) SIMD for (int l = 0; l <= r; l++) vv[D + l] += c * ub[l] + d * bs[l]; }
      for (int i = 0; i < D; i++) { double c = mp[p][i]; mm[i] += w0 * c; for (int k = 0; k < D; k++) C[i][k] += w0 * c * XD[k][q]; SIMD for (int l = 0; l < nr; l++) C[i][D + l] += c * ub[l]; for (int l = 0; l < D; l++) CM[i][l] += w0 * c * mp[p][l]; } }
    for (int i = 0; i < D; i++) for (int r = 0; r < n1; r++) { double c = wq * GG[q][i][r], *vv = V + (D + r) * n + D; SIMD for (int l = 0; l <= r; l++) vv[l] -= c * GG[q][i][l]; } }
  if (K) { for (int a = D; a < n; a++) V[a * n + a] += 1;
    for (int k = 0; k < n; k++) for (int l = 0; l <= k; l++) V[l * n + k] = V[k * n + l] = (k == l) - (V[k * n + l] - mu[k] * mu[l]); }
  for (int i = 0; i < D; i++) { for (int k = 0; k < n; k++) C[i][k] -= mm[i] * mu[k]; for (int l = 0; l < D; l++) CM[i][l] -= mm[i] * mm[l]; }
  if (K) { memset(A, 0, 8L * n * N); for (int k = 0; k < n; k++) { double *a = A + k * N; for (int l = 0; l < n; l++) { double c = V[k * n + l], *q = Y + l * N; SIMD for (int i = 0; i < N; i++) a[i] += c * q[i]; } double c = mu[k], *q = Y + k * N; SIMD for (int i = 0; i < N; i++) x[i] += c * q[i]; }
    for (int i = D; i < N; i++) { double *p = P + i * N; for (int k = 0; k < n; k++) { double c = A[k * N + i], *q = Y + k * N; if (c != 0) SIMD for (int j = D; j < N; j++) p[j] -= c * q[j]; } } }
  for (int i = 0; i < D; i++) { double *p = P + i * N; memset(p, 0, 8 * N); for (int k = 0; k < n; k++) { double c = C[i][k], *q = Y + k * N; SIMD for (int j = D; j < N; j++) p[j] += c * q[j]; } for (int j = D; j < N; j++) P[j * N + i] = p[j]; x[i] = mm[i]; }
  for (int i = 0; i < D; i++) for (int l = 0; l < D; l++) P[i * N + l] = CM[i][l];
  return lpy;
}
static double CUT = 0; static long steps;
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
  n1 = D * D + D; n2 = D + 1; N = D + NT * n1 + WT * n2; int nm = D + n1 + W * n2; if (N > NN || nm > NS || Q > QX || Q < 4 * D || 2 * D * Q > 1024 || Q % 2 || D > 16) return 2; if (T > h[1]) T = h[1]; if (L0 + Lv > h[0]) Lv = h[0] - L0; points(D);
  bel *B = malloc(M * sizeof *B); for (int i = 0; i < M; i++) { B[i].x = malloc(8 * N); B[i].P = malloc(8L * N * N); }
  const long MK[] = {1000, 3000, 10000, 30000}; clock_t t0 = clock(); const char *nam = strrchr(v[1], '/');
  for (int l = L0; l < L0 + Lv; l++) {
    S_[0] = 0x9E3779B97F4A7C15ull * (l + 1); S_[1] = S_[0] ^ 0xD1B54A32D192ED03ull; for (int i = 0; i < 50; i++) rnd();
    for (int i = 0; i < M; i++) { SA = SA2 > 0 && i / NB % 2 ? SA2 : SA0; birth(&B[i]); B[i].B = B0 * (1 << i % NB); } double bits = 0; int m = 0, last = -1;
    printf("%s v12 F=%g D=%d Q=%d life %d |", nam ? nam + 1 : v[1], F, D, Q, l);
    for (long t = 0; t < T; t++) { long q = l * (long)h[1] + t; int A = a[q], R = nw[q]; double lp = 0;
      if (A) lp += learn(B, M, last, 0, W, w[q]); else learn(B, M, last, 0, 0, 0);
      lp += learn(B, M, A ? w[q] : W, W + 2 * A, 2, R); last = W + 1 + R; bits += (tl[q] - lp) / M_LN2;
      if (m < 4 && t + 1 == MK[m]) { printf(" %.1f", bits); m++; } }
    double mx = -INFINITY, z = 0; for (int i = 0; i < M; i++) if (B[i].lw > mx) mx = B[i].lw; for (int i = 0; i < M; i++) z += exp(B[i].lw - mx); printf(" | weight"); for (int i = 0; i < M; i++) printf(" %.2f", exp(B[i].lw - mx) / z); printf(" | versions carried %.2f | %.0f us/row\n", steps / 2.0 / T / (l - L0 + 1), 1e6 * (clock() - t0) / CLOCKS_PER_SEC / (l - L0 + 1) / T); fflush(stdout);
  }
  return 0;
}

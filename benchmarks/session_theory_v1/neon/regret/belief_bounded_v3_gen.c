/* Generalized exact copy of lead's belief_bounded_v3.c (NEVER edits belief_bounded_v3.c).
   Parameterizes W and NT, dynamically allocates T, H, HG (lifting the 1024 limit for wide8 D=8 where N=2411!),
   exploits P symmetry (~2x faster, mathematically identical), and supports [L_start L_count] life splitting.
   Compile: gcc -O3 -march=native -fopenmp-simd -o /var/tmp/oab/neon/belief_bounded_v3_gen belief_bounded_v3_gen.c -lm
   Usage:   belief_bounded_v3_gen STREAM W NT D MA SA S1 M ROWS L_START L_COUNT B0 NB [SA2]
*/
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define Q 256
#define MAXW 32
static int W, NT, D, N;
static double SA, S1, MA;
static const double GX[16] = {-6.630878198393129,-5.472225705949343,-4.492955302520011,-3.600873624171549,-2.760245047630701,-1.951980345716333,-1.163829100554965,-0.3867606045005574,0.3867606045005574,1.163829100554965,1.951980345716333,2.760245047630701,3.600873624171549,4.492955302520011,5.472225705949343,6.630878198393129},
                    GW[16] = {1.497814723161841e-10,1.309473216286817e-07,1.530003216248732e-05,0.0005259849265739087,0.007266937601184749,0.04728475235401406,0.1583383727509497,0.286568521238012,0.286568521238012,0.1583383727509497,0.04728475235401406,0.007266937601184749,0.0005259849265739087,1.530003216248732e-05,1.309473216286817e-07,1.497814723161841e-10};

typedef struct { double *x, *P, lw, B; } bel;
static double *BUF_T, *BUF_H, *BUF_HG;
static double XI[Q][MAXW];

static inline int iA(int o, int i, int j) { return D + o * (D * D + D) + i * D + j; }
static inline int iC(int o, int i) { return D + o * (D * D + D) + D * D + i; }
static inline int iR(int k, int j) { return D + NT * (D * D + D) + k * (D + 1) + j; }

static uint64_t S_[2];
static double rnd(void) { uint64_t a = S_[0], b = S_[1]; S_[0] = b; a ^= a << 23; S_[1] = a ^ b ^ (a >> 17) ^ (b >> 26); return ((S_[1] + b) >> 11) * 0x1.0p-53; }
static double gau(void) { return sqrt(-2 * log(rnd() + 1e-300)) * cos(2 * M_PI * rnd()); }
static double now_sec(void) { struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts); return ts.tv_sec + 1e-9 * ts.tv_nsec; }
static int cmp_d(const void *a, const void *b) { double d = *(const double *)a - *(const double *)b; return d < 0 ? -1 : d > 0; }

static void points(void) {
  S_[0] = 0x9E3779B97F4A7C15ull; S_[1] = 0xD1B54A32D192ED03ull; for (int i = 0; i < 50; i++) rnd();
  for (int i = 0; i < Q; i += 2) for (int k = 0; k < W; k++) XI[i + 1][k] = -(XI[i][k] = gau());
  double C[MAXW][MAXW] = {{0}}, G[MAXW][MAXW] = {{0}};
  for (int k = 0; k < W; k++) for (int l = 0; l < W; l++) for (int i = 0; i < Q; i++) C[k][l] += XI[i][k] * XI[i][l] / Q;
  for (int k = 0; k < W; k++) for (int l = 0; l <= k; l++) {
    double t = C[k][l]; for (int j = 0; j < l; j++) t -= G[k][j] * G[l][j];
    G[k][l] = k == l ? sqrt(t) : t / G[l][l];
  }
  for (int i = 0; i < Q; i++) for (int k = 0; k < W; k++) {
    double t = XI[i][k]; for (int j = 0; j < k; j++) t -= G[k][j] * XI[i][j];
    XI[i][k] = t / G[k][k];
  }
}

static void birth(bel *b) {
  memset(b->x, 0, 8L * N); memset(b->P, 0, 8L * N * N); b->lw = 0;
  for (int i = D; i < N; i++) b->P[(long)i * N + i] = S1 * S1;
  for (int o = 0; o < NT; o++) for (int i = 0; i < D; i++) for (int j = 0; j < D; j++) {
    int q = iA(o, i, j); b->x[q] = MA * (i == j); b->P[(long)q * N + q] = SA * SA;
  }
  for (int k = 0; k < W; k++) for (int j = 0; j < D; j++) b->x[iR(k, j)] = S1 * gau();
}

static void act(bel *b, int o) {
  double *x = b->x, *P = b->P, mn[16], C[256], *T = BUF_T;
  for (int i = 0; i < D; i++) {
    double *t = T + (long)i * N; memcpy(t, P + (long)iC(o, i) * N, 8L * N); mn[i] = x[iC(o, i)];
    for (int j = 0; j < D; j++) {
      int q = iA(o, i, j); double a = x[q], m = x[j], *pm = P + (long)j * N, *pa = P + (long)q * N;
      mn[i] += a * m + pa[j];
      #pragma omp simd
      for (int k = 0; k < N; k++) t[k] += a * pm[k] + m * pa[k];
    }
  }
  for (int i = 0; i < D; i++) for (int l = 0; l < D; l++) {
    double s = T[(long)i * N + iC(o, l)];
    for (int j = 0; j < D; j++) { int q = iA(o, l, j); s += T[(long)i * N + j] * x[q] + T[(long)i * N + q] * x[j]; }
    for (int j = 0; j < D; j++) for (int k = 0; k < D; k++)
      s += P[(long)iA(o, i, j) * N + iA(o, l, k)] * P[(long)j * N + k] + P[(long)iA(o, i, j) * N + k] * P[(long)j * N + iA(o, l, k)];
    C[i * D + l] = s;
  }
  const double B = b->B;
  for (int i = 0; i < D; i++) { mn[i] /= B; for (int l = 0; l < D; l++) C[i * D + l] /= B * B; }
  double g[16];
  for (int i = 0; i < D; i++) {
    double v = C[i * D + i], q = 1 + M_PI / 2 * v, e = 0, e2 = 0;
    g[i] = exp(-M_PI / 4 * mn[i] * mn[i] / q) / sqrt(q);
    for (int h = 0; h < 16; h++) { double y = erf(sqrt(M_PI) / 2 * (mn[i] + sqrt(v) * GX[h])); e += GW[h] * y; e2 += GW[h] * y * y; }
    mn[i] = B * erf(sqrt(M_PI) / 2 * mn[i] / sqrt(q)); g[i] = fmin(g[i], 1);
    C[i * D + i] = fmax((e2 - e * e) / (g[i] * g[i] + 1e-300), v);
  }
  for (int i = 0; i < D; i++) {
    double *t = T + (long)i * N, gi = g[i];
    #pragma omp simd
    for (int k = 0; k < N; k++) t[k] *= gi;
    for (int l = 0; l < D; l++) C[i * D + l] *= gi * g[l] * B * B;
  }
  for (int i = 0; i < D; i++) {
    x[i] = mn[i]; double *pi = P + (long)i * N, *ti = T + (long)i * N;
    for (int k = D; k < N; k++) pi[k] = P[(long)k * N + i] = ti[k];
    for (int l = 0; l < D; l++) pi[l] = 0.5 * (C[i * D + l] + C[l * D + i]);
  }
}

static void soft(const double *z, double *p) {
  double mx = z[0], s = 0; for (int k = 1; k < W; k++) if (z[k] > mx) mx = z[k];
  for (int k = 0; k < W; k++) s += p[k] = exp(z[k] - mx);
  for (int k = 0; k < W; k++) p[k] /= s;
}

static double word(bel *b, int y) {
  double *x = b->x, *P = b->P, z[MAXW], S[MAXW * MAXW], *H = BUF_H, *HG = BUF_HG;
  for (int k = 0; k < W; k++) {
    double *h = H + (long)k * N; int bk = iR(k, D); memcpy(h, P + (long)bk * N, 8L * N); z[k] = x[bk];
    for (int j = 0; j < D; j++) {
      int q = iR(k, j); double r = x[q], m = x[j], *pm = P + (long)j * N, *pr = P + (long)q * N;
      z[k] += r * m + pr[j];
      #pragma omp simd
      for (int i = 0; i < N; i++) h[i] += r * pm[i] + m * pr[i];
    }
  }
  for (int k = 0; k < W; k++) for (int l = 0; l < W; l++) {
    double s = H[(long)k * N + iR(l, D)];
    for (int j = 0; j < D; j++) s += H[(long)k * N + j] * x[iR(l, j)] + H[(long)k * N + iR(l, j)] * x[j];
    for (int i = 0; i < D; i++) for (int j = 0; j < D; j++)
      s += P[(long)iR(k, i) * N + iR(l, j)] * P[(long)i * N + j] + P[(long)iR(k, i) * N + j] * P[(long)i * N + iR(l, j)];
    S[k * W + l] = s;
  }
  for (int k = 0; k < W; k++) for (int l = 0; l < k; l++) S[k * W + l] = S[l * W + k] = 0.5 * (S[k * W + l] + S[l * W + k]);
  double G[MAXW][MAXW] = {{0}}, tr = 0, mu[MAXW] = {0}, V[MAXW][MAXW] = {{0}}, py = 0, wt[Q];
  for (int k = 0; k < W; k++) tr += S[k * W + k];
  for (int k = 0; k < W; k++) for (int l = 0; l <= k; l++) {
    double t = S[k * W + l] + (k == l) * 1e-12 * (1 + tr);
    for (int j = 0; j < l; j++) t -= G[k][j] * G[l][j];
    G[k][l] = k == l ? sqrt(fmax(t, 1e-14 * (1 + tr))) : t / G[l][l];
  }
  for (int i = 0; i < Q; i++) {
    double u[MAXW], p[MAXW];
    for (int k = 0; k < W; k++) { u[k] = z[k]; for (int j = 0; j <= k; j++) u[k] += G[k][j] * XI[i][j]; }
    soft(u, p); py += wt[i] = p[y] / Q;
  }
  for (int i = 0; i < Q; i++) {
    double v = wt[i] / py;
    for (int k = 0; k < W; k++) { mu[k] += v * XI[i][k]; for (int l = 0; l <= k; l++) V[k][l] += v * XI[i][k] * XI[i][l]; }
  }
  for (int k = 0; k < W; k++) for (int l = 0; l <= k; l++) V[l][k] = V[k][l] = (k == l) - (V[k][l] - mu[k] * mu[l]);
  for (int k = 0; k < W; k++) {
    double *h = H + (long)k * N, v = 1 / G[k][k];
    for (int j = 0; j < k; j++) { double g = G[k][j], *o = H + (long)j * N;
      #pragma omp simd
      for (int i = 0; i < N; i++) h[i] -= g * o[i]; }
    #pragma omp simd
    for (int i = 0; i < N; i++) h[i] *= v;
  }
  memset(HG, 0, 8L * W * N);
  for (int k = 0; k < W; k++) for (int l = 0; l < W; l++) {
    double g = V[k][l], *o = HG + (long)k * N, *h = H + (long)l * N;
    #pragma omp simd
    for (int i = 0; i < N; i++) o[i] += g * h[i];
  }
  for (int k = 0; k < W; k++) {
    double mk = mu[k], *h = H + (long)k * N;
    #pragma omp simd
    for (int i = 0; i < N; i++) x[i] += mk * h[i];
  }
  for (int i = 0; i < N; i++) {
    double *q = P + (long)i * N;
    for (int k = 0; k < W; k++) {
      double g = HG[(long)k * N + i], *h = H + (long)k * N;
      #pragma omp simd
      for (int j = i; j < N; j++) q[j] -= g * h[j];
    }
  }
  for (int i = 0; i < N; i++) {
    double *qi = P + (long)i * N;
    for (int j = i + 1; j < N; j++) P[(long)j * N + i] = qi[j];
  }
  return log(py);
}

int main(int c, char **v) {
  FILE *f = fopen(v[1], "rb"); int32_t h[2]; if (!f || fread(h, 4, 2, f) != 2) return 1;
  long n = (long)h[0] * h[1]; uint8_t *a = malloc(3 * n); double *tl = malloc(8 * n);
  if (fread(a, 1, 3 * n, f) != (size_t)(3 * n) || fread(tl, 8, n, f) != (size_t)n) return 1;
  fclose(f);
  uint8_t *w = a + n, *nw = w + n;
  W = atoi(v[2]); NT = atoi(v[3]); D = atoi(v[4]); MA = atof(v[5]); SA = atof(v[6]); S1 = atof(v[7]);
  int M = atoi(v[8]); long T = atol(v[9]); if (T > h[1]) T = h[1];
  int l0 = atoi(v[10]), Lv = atoi(v[11]); if (l0 + Lv > h[0]) Lv = h[0] - l0;
  double B0 = atof(v[12]); int NB = atoi(v[13]); double SA2 = (c > 14) ? atof(v[14]) : 0.0, SA0 = SA;
  int NG = SA2 > 0 ? 2 * NB : NB; double wB[16] = {0};

  points();
  N = D + NT * (D * D + D) + W * (D + 1);
  BUF_T = malloc(8L * D * N); BUF_H = malloc(8L * W * N); BUF_HG = malloc(8L * W * N);
  bel *B = malloc(M * sizeof *B);
  for (int i = 0; i < M; i++) { B[i].x = malloc(8L * N); B[i].P = malloc(8L * N * N); }

  const long MK[] = {1000, 3000, 10000, 30000};
  double *bm[4]; for (int k = 0; k < 4; k++) bm[k] = calloc(Lv, sizeof(double));
  int passed_tok = W, nw_base = W + 1;
  double t0 = now_sec();

  for (int idx = 0; idx < Lv; idx++) {
    int l = l0 + idx;
    S_[0] = 0x9E3779B97F4A7C15ull * (l + 1); S_[1] = S_[0] ^ 0xD1B54A32D192ED03ull; for (int i = 0; i < 50; i++) rnd();
    for (int i = 0; i < M; i++) { SA = SA2 > 0 && (i / NB) % 2 ? SA2 : SA0; birth(&B[i]); B[i].B = B0 * (1 << (i % NB)); }
    double n1[2] = {0}, nk[2] = {0}, bits = 0; int m = 0;
    for (long t = 0; t < T; t++) {
      long q = l * (long)h[1] + t; int A = a[q], R = nw[q]; double lp = 0;
      if (A) {
        double z0 = -INFINITY, z1 = -INFINITY;
        for (int i = 0; i < M; i++) {
          z0 = z0 > B[i].lw ? z0 + log1p(exp(B[i].lw - z0)) : B[i].lw + log1p(exp(z0 - B[i].lw));
          B[i].lw += word(&B[i], w[q]);
          z1 = z1 > B[i].lw ? z1 + log1p(exp(B[i].lw - z1)) : B[i].lw + log1p(exp(z1 - B[i].lw));
        }
        lp = z1 - z0;
      }
      lp += log((R ? nk[A] + 0.5 : n1[A] - nk[A] + 0.5) / (n1[A] + 1)); n1[A]++; nk[A] += R;
      bits += (tl[q] - lp) / M_LN2;
      for (int i = 0; i < M; i++) { act(&B[i], A ? w[q] : passed_tok); act(&B[i], nw_base + R); }
      if (m < 4 && t + 1 == MK[m]) { bm[m][idx] = bits; m++; }
    }
    double mx = -INFINITY, z = 0; for (int i = 0; i < M; i++) if (B[i].lw > mx) mx = B[i].lw;
    for (int i = 0; i < M; i++) z += exp(B[i].lw - mx);
    for (int i = 0; i < M; i++) wB[i % NG] += exp(B[i].lw - mx) / z / Lv;
  }
  double elap = now_sec() - t0;
  printf("[v3_gen %s W=%d NT=%d D=%d M=%d N=%d L=%d..%d] %.2fs (%.1f us/row) | mean/med/max:",
         v[1] + (strlen(v[1]) > 22 ? strlen(v[1]) - 22 : 0), W, NT, D, M, N, l0, l0 + Lv - 1, elap, 1e6 * elap / ((double)Lv * T));
  for (int k = 0; k < 4 && MK[k] <= T; k++) {
    double s = 0; double *arr = malloc(Lv * sizeof(double));
    for (int i = 0; i < Lv; i++) { s += bm[k][i]; arr[i] = bm[k][i]; }
    qsort(arr, Lv, sizeof(double), cmp_d);
    double med = (Lv % 2 == 0) ? 0.5 * (arr[Lv / 2 - 1] + arr[Lv / 2]) : arr[Lv / 2];
    printf(" %ldk:%.1f/%.1f/%.1f", MK[k] / 1000, s / Lv, med, arr[Lv - 1]);
    free(arr);
  }
  printf(" | wB:"); for (int i = 0; i < NG; i++) printf(" %.2f", wB[i]);
  printf(" | fin:");
  int last_k = 0; while (last_k + 1 < 4 && MK[last_k + 1] <= T) last_k++;
  for (int i = 0; i < Lv; i++) printf(" %.1f", bm[last_k][i]);
  printf("\n");
  return 0;
}

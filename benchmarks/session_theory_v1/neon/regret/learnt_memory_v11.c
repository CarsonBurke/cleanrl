/* v10 with contents that can be told apart (prior by Astra after 396). Contents = the start and one name per symbol.
Ingredients of what a symbol makes of a content: the content itself, the symbol's own name, all other names together.
Any nonempty choice of these three is equally likely (7), one choice per symbol for every content; each chosen kind has
weight 1, `others` spread evenly. The prior cannot tell unrelated names apart. Keep and overwrite have 1/7 each.
Same running belief as v10 (one row at a time, no record, no fade). Dirichlets are stored as mean + size so that
mixing beliefs is a weighted sum. Chances below 1e-12 (content) and 1e-7 (parent) are dropped.
gcc -O3 -march=native -fopenmp-simd -o learnt_memory_v11 learnt_memory_v11.c -lm
learnt_memory_v11 SEED T LIVES act|watch|pair     (pair: act, with only keep and own name allowed, the class v8 sums exactly) */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#define W 9
#define O (2 + 2 * W)
#define M 256
static const double QH = .3, SHOW = .3, REP[2] = {.02, .03}, VAL[3] = {0, 1, 1 / .3};
static const long MARK[] = {1000, 3000, 10000, 30000, 100000, 300000};
static uint64_t S[2];
static double rnd(void) {
  uint64_t a = S[0], b = S[1]; S[0] = b; a ^= a << 23; S[1] = a ^ b ^ (a >> 17) ^ (b >> 26);
  return ((S[1] + b) >> 11) * 0x1.0p-53;
}
static double cut(double d) { return d < 0 ? 0 : d > 1 ? 1 : d; }
static void best(double *ds) {
  double h[3] = {0}, b[3] = {QH, 1, 0};
  for (int it = 0; it < 400000; it++) {
    double v[3];
    for (int i = 0; i < 3; i++) {
      double q0 = (1 - REP[0]) * h[i] + REP[0] * h[0], st = i ? h[i] : (1 - SHOW) * h[0] + SHOW * (QH * h[1] + (1 - QH) * h[2]);
      double d = .1 + .8 * b[i] + (1 - REP[1]) * st + REP[1] * h[0] - q0;
      ds[i] = d; v[i] = q0 + (d <= 0 ? 0 : d >= 1 ? d - .5 : .5 * d * d);
    }
    double v0 = v[0]; for (int i = 0; i < 3; i++) h[i] = .5 * h[i] + .5 * (v[i] - v0);
  }
}
static void solve(int n, int m, double *A, double *B) {      /* A n x n, B n x m, partial pivoting, B <- A^-1 B */
  for (int c = 0; c < n; c++) {
    int p = c; for (int i = c + 1; i < n; i++) if (fabs(A[i * n + c]) > fabs(A[p * n + c])) p = i;
    if (p != c) { for (int j = 0; j < n; j++) { double t = A[c * n + j]; A[c * n + j] = A[p * n + j]; A[p * n + j] = t; }
      for (int j = 0; j < m; j++) { double t = B[c * m + j]; B[c * m + j] = B[p * m + j]; B[p * m + j] = t; } }
    for (int i = 0; i < n; i++) if (i != c) {
      double f = A[i * n + c] / A[c * n + c]; if (f == 0) continue;
      for (int j = c; j < n; j++) A[i * n + j] -= f * A[c * n + j];
      for (int j = 0; j < m; j++) B[i * m + j] -= f * B[c * m + j];
    }
  }
  for (int i = 0; i < n; i++) for (int j = 0; j < m; j++) B[i * m + j] /= A[i * n + i];
}
#define KM 13
static double TR[3][W];
#define NT 12
#define NS 7
#define K1 (KM + 1)
typedef struct { double m[K1], A, sq; } dir;                 /* mean, size, sum of squared means */
typedef struct { dir D[NT][NS][KM]; double q[NT][NS], em[KM][W]; } facts;
static facts F_[2][KM], *F = F_[0], *G = F_[1]; static const int K = KM, nS = NS; static double p[KM];
static inline void mix(int n, const double *w, const dir **c, dir *o) { /* one Dirichlet with the mixture's mean and spread */
  double m[K1] = {0}, e2 = 0, sq = 0, mA = 0;
  for (int i = 0; i < n; i++) { const double v = w[i], *x = c[i]->m; e2 += v * (c[i]->A * c[i]->sq + 1) / (c[i]->A + 1); mA += v * c[i]->A;
    #pragma omp simd
    for (int k = 0; k < K1; k++) m[k] += v * x[k]; }
  #pragma omp simd reduction(+:sq)
  for (int k = 0; k < K1; k++) sq += m[k] * m[k];
  memcpy(o->m, m, sizeof m); o->sq = sq; o->A = e2 - sq > 1e-14 && 1 - e2 > 1e-14 ? (1 - e2) / (e2 - sq) : mA;
}
static void add(const dir *a, int j, dir *o) { double A = a->A + 1, sq = 0; for (int k = 0; k < K1; k++) { o->m[k] = (a->m[k] * a->A + (k == j)) / A; sq += o->m[k] * o->m[k]; } o->A = A; o->sq = sq; }
static void see_word(int w, double *lik) {
  double z = 0; for (int i = 0; i < K; i++) if (p[i] > 0) { double a = 0; for (int v = 0; v < W; v++) a += F[i].em[i][v]; p[i] *= F[i].em[i][w] / a; F[i].em[i][w] += 1; z += p[i]; }
  for (int i = 0; i < K; i++) p[i] /= z; *lik *= z;
}
static void effect(int t) {
  static double z[KM][KM], eS[KM][KM][NS]; double pn[KM] = {0}, t0 = 0;
  for (int i = 0; i < K; i++) if (p[i] > 0) for (int j = 0; j < K; j++) { z[i][j] = 0;
    for (int S = 0; S < nS; S++) { dir *d = &F[i].D[t][S][i]; double e = F[i].q[t][S] * (d->m[j] + (i == j) * d->m[K]); eS[i][j][S] = e; z[i][j] += e; }
    pn[j] += p[i] * z[i][j]; }
  for (int j = 0; j < K; j++) {
    if (pn[j] < 1e-12) { pn[j] = 0; continue; }
    int nl = 0, li[KM]; double w[KM], tw = 0; for (int i = 0; i < K; i++) if (p[i] > 0) { double v = p[i] * z[i][j] / pn[j]; if (v > 1e-7) { li[nl] = i; w[nl++] = v; tw += v; } } for (int x = 0; x < nl; x++) w[x] /= tw;
    if (nl == 1) G[j] = F[li[0]];
    else {
      for (int u = 0; u < NT; u++) if (u != t) for (int S = 0; S < nS; S++) {
        double q = 0, wt[KM]; for (int x = 0; x < nl; x++) q += wt[x] = w[x] * F[li[x]].q[u][S]; G[j].q[u][S] = q;
        if (S < 2 || q < 1e-250) { memcpy(G[j].D[u][S], F[li[0]].D[u][S], sizeof G[j].D[u][S]); continue; }  /* sets 0, 1 have one ingredient: nothing to learn */
        for (int x = 0; x < nl; x++) wt[x] /= q;
        for (int r = 0; r < K; r++) { const dir *c[KM]; for (int x = 0; x < nl; x++) c[x] = &F[li[x]].D[u][S][r]; mix(nl, wt, c, &G[j].D[u][S][r]); }
      }
      for (int c = 0; c < K; c++) { double m[W] = {0}, e2 = 0, m2 = 0, mA = 0; for (int x = 0; x < nl; x++) { double *e = F[li[x]].em[c], A = 0; for (int v = 0; v < W; v++) A += e[v]; mA += w[x] * A; for (int v = 0; v < W; v++) { m[v] += w[x] * e[v] / A; e2 += w[x] * e[v] * (e[v] + 1) / (A * (A + 1)); } }
        for (int v = 0; v < W; v++) m2 += m[v] * m[v]; double A = e2 - m2 > 1e-14 ? (1 - e2) / (e2 - m2) : mA; for (int v = 0; v < W; v++) G[j].em[c][v] = A * m[v]; }
    }
    for (int S = 0; S < nS; S++) {                          /* the symbol that acted: row li -> column j is evidence */
      double q = 0, wt[2 * KM]; for (int x = 0; x < nl; x++) q += w[x] * eS[li[x]][j][S] / z[li[x]][j]; G[j].q[t][S] = q;
      if (S < 2 || q < 1e-250) { memcpy(G[j].D[t][S], F[li[0]].D[t][S], sizeof G[j].D[t][S]); continue; }
      for (int r = 0; r < K; r++) { const dir *c[2 * KM]; dir two[2]; int n = 0;
        for (int x = 0; x < nl; x++) { int i = li[x]; double v = w[x] * eS[i][j][S] / z[i][j] / q; const dir *d = &F[i].D[t][S][r]; if (v <= 0) continue;
          if (r != i) { c[n] = d; wt[n++] = v; }
          else { double a = d->m[j], b = i == j ? d->m[K] : 0; if (a > 0) { add(d, j, &two[0]); c[n] = &two[0]; wt[n++] = v * a / (a + b); } if (b > 0) { add(d, K, &two[1]); c[n] = &two[1]; wt[n++] = v * b / (a + b); } } }
        if (n == 1) G[j].D[t][S][r] = *c[0]; else mix(n, wt, c, &G[j].D[t][S][r]); }
    }
  }
  facts *h = F; F = G; G = h; for (int j = 0; j < K; j++) t0 += pn[j]; for (int j = 0; j < K; j++) p[j] = pn[j] / t0;
}
static void mean_map(int t, double M_[KM][KM]) {
  memset(M_, 0, sizeof(double) * KM * KM);
  for (int i = 0; i < K; i++) if (p[i] > 1e-9) for (int S = 0; S < nS; S++) if (F[i].q[t][S] > 1e-12) for (int r = 0; r < K; r++) { dir *d = &F[i].D[t][S][r]; double v = p[i] * F[i].q[t][S]; for (int k = 0; k < K; k++) M_[r][k] += v * d->m[k]; M_[r][r] += v * d->m[K]; }
}
int main(int argc, char **argv) {
  long seed = atol(argv[1]), T = atol(argv[2]); int L = atoi(argv[3]), n = KM; int watch = !strcmp(argv[4], "watch"), pair = !strcmp(argv[4], "pair"); double phi[KM];
  double ds[3]; best(ds); double pb[3] = {QH, 1, 0};
  for (int d = 0; d < 2; d++) for (int y = 0; y < 2; y++) TR[0][(y ? 2 : 0) * 3 + 1 + d] = SHOW * (d ? 1 - QH : QH) * ((y ? .1 : .9) + (d ? 0 : (y ? .8 : -.8)));
  TR[0][0] = 1 - SHOW; for (int s = 1; s < 3; s++) { TR[s][3] = .1 + .8 * pb[s]; TR[s][0] = 1 - TR[s][3]; }
  printf("%s seed=%ld lives=%d K=%d true best thresholds %.3f %.3f %.3f\n", argv[4], seed, L, n, ds[0], ds[1], ds[2]); double keepq[NT] = {0}, ownq[NT] = {0};
  double bits = 0, sum[6] = {0}, sq[6] = {0}, br[3] = {0}, bl[3] = {0}, bd[3] = {0}, be[3] = {0}, shut[3] = {0}, open1[3] = {0}; double *fin = malloc(L * 8); int lk[3] = {0};
  for (int l = 0; l < L; l++) {
    S[0] = 0x9E3779B97F4A7C15ull * (seed * 100003 + l + 1); S[1] = S[0] ^ 0xD1B54A32D192ED03ull; for (int i = 0; i < 50; i++) rnd();
    double cb = 0, le = 0, lg = 0;
    for (int c = 0; c < K; c++) for (int w = 0; w < W; w++) F[0].em[c][w] = .5;
    for (int t = 0; t < NT; t++) for (int S = 0; S < nS; S++) { F[0].q[t][S] = pair ? (S < 2) * .5 : 1. / nS; for (int q = 0; q < K; q++) { dir *D = &F[0].D[t][S][q]; int b = S + 1; D->A = (b & 1) + (b >> 1 & 1) + (b >> 2 & 1); D->sq = 0;
      for (int k = 0; k <= K; k++) { D->m[k] = (k == K ? b & 1 : k == t + 1 ? b >> 1 & 1 : (b >> 2 & 1) / (K - 1.)) / D->A; D->sq += D->m[k] * D->m[k]; } } }
    for (int i = 0; i < K; i++) p[i] = i == 0; double nk[2] = {0}, n1[2] = {0};
    static double Q[M][KM]; double beta[KM] = {0}, loss = 0, lb[3] = {0}, ld[3] = {0}; int nq = 0;
    memcpy(phi, p, sizeof phi);
    int s = 0, bit = rnd() < QH, m = 0; long next = 1; double T1[2][KM][KM], rr[KM];
    for (long t = 1; t <= T; t++) {
      if (t >= next) {                                      /* compute saver: re-read every 2% more rows */
        next = t + 1 + t / 50;
        double mk[2] = {(nk[0] + .5) / (n1[0] + 1), (nk[1] + .5) / (n1[1] + 1)}, f0[KM][KM], f1[KM][KM], mw[KM][KM], e[KM][W] = {{0}}; mean_map(10, f0); mean_map(11, f1); memset(T1, 0, sizeof T1);
        for (int i = 0; i < K; i++) if (p[i] > 1e-9) for (int c = 0; c < K; c++) { double a = 0; for (int w = 0; w < W; w++) a += F[i].em[c][w]; for (int w = 0; w < W; w++) e[c][w] += p[i] * F[i].em[c][w] / a; }
        for (int c = 0; c < K; c++) { rr[c] = 0; for (int w = 0; w < W; w++) rr[c] += e[c][w] * VAL[w / 3]; }
        for (int t2 = 0; t2 < 10; t2++) { int a = t2 < 9; mean_map(t2, mw); for (int i = 0; i < K; i++) for (int k = 0; k < K; k++) { double v = mw[i][k] * (a ? e[i][t2] : 1); if (v > 0) for (int j = 0; j < K; j++) T1[a][i][j] += v * ((1 - mk[a]) * f0[k][j] + mk[a] * f1[k][j]); } }
        for (int polish = 0; polish < 3; polish++) {
        double B[(KM + 1) * (KM + 1)] = {0}, b[KM + 1] = {0}; int N1 = n + 1;
        for (int q = 0; q < nq; q++) {
          double r = 0, n0[KM] = {0}, n1[KM] = {0}, d, z[KM + 1];
          for (int i = 0; i < n; i++) { r += Q[q][i] * rr[i]; for (int j = 0; j < n; j++) { n0[j] += Q[q][i] * T1[0][i][j]; n1[j] += Q[q][i] * T1[1][i][j]; } }
          d = r; for (int j = 0; j < n; j++) d += (n1[j] - n0[j]) * beta[j];
          d = cut(d); for (int j = 0; j < n; j++) z[j] = Q[q][j] - (1 - d) * n0[j] - d * n1[j]; z[n] = 1;
          for (int i = 0; i <= n; i++) { double f = i < n ? Q[q][i] : 1; b[i] += f * (d * r - d * d / 2); for (int j = 0; j <= n; j++) B[i * N1 + j] += f * z[j]; }
        }
        if (nq) { for (int i = 0; i < n; i++) B[i * N1 + i] += 1e-3 * nq / (double)M; solve(N1, 1, B, b); memcpy(beta, b, n * 8); } }
      }
      double dz = 0; for (int i = 0; i < n; i++) { double f = rr[i]; for (int j = 0; j < n; j++) f += (T1[1][i][j] - T1[0][i][j]) * beta[j]; dz += phi[i] * f; }
      double pi = cut(watch ? ds[s] : dz), c = rnd(), gap = ds[s] - c, now; int a = pi > c;
      now = a ? (gap < 0 ? -gap : 0) : (gap > 0 ? gap : 0); loss += now;
      if (t > T / 2) {
        double e = 0; for (int v = 0; v < W; v++) { double x = 0; for (int i = 0; i < K; i++) if (p[i] > 0) { double a = 0; for (int y = 0; y < W; y++) a += F[i].em[i][y]; x += p[i] * F[i].em[i][v] / a; } e += fabs(x - TR[s][v]); }
        br[s]++; bl[s] += now; bd[s] += dz; be[s] += e; le += e; lg += fabs(cut(dz) - ds[s]); shut[s] += dz <= 0; open1[s] += dz >= 1; lb[s]++; ld[s] += pi; }
      int w = 0, s2 = s, s0 = s;
      if (a) {
        int show = s == 0 && rnd() < SHOW, y = rnd() < (bit ? .9 : .1);
        if (s == 0) { w = (show && y ? 2 : 0) * 3 + (show ? (bit ? 1 : 2) : 0); if (show) s2 = bit ? 1 : 2; }
        else w = (y ? 1 : 0) * 3;
      }
      int nw = rnd() < REP[a]; if (nw) { s2 = 0; bit = rnd() < QH; }
      int o = a ? 2 + 2 * w + nw : nw;
      if (t % 8 == 0) { memcpy(Q[(t / 8) % M], phi, sizeof phi); if (nq < M) nq = t / 8 < M ? (int)(t / 8) + 1 : M; if (nq == 2) memcpy(Q[0], phi, sizeof phi); }
      double tl = (a ? TR[s0][w] : 1) * (nw ? REP[a] : 1 - REP[a]);
      double tot = (nw ? nk[a] + .5 : n1[a] - nk[a] + .5) / (n1[a] + 1); n1[a]++; nk[a] += nw;
      if (a) see_word(w, &tot); effect(a ? w : 9); effect(10 + nw); memcpy(phi, p, sizeof phi);
      if (t > T / 2) bits += log(tl / tot);
      cb += log(tl / tot) / log(2); 
      s = s2;
      if (m < 6 && t == MARK[m]) { sum[m] += loss; sq[m] += loss * loss; m++; }
    }
    fin[l] = loss; for (int i = 0; i < K; i++) if (p[i] > 0) for (int t = 0; t < NT; t++) { keepq[t] += p[i] * F[i].q[t][0] / L; ownq[t] += p[i] * F[i].q[t][1] / L; } for (int i = 0; i < 3; i++) lk[i] += lb[i] > 0 && (ld[i] / lb[i] < .01 || ld[i] / lb[i] > .995);
  }
  printf("  loss at"); for (int i = 0; i < 6 && MARK[i] <= T; i++) printf(" %ldk: %.1f+-%.1f", MARK[i] / 1000, sum[i] / L, sqrt((sq[i] / L - sum[i] / L * sum[i] / L) / L));
  int cmp(const void *a, const void *b) { double d = *(double *)a - *(double *)b; return d < 0 ? -1 : d > 0; }
  qsort(fin, L, 8, cmp); printf(" | median %.1f, 95%% %.1f, max %.1f\n", fin[L / 2], fin[(int)(L * .95)], fin[L - 1]);
  printf("  bits above the true belief per 1000 rows, later half: %.3f\n", 1000 * bits / log(2) / (.5 * T * L));
  printf("  chance of exactly keep / exactly own name, by symbol (0-8 words, 9 passed, 10 same, 11 replaced):"); for (int t = 0; t < NT; t++) printf(" %d:%.2f/%.2f", t, keepq[t], ownq[t]); printf("\n");
  double b = br[0] + br[1] + br[2];
  for (int i = 0; i < 3; i++) printf("  later half, true %c: rows %.2f | loss per 1000 rows %.2f | mean threshold %.3f | |p - true| %.3f | rows shut %.3f, always take %.3f | lives one act only %d\n",
    "UHL"[i], br[i] / b, 2000 * bl[i] / L / T, bd[i] / br[i], be[i] / br[i], shut[i] / br[i], open1[i] / br[i], lk[i]);
  return 0;
}

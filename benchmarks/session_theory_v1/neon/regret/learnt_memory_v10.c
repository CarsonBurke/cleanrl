/* Same body and loss as learnt_memory_v2..v9. One-row-at-a-time belief under the shared-effect prior of 394 (Astra).
K contents, start in content 0. What a token (word, passed, flag) makes of a content is a mix of itself and the K
contents; which ingredients are allowed is one unknown set per token, the same for every content; shares Dirichlet(1).
Belief: chance p_i of being in content i now, and GIVEN i a separate belief on every token's set and shares and on every
content's word law. After each row the mixture arriving at a content is put back into that form (sets' chances exactly,
shares by mean and spread). No record, no fade, no stage. Approximate: ties between tokens' facts are dropped each row.
Act: best pay + present-way worth under the mean facts, as in v5.
(no -ffast-math: it turns the very small weights into NaN)
gcc -O3 -march=native -o learnt_memory_v10 learnt_memory_v10.c -lm
learnt_memory_v10 SEED T LIVES K act|watch even|tilt|given START   (birth of the word laws; given = known laws, K = 3) */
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
#define KM 4
static double TR[3][W];
#define NT 12
#define NS 31
typedef struct { double q[NT][NS], D[NT][NS][KM][KM + 1], em[KM][W]; } facts;
static facts F[KM], G[KM]; static int K, nS; static double p[KM];
static void merge(int n, const double *wt, double c[][KM + 1], double *out, int dim) { /* one Dirichlet with the mixture's mean and spread */
  double m[KM + 1] = {0}, e2 = 0, m2 = 0; for (int k = 0; k < dim; k++) m[k] = 0;
  for (int i = 0; i < n; i++) if (wt[i] > 0) { double A = 0; for (int k = 0; k < dim; k++) A += c[i][k]; for (int k = 0; k < dim; k++) { m[k] += wt[i] * c[i][k] / A; e2 += wt[i] * c[i][k] * (c[i][k] + 1) / (A * (A + 1)); } }
  for (int k = 0; k < dim; k++) m2 += m[k] * m[k];
  double A = e2 - m2 > 1e-14 && 1 - e2 > 1e-14 ? (1 - e2) / (e2 - m2) : 1; if (e2 - m2 <= 1e-14 || 1 - e2 <= 1e-14) { A = 0; for (int i = 0; i < n; i++) { double a = 0; for (int k = 0; k < dim; k++) a += c[i][k]; A += wt[i] * a; } }
  for (int k = 0; k < dim; k++) out[k] = A * m[k];
}
static void see_word(int w, double *lik) {
  double z = 0; for (int i = 0; i < K; i++) { double a = 0; for (int v = 0; v < W; v++) a += F[i].em[i][v]; p[i] *= F[i].em[i][w] / a; F[i].em[i][w] += 1; z += p[i]; }
  for (int i = 0; i < K; i++) p[i] /= z; *lik *= z;
}
static void effect(int t) {
  double z[KM][KM], pn[KM] = {0}, eS[KM][KM][NS];
  for (int i = 0; i < K; i++) for (int j = 0; j < K; j++) { z[i][j] = 0;
    for (int S = 0; S < nS; S++) { double *d = F[i].D[t][S][i], A = 0; for (int k = 0; k <= K; k++) A += d[k]; double e = F[i].q[t][S] * (d[j] + (i == j) * d[K]) / A; eS[i][j][S] = e; z[i][j] += e; }
    pn[j] += p[i] * z[i][j]; }
  for (int j = 0; j < K; j++) {
    double w[KM]; if (pn[j] < 1e-12) { G[j] = F[j]; pn[j] = 0; continue; }
    int nl = 0, li[KM]; double tw = 0; for (int i = 0; i < K; i++) { w[i] = p[i] * z[i][j] / pn[j]; if (w[i] > 1e-7) { li[nl++] = i; tw += w[i]; } } for (int x = 0; x < nl; x++) w[li[x]] /= tw;
    if (nl == 1) G[j] = F[li[0]];
    else {
      for (int u = 0; u < NT; u++) if (u != t) for (int S = 0; S < nS; S++) {
        double q = 0, wt[KM]; for (int x = 0; x < nl; x++) q += wt[x] = w[li[x]] * F[li[x]].q[u][S]; G[j].q[u][S] = q; if (q < 1e-300) { memcpy(G[j].D[u][S], F[j].D[u][S], sizeof F[j].D[u][S]); continue; } for (int x = 0; x < nl; x++) wt[x] /= q;
        for (int r = 0; r < K; r++) { double c[KM][KM + 1]; for (int x = 0; x < nl; x++) memcpy(c[x], F[li[x]].D[u][S][r], sizeof c[x]); merge(nl, wt, c, G[j].D[u][S][r], K + 1); }
      }
      for (int c = 0; c < K; c++) { double m[W] = {0}, e2 = 0, m2 = 0, mA = 0; for (int x = 0; x < nl; x++) { double *e = F[li[x]].em[c], A = 0; for (int v = 0; v < W; v++) A += e[v]; mA += w[li[x]] * A; for (int v = 0; v < W; v++) { m[v] += w[li[x]] * e[v] / A; e2 += w[li[x]] * e[v] * (e[v] + 1) / (A * (A + 1)); } }
        for (int v = 0; v < W; v++) m2 += m[v] * m[v]; double A = e2 - m2 > 1e-14 ? (1 - e2) / (e2 - m2) : mA; for (int v = 0; v < W; v++) G[j].em[c][v] = A * m[v]; }
    }
    for (int S = 0; S < nS; S++) {                          /* the token that acted: its row li -> column j is evidence */
      double q = 0, wt[2 * KM]; for (int x = 0; x < nl; x++) q += w[li[x]] * eS[li[x]][j][S] / z[li[x]][j]; G[j].q[t][S] = q; if (q < 1e-300) { memcpy(G[j].D[t][S], F[j].D[t][S], sizeof F[j].D[t][S]); continue; }
      for (int r = 0; r < K; r++) { double c[2 * KM][KM + 1]; int n = 0;
        for (int x = 0; x < nl; x++) { int i = li[x]; double v = w[i] * eS[i][j][S] / z[i][j] / q; double *d = F[i].D[t][S][r];
          if (r != i) { memcpy(c[n], d, sizeof c[n]); wt[n++] = v; }
          else { double a = d[j], b = i == j ? d[K] : 0; if (a > 0) { memcpy(c[n], d, sizeof c[n]); c[n][j] += 1; wt[n++] = v * a / (a + b); } if (b > 0) { memcpy(c[n], d, sizeof c[n]); c[n][K] += 1; wt[n++] = v * b / (a + b); } } }
        if (n == 1) memcpy(G[j].D[t][S][r], c[0], sizeof c[0]); else if (n) merge(n, wt, c, G[j].D[t][S][r], K + 1); }
    }
  }
  memcpy(F, G, sizeof(facts) * K); double t0 = 0; for (int j = 0; j < K; j++) t0 += pn[j]; for (int j = 0; j < K; j++) p[j] = pn[j] / t0;
}
static void mean_map(int t, double M_[KM][KM]) {
  memset(M_, 0, sizeof(double) * KM * KM);
  for (int i = 0; i < K; i++) if (p[i] > 1e-9) for (int S = 0; S < nS; S++) if (F[i].q[t][S] > 1e-12) for (int r = 0; r < K; r++) { double *d = F[i].D[t][S][r], A = 0; for (int k = 0; k <= K; k++) A += d[k]; double v = p[i] * F[i].q[t][S] / A; for (int k = 0; k < K; k++) M_[r][k] += v * d[k]; M_[r][r] += v * d[K]; }
}
int main(int argc, char **argv) {
  long seed = atol(argv[1]), T = atol(argv[2]); int L = atoi(argv[3]), n = atoi(argv[4]); int watch = !strcmp(argv[5], "watch"), given = !strcmp(argv[6], "given"), tilt = !strcmp(argv[6], "tilt"); K = n; nS = (1 << (K + 1)) - 1; double phi[KM];
  double ds[3]; best(ds); double pb[3] = {QH, 1, 0};
  for (int d = 0; d < 2; d++) for (int y = 0; y < 2; y++) TR[0][(y ? 2 : 0) * 3 + 1 + d] = SHOW * (d ? 1 - QH : QH) * ((y ? .1 : .9) + (d ? 0 : (y ? .8 : -.8)));
  TR[0][0] = 1 - SHOW; for (int s = 1; s < 3; s++) { TR[s][3] = .1 + .8 * pb[s]; TR[s][0] = 1 - TR[s][3]; }
  printf("%s %s start=%s seed=%ld lives=%d K=%d true best thresholds %.3f %.3f %.3f\n", argv[5], argv[6], argv[7], seed, L, n, ds[0], ds[1], ds[2]);
  double bits = 0, sum[6] = {0}, sq[6] = {0}, br[3] = {0}, bl[3] = {0}, bd[3] = {0}, be[3] = {0}, shut[3] = {0}, open1[3] = {0}; double *fin = malloc(L * 8); int lk[3] = {0};
  for (int l = 0; l < L; l++) {
    S[0] = 0x9E3779B97F4A7C15ull * (seed * 100003 + l + 1); S[1] = S[0] ^ 0xD1B54A32D192ED03ull; for (int i = 0; i < 50; i++) rnd();
    uint64_t keepS[2] = {S[0], S[1]}; long start = atol(argv[7]); S[0] = 0xA0761D6478BD642Full * (start * 1009 + l + 7); S[1] = S[0] ^ 0xE7037ED1A0B428DBull; for (int i = 0; i < 50; i++) rnd();
    double tb = 0; static double SA[O][KM][KM], RS[O][KM][KM]; double sp[KM];
    double cb = 0, le = 0, lg = 0;
    for (int c = 0; c < K; c++) { double t = 0; for (int w = 0; w < W; w++) t += F[0].em[c][w] = tilt ? -log(1 - rnd()) : 1; for (int w = 0; w < W; w++) F[0].em[c][w] = given ? 1000 * TR[c][w] + 1e-6 : F[0].em[c][w] / t * .5 * W; }
    for (int t = 0; t < NT; t++) for (int S = 0; S < nS; S++) { F[0].q[t][S] = 1. / nS; for (int q = 0; q < K; q++) for (int k = 0; k <= K; k++) F[0].D[t][S][q][k] = (S + 1) >> k & 1; }
    for (int i = 1; i < K; i++) F[i] = F[0];
    for (int i = 0; i < K; i++) p[i] = i == 0; double nk[2] = {0}, n1[2] = {0};
    S[0] = keepS[0]; S[1] = keepS[1];
    static double Q[M][KM]; double beta[KM] = {0}, loss = 0, lb[3] = {0}, ld[3] = {0}; int nq = 0;
    memcpy(phi, p, sizeof phi);
    int s = 0, bit = rnd() < QH, m = 0; long next = 1; double T1[2][KM][KM], rr[KM];
    for (long t = 1; t <= T; t++) {
      if (t >= next) {                                      /* compute saver: re-read every 0.5% more rows */
        next = t + 1 + t / 50;
        double mk[2] = {(nk[0] + .5) / (n1[0] + 1), (nk[1] + .5) / (n1[1] + 1)}, f0[KM][KM], f1[KM][KM], mw[KM][KM], e[KM][W] = {{0}}; mean_map(10, f0); mean_map(11, f1); memset(T1, 0, sizeof T1);
        for (int i = 0; i < K; i++) for (int c = 0; c < K; c++) { double a = 0; for (int w = 0; w < W; w++) a += F[i].em[c][w]; for (int w = 0; w < W; w++) e[c][w] += p[i] * F[i].em[c][w] / a; }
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
        double e = 0; for (int v = 0; v < W; v++) { double x = 0; for (int i = 0; i < K; i++) { double a = 0; for (int y = 0; y < W; y++) a += F[i].em[i][y]; x += p[i] * F[i].em[i][v] / a; } e += fabs(x - TR[s][v]); }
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
    fin[l] = loss; for (int i = 0; i < 3; i++) lk[i] += lb[i] > 0 && (ld[i] / lb[i] < .01 || ld[i] / lb[i] > .995);
  }
  printf("  loss at"); for (int i = 0; i < 6 && MARK[i] <= T; i++) printf(" %ldk: %.1f+-%.1f", MARK[i] / 1000, sum[i] / L, sqrt((sq[i] / L - sum[i] / L * sum[i] / L) / L));
  int cmp(const void *a, const void *b) { double d = *(double *)a - *(double *)b; return d < 0 ? -1 : d > 0; }
  qsort(fin, L, 8, cmp); printf(" | median %.1f, 95%% %.1f, max %.1f\n", fin[L / 2], fin[(int)(L * .95)], fin[L - 1]);
  printf("  bits above the true belief per 1000 rows, later half: %.3f\n", 1000 * bits / log(2) / (.5 * T * L));
  double b = br[0] + br[1] + br[2];
  for (int i = 0; i < 3; i++) printf("  later half, true %c: rows %.2f | loss per 1000 rows %.2f | mean threshold %.3f | |p - true| %.3f | rows shut %.3f, always take %.3f | lives one act only %d\n",
    "UHL"[i], br[i] / b, 2000 * bl[i] / L / T, bd[i] / br[i], be[i] / br[i], shut[i] / br[i], open1[i] / br[i], lk[i]);
  return 0;
}

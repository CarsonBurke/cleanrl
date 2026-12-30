/* v6 plus pooling at read time: a symbol is either pure (its next words follow one content's law) or mixed (a law of its
own, even birth); its chance of each is read afresh from its raw counts, and a content's facts are the sums over the
symbols pure in it. Raw counts stay per symbol, so nothing is relabelled. Mixed symbols lend no facts.
   Same body and loss as learnt_memory_v2..v5. Cold start by extreme points (Astra's proposal after 387).
After any symbol u the next take word follows a mixture of the true contents' laws, however the agent chose its acts,
and some symbols leave exactly one content. So: contents = the K symbols whose next-word laws span the largest volume.
Records are plain counts of what was seen after u, and after (u, o): none refers to a guess, so none goes stale.
Link (content i, symbol o) -> j: posterior over j from the words seen right after (u_i, o), under j's own word law.
Birth of a link, worth one row: `pool` = what o did from the other contents, `half` = half unchanged, `even` = even.
Laws are shrunk to the overall law by SHRINK rows, so a rare symbol does not look extreme by chance.
Assumes: K given (K > 3 tests spare room); every content is left pure by some symbol (true here, false in general).
gcc -O3 -march=native -ffast-math -o learnt_memory_v7 learnt_memory_v7.c -lm
learnt_memory_v7 SEED T LIVES K SHRINK act|watch even|half|pool */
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
#define KM 8
static double TR[3][W];                                     /* true word law at unknown / high / low */
static double C1[O][W], N2[O][O], W2[O][O][W], X[O][W], LK[O][KM][KM], A[O][KM][KM], T1[2][KM][KM], rr[KM];
static int V[KM];
static double vol(int n, const int *v) {                    /* squared volume spanned by the laws, by orthogonalising */
  double B[KM][W], p = 1;
  for (int k = 1; k < n; k++) {
    for (int w = 0; w < W; w++) B[k][w] = X[v[k]][w] - X[v[0]][w];
    for (int j = 1; j < k; j++) { double nn = 0, ip = 0; for (int w = 0; w < W; w++) { nn += B[j][w] * B[j][w]; ip += B[j][w] * B[k][w]; } if (nn > 1e-18) for (int w = 0; w < W; w++) B[k][w] -= ip / nn * B[j][w]; }
    double q = 0; for (int w = 0; w < W; w++) q += B[k][w] * B[k][w]; p *= q + 1e-15;
  }
  return p;
}
static void read_memory(int n, double shrink, int mode, double *phi) {
  double g[W], gt = 1; for (int w = 0; w < W; w++) { g[w] = 1. / W; for (int u = 0; u < O; u++) g[w] += C1[u][w]; }
  for (int w = 0; w < W; w++) gt += g[w] - 1. / W;
  for (int u = 0; u < O; u++) { double t = 0; for (int w = 0; w < W; w++) t += C1[u][w]; for (int w = 0; w < W; w++) X[u][w] = (C1[u][w] + shrink * g[w] / gt) / (t + shrink); }
  int old[KM], v[KM]; memcpy(old, V, sizeof old); memcpy(v, V, sizeof v);
  double b = vol(n, v);                                     /* the old choice improved by swaps while the volume grows */
  for (int go = 1, it = 0; go && it < 20; it++) { go = 0;
    for (int k = 0; k < n; k++) for (int u = 0; u < O; u++) { int c = v[k], in = 0; for (int j = 0; j < n; j++) in |= v[j] == u; if (in) continue; v[k] = u; double q = vol(n, v); if (q > b * (1 + 1e-9)) { b = q; go = 1; } else v[k] = c; } }
  static double P[O][KM], XV[KM][W], NP[KM][O], WP[KM][O][W];
  for (int u = 0; u < O; u++) for (int k = 0; k < n; k++) P[u][k] = v[k] == u;
  for (int it = 0; it < 6; it++) {
    for (int k = 0; k < n; k++) { double t = 0; for (int w = 0; w < W; w++) { XV[k][w] = 0; for (int u = 0; u < O; u++) XV[k][w] += P[u][k] * C1[u][w]; t += XV[k][w]; }
      for (int w = 0; w < W; w++) XV[k][w] = (XV[k][w] + shrink * g[w] / gt) / (t + shrink); }
    if (it == 5) break;
    for (int u = 0; u < O; u++) {
      double t = 0, l[KM + 1], m = -1e300, z = 0; l[n] = 0;
      for (int w = 0; w < W; w++) { t += C1[u][w]; l[n] += lgamma(C1[u][w] + .5) - lgamma(.5); } l[n] -= lgamma(t + .5 * W) - lgamma(.5 * W);
      for (int k = 0; k < n; k++) { l[k] = 0; for (int w = 0; w < W; w++) l[k] += C1[u][w] * log(XV[k][w]); }
      for (int k = 0; k <= n; k++) if (l[k] > m) m = l[k];
      for (int k = 0; k <= n; k++) z += exp(l[k] - m);
      for (int k = 0; k < n; k++) P[u][k] = exp(l[k] - m) / z;
    }
  }
  memset(NP, 0, sizeof NP); memset(WP, 0, sizeof WP);
  for (int k = 0; k < n; k++) for (int u = 0; u < O; u++) if (P[u][k] > 1e-9) for (int o = 0; o < O; o++) { NP[k][o] += P[u][k] * N2[u][o]; for (int w = 0; w < W; w++) WP[k][o][w] += P[u][k] * W2[u][o][w]; }
  int to[KM], usedn[KM] = {0};                              /* carry today's belief over to the nearest new contents */
  double nphi[KM] = {0};
  for (int k = 0; k < n; k++) { double bd = 1e9; to[k] = 0; for (int j = 0; j < n; j++) { double d = 0; for (int w = 0; w < W; w++) d += (X[old[k]][w] - X[v[j]][w]) * (X[old[k]][w] - X[v[j]][w]); if (usedn[j]) d += 1e-12; if (d < bd) { bd = d; to[k] = j; } } usedn[to[k]] = 1; nphi[to[k]] += phi[k]; }
  memcpy(phi, nphi, sizeof nphi); memcpy(V, v, sizeof v);
  double pl[2][O], lx[KM][W]; for (int j = 0; j < n; j++) for (int w = 0; w < W; w++) lx[j][w] = log(XV[j][w]);
  for (int a = 0; a < 2; a++) { int lo = a ? 2 : 0, hi = a ? O : 2; double t = 1; for (int o = lo; o < hi; o++) { pl[a][o] = 1. / (hi - lo); for (int u = 0; u < O; u++) { pl[a][o] += N2[u][o]; t += N2[u][o]; } } for (int o = lo; o < hi; o++) pl[a][o] /= t; }
  for (int o = 0; o < O; o++) {
    double ll[KM][KM], ne[KM];
    for (int i = 0; i < n; i++) { ne[i] = 0; for (int w = 0; w < W; w++) ne[i] += WP[i][o][w]; for (int j = 0; j < n; j++) { ll[i][j] = 0; for (int w = 0; w < W; w++) ll[i][j] += WP[i][o][w] * lx[j][w]; LK[o][i][j] = 1. / n; } }
    for (int sw = 0; sw < 3; sw++) for (int i = 0; i < n; i++) {
      double st = 0, mt = 0, mv[KM] = {0}, pr[KM], m = -1e300, t = 0;
      if (mode == 2) for (int k = 0; k < n; k++) if (k != i && ne[k] > 0) for (int j = 0; j < n; j++) { if (j == k) st += LK[o][k][j]; else { mv[j] += LK[o][k][j]; mt += LK[o][k][j]; } }
      double ps = (st + .5) / (st + mt + 1), mo = 0; for (int j = 0; j < n; j++) if (j != i) mo += mv[j] + 1. / (n - 1);
      for (int j = 0; j < n; j++) { pr[j] = log(mode == 0 ? 1. / n : j == i ? ps : (1 - ps) * (mv[j] + 1. / (n - 1)) / mo) + ll[i][j]; if (pr[j] > m) m = pr[j]; }
      for (int j = 0; j < n; j++) t += pr[j] = exp(pr[j] - m);
      for (int j = 0; j < n; j++) LK[o][i][j] = pr[j] / t;
    }
  }
  memset(T1, 0, sizeof T1);
  for (int i = 0; i < n; i++) for (int a = 0; a < 2; a++) {
    int lo = a ? 2 : 0, hi = a ? O : 2; double t = 1; for (int o = lo; o < hi; o++) t += NP[i][o];
    if (a) rr[i] = 0;
    for (int o = lo; o < hi; o++) { double e = (NP[i][o] + pl[a][o]) / t; if (a) rr[i] += e * VAL[(o - 2) / 2 / 3]; for (int j = 0; j < n; j++) { A[o][i][j] = e * LK[o][i][j]; T1[a][i][j] += A[o][i][j]; } }
  }
}
int main(int argc, char **argv) {
  long seed = atol(argv[1]), T = atol(argv[2]); int L = atoi(argv[3]), n = atoi(argv[4]); double shrink = atof(argv[5]); int watch = !strcmp(argv[6], "watch"), mode = !strcmp(argv[7], "pool") ? 2 : !strcmp(argv[7], "half");
  double ds[3]; best(ds); double pb[3] = {QH, 1, 0};
  for (int d = 0; d < 2; d++) for (int y = 0; y < 2; y++) TR[0][(y ? 2 : 0) * 3 + 1 + d] = SHOW * (d ? 1 - QH : QH) * ((y ? .1 : .9) + (d ? 0 : (y ? .8 : -.8)));
  TR[0][0] = 1 - SHOW; for (int s = 1; s < 3; s++) { TR[s][3] = .1 + .8 * pb[s]; TR[s][0] = 1 - TR[s][3]; }
  printf("%s %s seed=%ld lives=%d K=%d shrink=%g true best thresholds %.3f %.3f %.3f\n", argv[6], argv[7], seed, L, n, shrink, ds[0], ds[1], ds[2]);
  double bits = 0, sum[6] = {0}, sq[6] = {0}, br[3] = {0}, bl[3] = {0}, bd[3] = {0}, be[3] = {0}, shut[3] = {0}, open1[3] = {0}; double *fin = malloc(L * 8); int lk[3] = {0};
  for (int l = 0; l < L; l++) {
    S[0] = 0x9E3779B97F4A7C15ull * (seed * 100003 + l + 1); S[1] = S[0] ^ 0xD1B54A32D192ED03ull; for (int i = 0; i < 50; i++) rnd();
    memset(C1, 0, sizeof C1); memset(N2, 0, sizeof N2); memset(W2, 0, sizeof W2); for (int i = 0; i < n; i++) V[i] = i;
    int pu = -1, ppu = -1;
    static double Q[M][KM]; double phi[KM], beta[KM] = {0}, loss = 0, lb[3] = {0}, ld[3] = {0}; int nq = 0;
    for (int i = 0; i < n; i++) phi[i] = 1. / n;
    int s = 0, bit = rnd() < QH, m = 0; long next = 1;
    for (long t = 1; t <= T; t++) {
      if (t >= next) {                                      /* compute saver: re-read every 0.5% more rows */
        next = t + 1 + t / 200;
        read_memory(n, shrink, mode, phi);
        double B[(KM + 1) * (KM + 1)] = {0}, b[KM + 1] = {0}; int N1 = n + 1;
        for (int q = 0; q < nq; q++) {
          double r = 0, n0[KM] = {0}, n1[KM] = {0}, d, z[KM + 1];
          for (int i = 0; i < n; i++) { r += Q[q][i] * rr[i]; for (int j = 0; j < n; j++) { n0[j] += Q[q][i] * T1[0][i][j]; n1[j] += Q[q][i] * T1[1][i][j]; } }
          d = r; for (int j = 0; j < n; j++) d += (n1[j] - n0[j]) * beta[j];
          d = cut(d); for (int j = 0; j < n; j++) z[j] = Q[q][j] - (1 - d) * n0[j] - d * n1[j]; z[n] = 1;
          for (int i = 0; i <= n; i++) { double f = i < n ? Q[q][i] : 1; b[i] += f * (d * r - d * d / 2); for (int j = 0; j <= n; j++) B[i * N1 + j] += f * z[j]; }
        }
        if (nq) { for (int i = 0; i < n; i++) B[i * N1 + i] += 1e-3 * nq / (double)M; solve(N1, 1, B, b); memcpy(beta, b, n * 8); }
      }
      double dz = 0; for (int i = 0; i < n; i++) { double f = rr[i]; for (int j = 0; j < n; j++) f += (T1[1][i][j] - T1[0][i][j]) * beta[j]; dz += phi[i] * f; }
      double pi = cut(watch ? ds[s] : dz), c = rnd(), gap = ds[s] - c, now; int a = pi > c;
      now = a ? (gap < 0 ? -gap : 0) : (gap > 0 ? gap : 0); loss += now;
      if (t > T / 2) {
        double e = 0, tt = 0, pw[W] = {0}; for (int v = 0; v < W; v++) { for (int i = 0; i < n; i++) for (int j = 0; j < n; j++) pw[v] += phi[i] * (A[2 + 2 * v][i][j] + A[3 + 2 * v][i][j]); tt += pw[v]; }
        for (int v = 0; v < W; v++) e += fabs(pw[v] / tt - TR[s][v]);
        br[s]++; bl[s] += now; bd[s] += dz; be[s] += e; shut[s] += dz <= 0; open1[s] += dz >= 1; lb[s]++; ld[s] += pi; }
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
      double q[KM], tot = 0;
      for (int j = 0; j < n; j++) { q[j] = 0; for (int i = 0; i < n; i++) q[j] += phi[i] * A[o][i][j]; tot += q[j]; }
      if (pu >= 0) { N2[pu][o]++; if (a) C1[pu][w]++; }
      if (a && ppu >= 0) W2[ppu][pu][w]++;
      ppu = pu; pu = o;
      for (int j = 0; j < n; j++) phi[j] = q[j] / tot;
      if (t > T / 2) bits += log(tl / tot);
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

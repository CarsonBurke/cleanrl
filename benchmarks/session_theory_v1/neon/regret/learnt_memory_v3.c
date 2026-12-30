/* Same body and same loss as learnt_memory_v2, but the memory is not a label: it is p, the predicted law of the word a
take would show now (W numbers). A row (act a, seen o) writes p <- p K[a][o] / total. K comes from running sums of
observed words only (REGRET_LINE 386): sources are the previous row as seen, X = word law at the source, Y = seen o
and the word law after it. Words are seen only on takes, so they are weighted by the agent's own chance of taking,
known from the price law. No sum refers to anything the agent guessed, so none goes stale.
Worth is linear in p, solved for the present way on a uniform sample of the lived p's with the learnt one-row means.
Told: the words, the price law. Not told: beliefs, their number, replacement facts, what the replacement flag means.
gcc -O3 -march=native -o learnt_memory_v3 learnt_memory_v3.c -lm;  learnt_memory_v3 SEED T LIVES RIDGE [given|watch]
`given`: K computed from the true body (bounds what a perfect memory gets with this worth read). `watch`: the best informed agent acts, the memory only learns (is it the estimator or the exposure?). */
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
static double TR[3][W];                                     /* true word law at unknown / high / low */
static double X[2][O][W], Y[2][O][O][W], CN[O][O], K[O][W][W], T1[2][W][W];  /* o < 2 is a pass, o >= 2 a take */
static void operators(double ridge) {
  for (int a = 0; a < 2; a++) {
    double A[W * W] = {0}, R[W][O * W] = {{0}};
    for (int u = 0; u < O; u++) {
      double n = 0, c = 0; for (int w = 0; w < W; w++) n += X[a][u][w];
      for (int o = a ? 2 : 0; o < (a ? O : 2); o++) c += CN[u][o];
      if (n <= 0 || c <= 0) continue;
      double x[W]; for (int w = 0; w < W; w++) x[w] = X[a][u][w] / n;
      for (int i = 0; i < W; i++) for (int j = 0; j < W; j++) A[i * W + j] += c * x[i] * x[j];
      for (int o = a ? 2 : 0; o < (a ? O : 2); o++) {
        double m = 0; for (int w = 0; w < W; w++) m += Y[a][u][o][w];
        if (m <= 0) continue;
        for (int i = 0; i < W; i++) for (int w = 0; w < W; w++) R[i][o * W + w] += x[i] * CN[u][o] * Y[a][u][o][w] / m;
      }
    }
    for (int i = 0; i < W; i++) A[i * W + i] += ridge;
    solve(W, O * W, A, &R[0][0]);
    memset(T1[a], 0, sizeof T1[a]);
    for (int o = a ? 2 : 0; o < (a ? O : 2); o++) for (int i = 0; i < W; i++) for (int w = 0; w < W; w++) { K[o][i][w] = R[i][o * W + w]; T1[a][i][w] += K[o][i][w]; }
  }
}
static void truth(void) {                                   /* least-norm K with p K = joint law of o and the word after, at the three true p */
  double G[9], B[3 * O * W]; memset(B, 0, sizeof B);
  for (int i = 0; i < 3; i++) for (int j = 0; j < 3; j++) { G[i * 3 + j] = 0; for (int w = 0; w < W; w++) G[i * 3 + j] += TR[i][w] * TR[j][w]; }
  for (int s = 0; s < 3; s++) for (int w = 0; w < W; w++) {
    B[s * O * W + 0 * W + w] = (1 - REP[0]) * TR[s][w]; B[s * O * W + 1 * W + w] = REP[0] * TR[0][w];
    for (int v = 0; v < W; v++) { int s2 = v % 3 == 1 ? 1 : v % 3 == 2 ? 2 : s;
      B[s * O * W + (2 + 2 * v) * W + w] = TR[s][v] * (1 - REP[1]) * TR[s2][w]; B[s * O * W + (3 + 2 * v) * W + w] = TR[s][v] * REP[1] * TR[0][w]; }
  }
  solve(3, O * W, G, B); memset(T1, 0, sizeof T1);
  for (int o = 0; o < O; o++) for (int i = 0; i < W; i++) for (int w = 0; w < W; w++) {
    K[o][i][w] = 0; for (int s = 0; s < 3; s++) K[o][i][w] += TR[s][i] * B[s * O * W + o * W + w];
    T1[o >= 2][i][w] += K[o][i][w];
  }
}
int main(int argc, char **argv) {
  long seed = atol(argv[1]), T = atol(argv[2]); int L = atoi(argv[3]); double ridge = atof(argv[4]); int given = argc > 5 && !strcmp(argv[5], "given"), watch = argc > 5 && !strcmp(argv[5], "watch");
  double ds[3]; best(ds);
  double pb[3] = {QH, 1, 0};
  for (int d = 0; d < 2; d++) for (int y = 0; y < 2; y++) TR[0][(y ? 2 : 0) * 3 + 1 + d] = SHOW * (d ? 1 - QH : QH) * ((y ? .1 : .9) + (d ? 0 : (y ? .8 : -.8)));
  TR[0][0] = 1 - SHOW; for (int s = 1; s < 3; s++) { TR[s][3] = .1 + .8 * pb[s]; TR[s][0] = 1 - TR[s][3]; }
  printf("seed=%ld lives=%d ridge=%g %s true best thresholds %.3f %.3f %.3f\n", seed, L, ridge, argc > 5 ? argv[5] : "", ds[0], ds[1], ds[2]);
  double sum[6] = {0}, sq[6] = {0}, br[3] = {0}, bl[3] = {0}, bd[3] = {0}, be[3] = {0}, shut[3] = {0}, open1[3] = {0}; double *fin = malloc(L * 8); int lk[3] = {0};
  for (int l = 0; l < L; l++) {
    S[0] = 0x9E3779B97F4A7C15ull * (seed * 100003 + l + 1); S[1] = S[0] ^ 0xD1B54A32D192ED03ull; for (int i = 0; i < 50; i++) rnd();
    memset(X, 0, sizeof X); memset(Y, 0, sizeof Y); memset(CN, 0, sizeof CN); memset(K, 0, sizeof K); memset(T1, 0, sizeof T1);
    static double Q[M][W]; double all[W], beta[W] = {0}, p[W], loss = 0, lb[3] = {0}, ld[3] = {0}; int nq = 0;
    for (int w = 0; w < W; w++) p[w] = all[w] = 1. / W;
    int s = 0, bit = rnd() < QH, u = -1, pu = -1, po = -1, m = 0; long next = 20; double cnt = 1;
    if (given) truth();
    for (long t = 1; t <= T; t++) {
      double dz = 0; for (int i = 0; i < W; i++) { double f = VAL[i / 3]; for (int j = 0; j < W; j++) f += (T1[1][i][j] - T1[0][i][j]) * beta[j]; dz += p[i] * f; }
      double pi = cut(watch ? ds[s] : dz), c = rnd(), gap = ds[s] - c, now = 0; int a = pi > c;
      now = a ? (gap < 0 ? -gap : 0) : (gap > 0 ? gap : 0); loss += now;
      if (t > T / 2) { double e = 0; for (int w = 0; w < W; w++) e += fabs(p[w] - TR[s][w]); br[s]++; bl[s] += now; bd[s] += dz; be[s] += e; shut[s] += dz <= 0; open1[s] += dz >= 1; lb[s]++; ld[s] += pi; }
      int w = 0, s2 = s;
      if (a) {
        int show = s == 0 && rnd() < SHOW, y = rnd() < (bit ? .9 : .1);
        if (s == 0) { w = (show && y ? 2 : 0) * 3 + (show ? (bit ? 1 : 2) : 0); if (show) s2 = bit ? 1 : 2; }
        else w = (y ? 1 : 0) * 3;
      }
      int nw = rnd() < REP[a]; if (nw) { s2 = 0; bit = rnd() < QH; }
      int o = a ? 2 + 2 * w + nw : nw;
      if (a) {
        all[w] += 1; cnt++;
        if (u >= 0) { X[1][u][w] += 1; X[0][u][w] += (1 - pi) / pi; }
        if (pu >= 0) Y[po >= 2][pu][po][w] += 1 / pi;
      }
      if (u >= 0) CN[u][o]++;
      int at = nq < M ? nq++ : (int)(rnd() * t); if (at < M) memcpy(Q[at], p, sizeof p);   /* uniform over the life */
      if (!given && t >= next) { operators(ridge); }
      if (t >= next) {                                      /* worth of the present way; compute saver: refit every 0.5% more rows */
        next = t + 1 + t / 200;
        double A[(W + 1) * (W + 1)] = {0}, b[W + 1] = {0};
        for (int q = 0; q < nq; q++) {
          double d = 0, z[W + 1], n0[W] = {0}, n1[W] = {0};
          for (int i = 0; i < W; i++) { d += Q[q][i] * VAL[i / 3]; for (int j = 0; j < W; j++) { n0[j] += Q[q][i] * T1[0][i][j]; n1[j] += Q[q][i] * T1[1][i][j]; } }
          double r = d, t0 = 0, t1 = 0; for (int j = 0; j < W; j++) { t0 += n0[j]; t1 += n1[j]; }
          for (int j = 0; j < W; j++) { if (t0 > 0) n0[j] /= t0; if (t1 > 0) n1[j] /= t1; d += (n1[j] - n0[j]) * beta[j]; }
          d = cut(d); for (int j = 0; j < W; j++) z[j] = Q[q][j] - (1 - d) * n0[j] - d * n1[j]; z[W] = 1;
          for (int i = 0; i <= W; i++) { double f = i < W ? Q[q][i] : 1; b[i] += f * (d * r - d * d / 2); for (int j = 0; j <= W; j++) A[i * (W + 1) + j] += f * z[j]; }
        }
        for (int i = 0; i < W; i++) A[i * (W + 1) + i] += 1e-3 * nq / (double)M;
        solve(W + 1, 1, A, b); int ok = 1; for (int i = 0; i < W; i++) ok &= isfinite(b[i]) != 0;
        if (ok) memcpy(beta, b, sizeof beta);
      }
      double q[W], tot = 0;                                 /* the write */
      for (int j = 0; j < W; j++) { q[j] = 1e-6 * all[j] / cnt; for (int i = 0; i < W; i++) q[j] += p[i] * K[o][i][j]; if (q[j] < 0) q[j] = 0; tot += q[j]; }
      for (int j = 0; j < W; j++) p[j] = q[j] / tot;
      pu = u; po = u >= 0 ? o : -1; u = o; s = s2;
      if (m < 6 && t == MARK[m]) { sum[m] += loss; sq[m] += loss * loss; m++; }
    }
    fin[l] = loss; for (int i = 0; i < 3; i++) lk[i] += lb[i] > 0 && (ld[i] / lb[i] < .01 || ld[i] / lb[i] > .995);
  }
  printf("  loss at"); for (int i = 0; i < 6 && MARK[i] <= T; i++) printf(" %ldk: %.1f+-%.1f", MARK[i] / 1000, sum[i] / L, sqrt((sq[i] / L - sum[i] / L * sum[i] / L) / L));
  int cmp(const void *a, const void *b) { double d = *(double *)a - *(double *)b; return d < 0 ? -1 : d > 0; }
  qsort(fin, L, 8, cmp); printf(" | median %.1f, 95%% %.1f, max %.1f\n", fin[L / 2], fin[(int)(L * .95)], fin[L - 1]);
  double b = br[0] + br[1] + br[2];
  for (int i = 0; i < 3; i++) printf("  later half, true %c: rows %.2f | loss per 1000 rows %.2f | mean threshold %.3f | |p - true| %.3f | rows shut %.3f, always take %.3f | lives one act only %d\n",
    "UHL"[i], br[i] / b, 2000 * bl[i] / L / T, bd[i] / br[i], be[i] / br[i], shut[i] / br[i], open1[i] / br[i], lk[i]);
  return 0;
}

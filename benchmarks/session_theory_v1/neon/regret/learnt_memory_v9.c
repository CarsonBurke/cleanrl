/* v5's general memory (K contents, any link; no keep-or-overwrite class) that re-reads its own rows: whenever the life has
grown 5%, all rows so far are credited afresh under the present write, PASSES times. No fade. It keeps the whole
record, so it is a yardstick for what the likelihood reaches, not a proposal for a memory. Acts by itself.
learnt_memory_v9 SEED T LIVES K PASSES act|watch own|pool rand|seen START */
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
static double E[KM][O][KM][KM], F[KM][O][KM][KM], A[O][KM][KM], CT[O][KM][KM], PR[O][KM][KM];
static double psi(double x) { double r = 0; while (x < 6) { r -= 1 / x; x++; } double f = 1 / (x * x); return r + log(x) - .5 / x - f * (1. / 12 - f * (1. / 120 - f / 252)); }
/* the count read of v5 (mean, pool): counts -> write */
static int pooled = 1;
static void count_read(int n, double RW[O][KM][KM], double A_[O][KM][KM]) {
  static double BR[O][KM][KM];
  for (int i = 0; i < n; i++) for (int a = 0; a < 2; a++) {
    int lo = a ? 2 : 0, hi = a ? O : 2; double Na = 0, tot = 0; for (int o = lo; o < hi; o++) for (int k = 0; k < n; k++) if (k != i) for (int j = 0; j < n; j++) Na += RW[o][k][j];
    for (int o = lo; o < hi; o++) {
      double st = 0, mv[KM] = {0}, mt = 0, p0 = 0; for (int j = 0; j < n; j++) p0 += PR[o][i][j];
      for (int k = 0; k < n; k++) if (k != i) for (int j = 0; j < n; j++) { if (j == k) st += RW[o][k][j]; else { mv[j] += RW[o][k][j]; mt += RW[o][k][j]; } }
      double e = (st + mt + p0) / (Na + 1), ps = (st + .5) / (st + mt + 1);
      for (int j = 0; j < n; j++) { BR[o][i][j] = !pooled ? PR[o][i][j] : e * (ps * (j == i) + (1 - ps) * (mv[j] + PR[o][i][j] / p0) / (mt + 1)); tot += BR[o][i][j] + RW[o][i][j]; }
    }
    for (int o = lo; o < hi; o++) for (int j = 0; j < n; j++) A_[o][i][j] = (BR[o][i][j] + RW[o][i][j]) / tot;
  }
}
/* expected edge counts of rows 1..H under a fixed write, row r weighted as the running rule would (fade C); returns last belief */
static void replay(int n, long H, const signed char *ob, double C, double A_[O][KM][KM], double RW[O][KM][KM], double *last) {
  double *f = malloc((H + 1) * n * 8), b[KM]; for (int i = 0; i < n; i++) f[i] = 1. / n;
  for (long t = 0; t < H; t++) { double z = 0, *x = f + t * n, *y = x + n; for (int j = 0; j < n; j++) { y[j] = 0; for (int i = 0; i < n; i++) y[j] += x[i] * A_[(int)ob[t]][i][j]; z += y[j]; } for (int j = 0; j < n; j++) y[j] /= z; }
  memcpy(last, f + H * n, n * 8); memset(RW, 0, sizeof(double) * O * KM * KM); for (int i = 0; i < n; i++) b[i] = 1; double wt = 1;
  for (long t = H - 1; t >= 0; t--) {
    double (*M_)[KM] = A_[(int)ob[t]], *x = f + t * n, z = 0, nb[KM] = {0};
    for (int i = 0; i < n; i++) for (int j = 0; j < n; j++) { double e = M_[i][j] * b[j]; nb[i] += e; z += x[i] * e; }
    for (int i = 0; i < n; i++) for (int j = 0; j < n; j++) RW[(int)ob[t]][i][j] += wt * x[i] * M_[i][j] * b[j] / z;
    double q = 0; for (int i = 0; i < n; i++) q += nb[i]; for (int i = 0; i < n; i++) b[i] = nb[i] / q;
    wt *= 1 - C / (t + 1 + C);
  }
  free(f);
}
int main(int argc, char **argv) {
  long seed = atol(argv[1]), T = atol(argv[2]); int L = atoi(argv[3]), n = atoi(argv[4]); int passes = atoi(argv[5]), watch = !strcmp(argv[6], "watch"), seen = !strcmp(argv[8], "seen"); pooled = !strcmp(argv[7], "pool");
  double ds[3]; best(ds); double pb[3] = {QH, 1, 0};
  for (int d = 0; d < 2; d++) for (int y = 0; y < 2; y++) TR[0][(y ? 2 : 0) * 3 + 1 + d] = SHOW * (d ? 1 - QH : QH) * ((y ? .1 : .9) + (d ? 0 : (y ? .8 : -.8)));
  TR[0][0] = 1 - SHOW; for (int s = 1; s < 3; s++) { TR[s][3] = .1 + .8 * pb[s]; TR[s][0] = 1 - TR[s][3]; }
  printf("%s %s %s start=%s seed=%ld lives=%d K=%d passes=%d true best thresholds %.3f %.3f %.3f\n", argv[6], argv[7], argv[8], argv[9], seed, L, n, passes, ds[0], ds[1], ds[2]);
  double bits = 0, sum[6] = {0}, sq[6] = {0}, br[3] = {0}, bl[3] = {0}, bd[3] = {0}, be[3] = {0}, shut[3] = {0}, open1[3] = {0}; double *fin = malloc(L * 8); int lk[3] = {0};
  for (int l = 0; l < L; l++) {
    S[0] = 0x9E3779B97F4A7C15ull * (seed * 100003 + l + 1); S[1] = S[0] ^ 0xD1B54A32D192ED03ull; for (int i = 0; i < 50; i++) rnd();
    uint64_t keepS[2] = {S[0], S[1]}; long start = atol(argv[9]); S[0] = 0xA0761D6478BD642Full * (start * 1009 + l + 7); S[1] = S[0] ^ 0xE7037ED1A0B428DBull; for (int i = 0; i < 50; i++) rnd();
    static signed char ob[1000001]; double tb = 0; static double SA[O][KM][KM], RS[O][KM][KM]; double sp[KM];
    double cb = 0, le = 0, lg = 0;
    for (int s = 0; s < n; s++) for (int a = 0; a < 2; a++) {  /* birth: one row's worth per content and act, uneven so contents can differ */
      double t = 0; for (int o = a ? 2 : 0; o < (a ? O : 2); o++) for (int j = 0; j < n; j++) t += PR[o][s][j] = -log(1 - rnd());
      for (int o = a ? 2 : 0; o < (a ? O : 2); o++) for (int j = 0; j < n; j++) PR[o][s][j] /= t;
    }
    if (seen) for (int o = 0; o < O; o++) { int g = (int)(n * rnd()); for (int s = 0; s < n; s++) for (int j = 0; j < n; j++) PR[o][s][j] = (.9 * (j == g) + .1 / n) / (o < 2 ? 2 : O - 2); }
    S[0] = keepS[0]; S[1] = keepS[1];
    static double Q[M][KM]; double phi[KM], beta[KM] = {0}, loss = 0, lb[3] = {0}, ld[3] = {0}; int nq = 0;
    for (int i = 0; i < n; i++) phi[i] = 1. / n;
    int s = 0, bit = rnd() < QH, m = 0; long next = 1; double T1[2][KM][KM], rr[KM];
    for (long t = 1; t <= T; t++) {
      if (t >= next) {                                      /* compute saver: re-read every 0.5% more rows */
        next = t + 1 + t / 20;
        static double RW[O][KM][KM];
        if (t == 1) { memset(RW, 0, sizeof RW); count_read(n, RW, A); }
        else for (int it = 0; it < passes; it++) { replay(n, t - 1, ob, 0, A, RW, phi); count_read(n, RW, A); }
        for (int a = 0; a < 2; a++) for (int i = 0; i < n; i++) { if (a) rr[i] = 0; for (int j = 0; j < n; j++) { T1[a][i][j] = 0; for (int o = a ? 2 : 0; o < (a ? O : 2); o++) { T1[a][i][j] += A[o][i][j]; if (a) rr[i] += A[o][i][j] * VAL[(o - 2) / 2 / 3]; } } }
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
        double e = 0, tt = 0, pw[W] = {0}; for (int v = 0; v < W; v++) { for (int i = 0; i < n; i++) for (int j = 0; j < n; j++) pw[v] += phi[i] * (A[2 + 2 * v][i][j] + A[3 + 2 * v][i][j]); tt += pw[v]; }
        for (int v = 0; v < W; v++) e += fabs(pw[v] / tt - TR[s][v]);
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
      double q[KM], tot = 0;
      for (int j = 0; j < n; j++) { q[j] = 0; for (int i = 0; i < n; i++) q[j] += phi[i] * A[o][i][j]; tot += q[j]; }
      for (int j = 0; j < n; j++) phi[j] = q[j] / tot;
      if (t > T / 2) bits += log(tl / tot);
      cb += log(tl / tot) / log(2); ob[t - 1] = o; 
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

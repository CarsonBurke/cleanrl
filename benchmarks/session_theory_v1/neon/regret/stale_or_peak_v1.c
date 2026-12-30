/* Stale records or a poor peak? (test proposed by Astra). v5's rule watches the best informed agent. At half the life the
write is frozen; the same saved rows are credited again under it, then again and again (EM on the same rows, same
fade, same count read). Every frozen write is scored on the second half of the life, in bits above the true belief.
Measurement only: it keeps the whole life. Args as reading_rank_v1; per life: | stored, share of counts moved by the
first re-credit, then bits after 1 3 10 30 100 300 re-reads. */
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
static void count_read(int n, double RW[O][KM][KM], double A_[O][KM][KM]) {
  static double BR[O][KM][KM];
  for (int i = 0; i < n; i++) for (int a = 0; a < 2; a++) {
    int lo = a ? 2 : 0, hi = a ? O : 2; double Na = 0, tot = 0; for (int o = lo; o < hi; o++) for (int k = 0; k < n; k++) if (k != i) for (int j = 0; j < n; j++) Na += RW[o][k][j];
    for (int o = lo; o < hi; o++) {
      double st = 0, mv[KM] = {0}, mt = 0, p0 = 0; for (int j = 0; j < n; j++) p0 += PR[o][i][j];
      for (int k = 0; k < n; k++) if (k != i) for (int j = 0; j < n; j++) { if (j == k) st += RW[o][k][j]; else { mv[j] += RW[o][k][j]; mt += RW[o][k][j]; } }
      double e = (st + mt + p0) / (Na + 1), ps = (st + .5) / (st + mt + 1);
      for (int j = 0; j < n; j++) { BR[o][i][j] = e * (ps * (j == i) + (1 - ps) * (mv[j] + PR[o][i][j] / p0) / (mt + 1)); tot += BR[o][i][j] + RW[o][i][j]; }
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
static double score(int n, long a, long e, const signed char *ob, double A_[O][KM][KM], const double *p0) { /* minus log2 chance of rows a..e, write frozen */
  double p[KM], L = 0; memcpy(p, p0, n * 8);
  for (long t = a; t < e; t++) { double q[KM], z = 0; for (int j = 0; j < n; j++) { q[j] = 0; for (int i = 0; i < n; i++) q[j] += p[i] * A_[(int)ob[t]][i][j]; z += q[j]; } for (int j = 0; j < n; j++) p[j] = q[j] / z; L -= log2(z); }
  return L;
}
int main(int argc, char **argv) {
  long seed = atol(argv[1]), T = atol(argv[2]); int L = atoi(argv[3]), n = atoi(argv[4]); double C = atof(argv[5]); long R = atol(argv[8]); int half = !strcmp(argv[9], "half"), pool = half || !strcmp(argv[9], "pool"), seen = !strcmp(argv[10], "seen"); int vb = !strcmp(argv[6], "vb"), watch = !strcmp(argv[7], "watch");
  double ds[3]; best(ds); double pb[3] = {QH, 1, 0};
  for (int d = 0; d < 2; d++) for (int y = 0; y < 2; y++) TR[0][(y ? 2 : 0) * 3 + 1 + d] = SHOW * (d ? 1 - QH : QH) * ((y ? .1 : .9) + (d ? 0 : (y ? .8 : -.8)));
  TR[0][0] = 1 - SHOW; for (int s = 1; s < 3; s++) { TR[s][3] = .1 + .8 * pb[s]; TR[s][0] = 1 - TR[s][3]; }
  printf("%s %s ", argv[9], argv[10]); printf("R=%ld seed=%ld lives=%d K=%d fade=%g %s %s true best thresholds %.3f %.3f %.3f\n", R, seed, L, n, C, argv[6], argv[7], ds[0], ds[1], ds[2]);
  double bits = 0, sum[6] = {0}, sq[6] = {0}, br[3] = {0}, bl[3] = {0}, bd[3] = {0}, be[3] = {0}, shut[3] = {0}, open1[3] = {0}; double *fin = malloc(L * 8); int lk[3] = {0};
  for (int l = 0; l < L; l++) {
    S[0] = 0x9E3779B97F4A7C15ull * (seed * 100003 + l + 1); S[1] = S[0] ^ 0xD1B54A32D192ED03ull; for (int i = 0; i < 50; i++) rnd();
    uint64_t keepS[2] = {S[0], S[1]}; long start = atol(argv[11]); S[0] = 0xA0761D6478BD642Full * (start * 1009 + l + 7); S[1] = S[0] ^ 0xE7037ED1A0B428DBull; for (int i = 0; i < 50; i++) rnd();
    static signed char ob[1000001]; double tb = 0; static double SA[O][KM][KM], RS[O][KM][KM]; double sp[KM];
    double cb = 0, le = 0, lg = 0; printf("LIFE %d", l);
    memset(E, 0, sizeof E);
    for (int s = 0; s < n; s++) for (int a = 0; a < 2; a++) {  /* birth: one row's worth per content and act, uneven so contents can differ */
      double t = 0; for (int o = a ? 2 : 0; o < (a ? O : 2); o++) for (int j = 0; j < n; j++) t += PR[o][s][j] = -log(1 - rnd());
      for (int o = a ? 2 : 0; o < (a ? O : 2); o++) for (int j = 0; j < n; j++) PR[o][s][j] /= t;
    }
    if (seen) for (int o = 0; o < O; o++) { int g = (int)(n * rnd()); for (int s = 0; s < n; s++) for (int j = 0; j < n; j++) PR[o][s][j] = (.9 * (j == g) + .1 / n) / (o < 2 ? 2 : O - 2); }
    S[0] = keepS[0]; S[1] = keepS[1];
    static double Q[M][KM]; double phi[KM], beta[KM] = {0}, loss = 0, lb[3] = {0}, ld[3] = {0}; int nq = 0;
    for (int i = 0; i < n; i++) phi[i] = R ? i == 0 : 1. / n;
    if (R) { memset(A, 0, sizeof A); for (int i = 0; i < 3; i++) { A[0][i][i] += 1 - REP[0]; A[1][i][0] += REP[0];
      for (int v = 0; v < W; v++) { int s2 = v % 3 == 1 ? 1 : v % 3 == 2 ? 2 : i; A[2 + 2 * v][i][s2] += TR[i][v] * (1 - REP[1]); A[3 + 2 * v][i][0] += TR[i][v] * REP[1]; } } }
    int s = 0, bit = rnd() < QH, m = 0; long next = 1; double T1[2][KM][KM], rr[KM];
    for (long t = 1; t <= T; t++) {
      if (t >= next) {                                      /* compute saver: re-read every 0.5% more rows */
        next = t + 1 + t / 200;
        static double RW[O][KM][KM], BR[O][KM][KM];
        for (int o = 0; o < O; o++) for (int i = 0; i < n; i++) for (int j = 0; j < n; j++) { double c = 0; for (int k = 0; k < n; k++) c += phi[k] * E[k][o][i][j]; RW[o][i][j] = c; BR[o][i][j] = PR[o][i][j]; }
        if (pool) for (int i = 0; i < n; i++) for (int a = 0; a < 2; a++) {
          int lo = a ? 2 : 0, hi = a ? O : 2; double Na = 0; for (int o = lo; o < hi; o++) for (int k = 0; k < n; k++) if (k != i && !half) for (int j = 0; j < n; j++) Na += RW[o][k][j];
          for (int o = lo; o < hi; o++) {
            double st = 0, mv[KM] = {0}, mt = 0, p0 = 0; for (int j = 0; j < n; j++) p0 += PR[o][i][j];
            for (int k = 0; k < n; k++) if (k != i && !half) for (int j = 0; j < n; j++) { if (j == k) st += RW[o][k][j]; else { mv[j] += RW[o][k][j]; mt += RW[o][k][j]; } }
            double e = (st + mt + p0) / (Na + 1), ps = (st + .5) / (st + mt + 1);
            for (int j = 0; j < n; j++) BR[o][i][j] = e * (ps * (j == i) + (1 - ps) * (mv[j] + PR[o][i][j] / p0) / (mt + 1));
          }
        }
        for (int i = 0; i < n; i++) for (int a = 0; a < 2; a++) {
          double tot = 0; int lo = a ? 2 : 0, hi = a ? O : 2;
          for (int j = 0; j < n; j++) T1[a][i][j] = 0;
          for (int o = lo; o < hi; o++) for (int j = 0; j < n; j++) { double c = BR[o][i][j] + RW[o][i][j]; CT[o][i][j] = c; tot += c; }
          if (a) rr[i] = 0;
          for (int o = lo; o < hi; o++) for (int j = 0; j < n; j++) { double g = CT[o][i][j] / tot; T1[a][i][j] += g; if (a) rr[i] += g * VAL[(o - 2) / 2 / 3]; if (t > R) A[o][i][j] = vb ? exp(psi(CT[o][i][j]) - psi(tot)) + 1e-300 : g; }
        }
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
      double q[KM], bk[KM][KM], tot = 0, keep = 1 - C / (t + C);
      for (int j = 0; j < n; j++) { q[j] = 0; for (int i = 0; i < n; i++) q[j] += bk[i][j] = phi[i] * A[o][i][j]; tot += q[j]; }
      for (int j = 0; j < n; j++) for (int i = 0; i < n; i++) bk[i][j] = q[j] > 1e-290 ? bk[i][j] / q[j] : phi[i];
      memset(F, 0, sizeof F);
      for (int j = 0; j < n; j++) { for (int i = 0; i < n; i++) { double f = keep * bk[i][j]; if (f > 1e-12) { double *x = &F[j][0][0][0], *y = &E[i][0][0][0]; for (int k = 0; k < O * KM * KM; k++) x[k] += f * y[k]; } }
        for (int i = 0; i < n; i++) F[j][o][i][j] += bk[i][j]; }
      memcpy(E, F, sizeof E);
      for (int j = 0; j < n; j++) phi[j] = q[j] / tot;
      if (t > T / 2) bits += log(tl / tot);
      cb += log(tl / tot) / log(2); ob[t - 1] = o; if (t > T / 2) tb -= log2(tl);
      if (t == T / 2) { for (int q0 = 0; q0 < O; q0++) for (int i = 0; i < n; i++) for (int j = 0; j < n; j++) { RS[q0][i][j] = 0; for (int k = 0; k < n; k++) RS[q0][i][j] += q[k] / tot * E[k][q0][i][j]; }
        count_read(n, RS, SA); for (int j = 0; j < n; j++) sp[j] = q[j] / tot; }
      s = s2;
      if (m < 6 && t == MARK[m]) { printf(" %.1f", cb); sum[m] += loss; sq[m] += loss * loss; m++; }
    }
    { long H = T / 2; double s0 = score(n, H, T, ob, SA, sp) - tb; printf(" | %.0f", s0); static double B[O][KM][KM], RW[O][KM][KM]; double p[KM]; memcpy(B, SA, sizeof B);
      for (int it = 1; it <= 300; it++) { replay(n, H, ob, C, B, RW, p);
        if (it == 1) { double d = 0, c = 0; for (int o = 0; o < O; o++) for (int i = 0; i < n; i++) for (int j = 0; j < n; j++) { d += fabs(RW[o][i][j] - RS[o][i][j]); c += RS[o][i][j]; } printf(" moved %.3f", d / 2 / c); }
        count_read(n, RW, B); if (it == 1 || it == 3 || it == 10 || it == 30 || it == 100 || it == 300) { double e0[KM]; memcpy(e0, p, sizeof e0); printf(" %.0f", score(n, H, T, ob, B, e0) - tb); } } }
    printf(" %.4f %.4f\n", le / (T - T / 2), lg / (T - T / 2)); fin[l] = loss; for (int i = 0; i < 3; i++) lk[i] += lb[i] > 0 && (ld[i] / lb[i] < .01 || ld[i] / lb[i] > .995);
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

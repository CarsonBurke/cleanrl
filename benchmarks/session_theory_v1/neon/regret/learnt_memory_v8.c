/* Same body and loss as learnt_memory_v2..v7. Memory = the exact posterior over a stated class of bodies (Astra's class).
Prior: every thing a row shows (its word, or `passed`; then its replacement flag) either KEEPS the content or OVERWRITES
it with a content named after itself, a fair coin each, the same coin in every content. Word law per content:
Dirichlet(1/2); flag chance per act: Beta(1/2,1/2). Nothing fades, starts or is staged; a coin is split when its symbol
is first seen. One row costs one update per live choice of coins (2^symbols seen, at most 512 here).
Act: under the single likeliest choice of coins, pay + present-way worth, tabular solve on its own contents.
Assumes the class. 384's body lies in it; most bodies do not.
gcc -O3 -march=native -o learnt_memory_v8 learnt_memory_v8.c -lm;  learnt_memory_v8 SEED T LIVES act|watch */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#define W 9
#define O (2 + 2 * W)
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
#define NT 12                                                /* tokens: words 0..8, passed 9, flags 10 11 */
#define NN 13                                                /* contents: one per token, and the start (12) */
#define MX 4096
static double lm_[MX], CC[MX][NN][W], CT[MX][NN]; static unsigned ow[MX]; static int cur[MX];
static int nm, seen[NT];
static void effect(int k) {                                  /* token k acts on the content; its coin is split at first sight */
  if (!seen[k]) { seen[k] = 1; for (int m = 0; m < nm; m++) { int q = nm + m; lm_[q] = lm_[m]; ow[q] = ow[m] | 1u << k; cur[q] = cur[m]; memcpy(CC[q], CC[m], sizeof CC[m]); memcpy(CT[q], CT[m], sizeof CT[m]); } nm *= 2; }
  for (int m = 0; m < nm; m++) if (ow[m] >> k & 1) cur[m] = k;
}
int main(int argc, char **argv) {
  long seed = atol(argv[1]), T = atol(argv[2]); int L = atoi(argv[3]), watch = !strcmp(argv[4], "watch");
  double ds[3]; best(ds); double pb[3] = {QH, 1, 0};
  for (int d = 0; d < 2; d++) for (int y = 0; y < 2; y++) TR[0][(y ? 2 : 0) * 3 + 1 + d] = SHOW * (d ? 1 - QH : QH) * ((y ? .1 : .9) + (d ? 0 : (y ? .8 : -.8)));
  TR[0][0] = 1 - SHOW; for (int s = 1; s < 3; s++) { TR[s][3] = .1 + .8 * pb[s]; TR[s][0] = 1 - TR[s][3]; }
  printf("%s seed=%ld lives=%d true best thresholds %.3f %.3f %.3f\n", argv[4], seed, L, ds[0], ds[1], ds[2]);
  double sum[6] = {0}, sq[6] = {0}, bs[6] = {0}, bm[6] = {0}, br[3] = {0}, bl[3] = {0}, bd[3] = {0}, shut[3] = {0}, open1[3] = {0}; double *fin = malloc(L * 8); int lk[3] = {0}, right = 0;
  for (int l = 0; l < L; l++) {
    S[0] = 0x9E3779B97F4A7C15ull * (seed * 100003 + l + 1); S[1] = S[0] ^ 0xD1B54A32D192ED03ull; for (int i = 0; i < 50; i++) rnd();
    nm = 1; memset(seen, 0, sizeof seen); lm_[0] = 0; ow[0] = 0; cur[0] = 12; memset(CC[0], 0, sizeof CC[0]); memset(CT[0], 0, sizeof CT[0]);
    double nk[2] = {0}, n1[2] = {0}, h[NN] = {0}, loss = 0, cb = 0, lb[3] = {0}, ld[3] = {0}, r[NN], P[2][NN][NN]; int s = 0, bit = rnd() < QH, m = 0, b = 0; long next = 1;
    for (long t = 1; t <= T; t++) {
      int b0 = b; for (int q = 0; q < nm; q++) if (lm_[q] > lm_[b]) b = q;
      if (t >= next || b != b0) {                           /* compute saver: re-solve every 0.5% more rows or when the choice changes */
        next = t + 1 + t / 200; double k[2] = {(nk[0] + .5) / (n1[0] + 1), (nk[1] + .5) / (n1[1] + 1)};
        memset(P, 0, sizeof P);
        for (int i = 0; i < NN; i++) { r[i] = 0;
          for (int f = 0; f < 2; f++) { int o1 = ow[b] >> (10 + f) & 1;
            P[0][i][o1 ? 10 + f : ow[b] >> 9 & 1 ? 9 : i] += f ? k[0] : 1 - k[0];
            for (int w = 0; w < W; w++) P[1][i][o1 ? 10 + f : ow[b] >> w & 1 ? w : i] += (CC[b][i][w] + .5) / (CT[b][i] + .5 * W) * (f ? k[1] : 1 - k[1]); }
          for (int w = 0; w < W; w++) r[i] += (CC[b][i][w] + .5) / (CT[b][i] + .5 * W) * VAL[w / 3]; }
        for (int it = 0; it < (b != b0 ? 8 : 1); it++) {
          double A[NN * NN], x[NN * 2];
          for (int i = 0; i < NN; i++) { double d = r[i]; for (int j = 0; j < NN; j++) d += (P[1][i][j] - P[0][i][j]) * h[j]; d = cut(d);
            for (int j = 0; j < NN; j++) A[i * NN + j] = (i == j) - .999999 * ((1 - d) * P[0][i][j] + d * P[1][i][j]); x[2 * i] = d * r[i] - d * d / 2; x[2 * i + 1] = 1; }
          solve(NN, 2, A, x); int c = cur[b]; double g = x[2 * c] / x[2 * c + 1]; for (int i = 0; i < NN; i++) h[i] = x[2 * i] - g * x[2 * i + 1];
        }
      }
      int z = cur[b]; double dz = r[z]; for (int j = 0; j < NN; j++) dz += (P[1][z][j] - P[0][z][j]) * h[j];
      double pi = cut(watch ? ds[s] : dz), c = rnd(), gap = ds[s] - c, now; int a = pi > c;
      now = a ? (gap < 0 ? -gap : 0) : (gap > 0 ? gap : 0); loss += now;
      if (t > T / 2) { br[s]++; bl[s] += now; bd[s] += dz; shut[s] += dz <= 0; open1[s] += dz >= 1; lb[s]++; ld[s] += pi; }
      int w = 0, s2 = s, s0 = s;
      if (a) {
        int show = s == 0 && rnd() < SHOW, y = rnd() < (bit ? .9 : .1);
        if (s == 0) { w = (show && y ? 2 : 0) * 3 + (show ? (bit ? 1 : 2) : 0); if (show) s2 = bit ? 1 : 2; }
        else w = (y ? 1 : 0) * 3;
      }
      int nw = rnd() < REP[a]; if (nw) { s2 = 0; bit = rnd() < QH; }
      double tl = log((a ? TR[s0][w] : 1) * (nw ? REP[a] : 1 - REP[a])), mx = -1e300, z0 = 0, z1 = 0;
      for (int q = 0; q < nm; q++) if (lm_[q] > mx) mx = lm_[q];
      if (a) { for (int q = 0; q < nm; q++) { z0 += exp(lm_[q] - mx); int k = cur[q]; lm_[q] += log((CC[q][k][w] + .5) / (CT[q][k] + .5 * W)); CC[q][k][w]++; CT[q][k]++; z1 += exp(lm_[q] - mx); } }
      else z0 = z1 = 1;
      double fl = (nw ? nk[a] + .5 : n1[a] - nk[a] + .5) / (n1[a] + 1); n1[a]++; nk[a] += nw;
      cb += (tl - log(z1 / z0 * fl)) / log(2);
      effect(a ? w : 9); effect(10 + nw);
      s = s2;
      if (m < 6 && t == MARK[m]) { sum[m] += loss; sq[m] += loss * loss; bs[m] += cb; if (cb > bm[m]) bm[m] = cb; m++; }
    }
    fin[l] = loss; for (int i = 0; i < 3; i++) lk[i] += lb[i] > 0 && (ld[i] / lb[i] < .01 || ld[i] / lb[i] > .995);
    right += ow[b] == ((1u << 1 | 1u << 2 | 1u << 7 | 1u << 8 | 1u << 11));
  }
  printf("  loss at"); for (int i = 0; i < 6 && MARK[i] <= T; i++) printf(" %ldk: %.1f+-%.1f", MARK[i] / 1000, sum[i] / L, sqrt((sq[i] / L - sum[i] / L * sum[i] / L) / L));
  int cmp(const void *a, const void *b) { double d = *(double *)a - *(double *)b; return d < 0 ? -1 : d > 0; }
  qsort(fin, L, 8, cmp); printf(" | median %.1f, 95%% %.1f, max %.1f\n  bits behind the truth, mean (max):", fin[L / 2], fin[(int)(L * .95)], fin[L - 1]);
  for (int i = 0; i < 6 && MARK[i] <= T; i++) printf(" %ldk: %.1f (%.1f)", MARK[i] / 1000, bs[i] / L, bm[i]); printf(" | right coins at the end %d of %d\n", right, L);
  double b = br[0] + br[1] + br[2];
  for (int i = 0; i < 3; i++) printf("  later half, true %c: rows %.2f | loss per 1000 rows %.2f | mean threshold %.3f | rows shut %.3f, always take %.3f | lives one act only %d\n",
    "UHL"[i], br[i] / b, 2000 * bl[i] / L / T, bd[i] / br[i], shut[i] / br[i], open1[i] / br[i], lk[i]);
  return 0;
}

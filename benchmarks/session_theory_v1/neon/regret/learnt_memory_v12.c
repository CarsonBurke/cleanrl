/* v8 with at most B joint readings (whole choices of coins) kept: after each row the B likeliest stay, ties at random,
the rest are gone for good. Each kept reading carries its own exact counts, so ties between symbols survive, unlike v10/v11
which blur readings into one belief per symbol. Also ranks the true choice of coins at every row while it is kept.
Same class and same act rule as v8; B = 4096 is v8.
gcc -O3 -march=native -o learnt_memory_v12 learnt_memory_v12.c -lm;  learnt_memory_v12 SEED T LIVES act|watch B
B < 1 means no fixed number: B is then the belief that may be dropped over a whole life. By row t at most B t/(t+1) is
spent, lightest readings first, each priced at its share of what is still kept (at least its true share). Under the
prior the true reading is then ever dropped with chance at most B, for any acts. */
/* A last argument "swap" changes the body: `replaced` then turns good into bad and bad into good (an unknown content is
still redrawn), which no keep-or-overwrite class can hold. */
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
static int SW[3];                                           /* where `replaced` sends each true content */
static void best(double *ds) {
  double h[3] = {0}, b[3] = {QH, 1, 0};
  for (int it = 0; it < 400000; it++) {
    double v[3];
    for (int i = 0; i < 3; i++) {
      double q0 = (1 - REP[0]) * h[i] + REP[0] * h[SW[i]], st = i ? h[i] : (1 - SHOW) * h[0] + SHOW * (QH * h[1] + (1 - QH) * h[2]);
      double sr = i ? h[SW[i]] : (1 - SHOW) * h[SW[0]] + SHOW * (QH * h[SW[1]] + (1 - QH) * h[SW[2]]);
      double d = .1 + .8 * b[i] + (1 - REP[1]) * st + REP[1] * sr - q0;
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
static uint64_t tie = 88172645463325252ull;                /* own stream, so the body's luck is the same for every B */
static int B_; static double eps, spent, *srt; static long T_;
static int cx(const void *a, const void *b) { double d = srt[*(int *)a] - srt[*(int *)b]; return d < 0 ? -1 : d > 0; }
static void prune(void) {
  static double key[MX]; static int ix[MX]; char keep[MX] = {0};
  if (eps > 0) {
    if (nm == 1) return;
    double mx = -1e300, z = 0; for (int q = 0; q < nm; q++) if (lm_[q] > mx) mx = lm_[q];
    for (int q = 0; q < nm; q++) { z += key[q] = exp(lm_[q] - mx); ix[q] = q; } srt = key; qsort(ix, nm, sizeof(int), cx);
    double may = eps * T_ / (T_ + 1.) - spent, d = 0; int i = 0; while (i < nm - 1 && (d + key[ix[i]]) / z <= may) d += key[ix[i++]];
    spent += d / z; if (!i) return; for (; i < nm; i++) keep[ix[i]] = 1;
  } else {
  if (nm <= B_) return;
  for (int q = 0; q < nm; q++) { tie ^= tie << 13; tie ^= tie >> 7; tie ^= tie << 17; key[q] = lm_[q] + 1e-9 * (tie >> 11) * 0x1.0p-53; ix[q] = q; }
  for (int i = 0; i < B_; i++) { int x = i; for (int q = i + 1; q < nm; q++) if (key[ix[q]] > key[ix[x]]) x = q; int v = ix[i]; ix[i] = ix[x]; ix[x] = v; }
  for (int i = 0; i < B_; i++) keep[ix[i]] = 1; }
  int n = 0; for (int q = 0; q < nm; q++) if (keep[q]) { if (n != q) { lm_[n] = lm_[q]; ow[n] = ow[q]; cur[n] = cur[q]; memcpy(CC[n], CC[q], sizeof CC[q]); memcpy(CT[n], CT[q], sizeof CT[q]); } n++; }
  nm = n;
}
int main(int argc, char **argv) {
  long seed = atol(argv[1]), T = atol(argv[2]); int L = atoi(argv[3]), watch = !strcmp(argv[4], "watch"); B_ = atoi(argv[5]); eps = atof(argv[5]) < 1 ? atof(argv[5]) : 0; double wid[6] = {0}, all = 0; int top = 0; int worst[4096], gone = 0; double rk[6] = {0};
  if (argc > 6 && !strcmp(argv[6], "swap")) { SW[1] = 2; SW[2] = 1; }
  double ds[3]; best(ds); double pb[3] = {QH, 1, 0};
  for (int d = 0; d < 2; d++) for (int y = 0; y < 2; y++) TR[0][(y ? 2 : 0) * 3 + 1 + d] = SHOW * (d ? 1 - QH : QH) * ((y ? .1 : .9) + (d ? 0 : (y ? .8 : -.8)));
  TR[0][0] = 1 - SHOW; for (int s = 1; s < 3; s++) { TR[s][3] = .1 + .8 * pb[s]; TR[s][0] = 1 - TR[s][3]; }
  printf("%s seed=%ld lives=%d true best thresholds %.3f %.3f %.3f\n", argv[4], seed, L, ds[0], ds[1], ds[2]);
  double sum[6] = {0}, sq[6] = {0}, bs[6] = {0}, bm[6] = {0}, br[3] = {0}, bl[3] = {0}, bd[3] = {0}, shut[3] = {0}, open1[3] = {0}; double *fin = malloc(L * 8); int lk[3] = {0}, right = 0;
  for (int l = 0; l < L; l++) {
    S[0] = 0x9E3779B97F4A7C15ull * (seed * 100003 + l + 1); S[1] = S[0] ^ 0xD1B54A32D192ED03ull; for (int i = 0; i < 50; i++) rnd();
    spent = 0; nm = 1; memset(seen, 0, sizeof seen); lm_[0] = 0; ow[0] = 0; cur[0] = 12; memset(CC[0], 0, sizeof CC[0]); memset(CT[0], 0, sizeof CT[0]);
    double nk[2] = {0}, n1[2] = {0}, h[NN] = {0}, loss = 0, cb = 0, lb[3] = {0}, ld[3] = {0}, r[NN], P[2][NN][NN]; unsigned owb = 0; int wr = 0, lost = 0, s = 0, bit = rnd() < QH, m = 0, b = 0; long next = 1;
    for (long t = 1; t <= T; t++) {
      int b0 = b < nm ? b : 0; b = b0; for (int q = 0; q < nm; q++) if (lm_[q] > lm_[b]) b = q;
      if (t >= next || b != b0 || ow[b] != owb) {                           /* compute saver: re-solve every 0.5% more rows or when the choice changes */
        next = t + 1 + t / 200; double k[2] = {(nk[0] + .5) / (n1[0] + 1), (nk[1] + .5) / (n1[1] + 1)};
        memset(P, 0, sizeof P);
        for (int i = 0; i < NN; i++) { r[i] = 0;
          for (int f = 0; f < 2; f++) { int o1 = ow[b] >> (10 + f) & 1;
            P[0][i][o1 ? 10 + f : ow[b] >> 9 & 1 ? 9 : i] += f ? k[0] : 1 - k[0];
            for (int w = 0; w < W; w++) P[1][i][o1 ? 10 + f : ow[b] >> w & 1 ? w : i] += (CC[b][i][w] + .5) / (CT[b][i] + .5 * W) * (f ? k[1] : 1 - k[1]); }
          for (int w = 0; w < W; w++) r[i] += (CC[b][i][w] + .5) / (CT[b][i] + .5 * W) * VAL[w / 3]; }
        for (int it = 0; it < (b != b0 || ow[b] != owb ? 8 : 1); it++) {
          double A[NN * NN], x[NN * 2];
          for (int i = 0; i < NN; i++) { double d = r[i]; for (int j = 0; j < NN; j++) d += (P[1][i][j] - P[0][i][j]) * h[j]; d = cut(d);
            for (int j = 0; j < NN; j++) A[i * NN + j] = (i == j) - .999999 * ((1 - d) * P[0][i][j] + d * P[1][i][j]); x[2 * i] = d * r[i] - d * d / 2; x[2 * i + 1] = 1; }
          solve(NN, 2, A, x); int c = cur[b]; double g = x[2 * c] / x[2 * c + 1]; for (int i = 0; i < NN; i++) h[i] = x[2 * i] - g * x[2 * i + 1];
        }
      }
      owb = ow[b]; int z = cur[b]; double dz = r[z]; for (int j = 0; j < NN; j++) dz += (P[1][z][j] - P[0][z][j]) * h[j];
      double pi = cut(watch ? ds[s] : dz), c = rnd(), gap = ds[s] - c, now; int a = pi > c;
      now = a ? (gap < 0 ? -gap : 0) : (gap > 0 ? gap : 0); loss += now;
      if (t > T / 2) { br[s]++; bl[s] += now; bd[s] += dz; shut[s] += dz <= 0; open1[s] += dz >= 1; lb[s]++; ld[s] += pi; }
      int w = 0, s2 = s, s0 = s;
      if (a) {
        int show = s == 0 && rnd() < SHOW, y = rnd() < (bit ? .9 : .1);
        if (s == 0) { w = (show && y ? 2 : 0) * 3 + (show ? (bit ? 1 : 2) : 0); if (show) s2 = bit ? 1 : 2; }
        else w = (y ? 1 : 0) * 3;
      }
      int nw = rnd() < REP[a]; if (nw) { double u = rnd(); if (SW[1] && s2) { s2 = SW[s2]; bit = !bit; } else { s2 = 0; bit = u < QH; } }
      double tl = log((a ? TR[s0][w] : 1) * (nw ? REP[a] : 1 - REP[a])), mx = -1e300, z0 = 0, z1 = 0;
      for (int q = 0; q < nm; q++) if (lm_[q] > mx) mx = lm_[q];
      if (a) { for (int q = 0; q < nm; q++) { z0 += exp(lm_[q] - mx); int k = cur[q]; lm_[q] += log((CC[q][k][w] + .5) / (CT[q][k] + .5 * W)); CC[q][k][w]++; CT[q][k]++; z1 += exp(lm_[q] - mx); } }
      else z0 = z1 = 1;
      double fl = (nw ? nk[a] + .5 : n1[a] - nk[a] + .5) / (n1[a] + 1); n1[a]++; nk[a] += nw;
      cb += (tl - log(z1 / z0 * fl)) / log(2);
      effect(a ? w : 9); effect(10 + nw);
      T_ = t; all += nm; if (nm > top) top = nm; prune(); s = s2; if (m < 6 && t == MARK[m]) wid[m] += nm;
      { unsigned se = 0, tr = 1u << 1 | 1u << 2 | 1u << 7 | 1u << 8 | 1u << 11; for (int k = 0; k < NT; k++) se |= (unsigned)seen[k] << k; int q = 0; while (q < nm && ow[q] != (tr & se)) q++;
        if (q == nm) lost = 1; else { int c = 1; for (int x = 0; x < nm; x++) c += lm_[x] > lm_[q] + 1e-9; if (c > wr) wr = c; if (m < 6 && t == MARK[m]) rk[m] += c; } }
      if (m < 6 && t == MARK[m]) { sum[m] += loss; sq[m] += loss * loss; bs[m] += cb; if (cb > bm[m]) bm[m] = cb; m++; }
    }
    fin[l] = loss; worst[l] = wr; gone += lost; for (int i = 0; i < 3; i++) lk[i] += lb[i] > 0 && (ld[i] / lb[i] < .01 || ld[i] / lb[i] > .995);
    right += ow[b] == ((1u << 1 | 1u << 2 | 1u << 7 | 1u << 8 | 1u << 11));
  }
  printf("  loss at"); for (int i = 0; i < 6 && MARK[i] <= T; i++) printf(" %ldk: %.1f+-%.1f", MARK[i] / 1000, sum[i] / L, sqrt((sq[i] / L - sum[i] / L * sum[i] / L) / L));
  int cmp(const void *a, const void *b) { double d = *(double *)a - *(double *)b; return d < 0 ? -1 : d > 0; }
  qsort(fin, L, 8, cmp); printf(" | median %.1f, 95%% %.1f, max %.1f\n  bits behind the truth, mean (max):", fin[L / 2], fin[(int)(L * .95)], fin[L - 1]);
  for (int i = 0; i < 6 && MARK[i] <= T; i++) printf(" %ldk: %.1f (%.1f)", MARK[i] / 1000, bs[i] / L, bm[i]); printf(" | right coins at the end %d of %d\n", right, L);
  int ci(const void *a, const void *b) { return *(int *)a - *(int *)b; } qsort(worst, L, 4, ci);
  printf("  true reading thrown away in %d of %d lives | its worst rank ever: median %d, 90%% %d, max %d | mean rank (kept) at marks", gone, L, worst[L / 2], worst[(int)(L * .9)], worst[L - 1]);
  for (int i = 0; i < 6 && MARK[i] <= T; i++) printf(" %.1f", rk[i] / (L - gone + 1e-9)); printf("\n  B or eps %s | readings updated per row: mean %.1f, most %d | kept at marks", argv[5], all / L / T, top); for (int i = 0; i < 6 && MARK[i] <= T; i++) printf(" %.1f", wid[i] / L); printf("\n");
  double b = br[0] + br[1] + br[2];
  for (int i = 0; i < 3; i++) printf("  later half, true %c: rows %.2f | loss per 1000 rows %.2f | mean threshold %.3f | rows shut %.3f, always take %.3f | lives one act only %d\n",
    "UHL"[i], br[i] / b, 2000 * bl[i] / L / T, bd[i] / br[i], shut[i] / br[i], open1[i] / br[i], lk[i]);
  return 0;
}

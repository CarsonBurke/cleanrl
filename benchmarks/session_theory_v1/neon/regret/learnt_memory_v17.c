/* v16 with room contested only among readings born together. A fresh reading must learn before it can win, and ranked by
weight against old readings it is dropped within rows. When a useful start began is not known, so starts of every age are
kept, spaced by doubling: of three neighbouring births, if the oldest is less than twice as old as the youngest the middle
one goes (the oldest instead if the middle one is the heaviest of all). ROOM is shared alike by the births alive, about
log(rows) of them. All dropped belief of a row goes to the one birth of that row.
v13 with nothing thrown away: the belief of the readings dropped at a row goes, in full, to one new reading that knows
nothing and starts here. A dropped truth is thus back as itself with its counts forgotten, and must be learnt again: no
budget, fade or restart rate, only ROOM (EPS is not used; pass 0). Starting afresh also covers a body that changes.
v12's whole readings with the class opened up. A reading = a table (content, symbol) -> content over 13 contents (the
start and one name per symbol), each entry drawn when first needed, plus its own exact counts. An entry is of one of three
kinds: stay, the symbol's own name, some other name (evenly). Per symbol the three kinds have one Dirichlet(C) chance,
shared by all contents and summed out, so what a symbol did to some contents sets the chance for a content never tried.
C = 0: instead the symbol uses any nonempty set of the three kinds, all 7 alike, Dirichlet(1) inside the set, so a rule
without exceptions so far gains weight on its own. Neither keep nor overwrite is assumed to hold for all contents. Lightest readings are dropped under a lifetime budget EPS
(PruneBudget.lean); at most CAP are held, and belief dropped only because of CAP is reported as forced.
Budget sorting is by mass in bins of 1/4 bit. Act: likeliest reading, unknown entries at their mean, pay + present worth.
gcc -O3 -march=native -o learnt_memory_v17 learnt_memory_v17.c -lm;  learnt_memory_v17 SEED T LIVES act|watch EPS C CAP */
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
typedef struct { double lm; int cur, born; signed char tb[NN][NT]; unsigned char kc[NT][3]; int CT[NN], CC[NN][W]; } rd;
static rd *R; static int nm, cap, top; static double eps, C_, spent, forced; static long T_; static double *lg;  /* lg[i] = log(i / 2) */
#define GM 128
static int birth[GM], G; static double pend; static long births;  /* births alive, oldest first; belief dropped this row (log) */
static double ladd(double a, double b) { return a == -INFINITY ? b : b == -INFINITY ? a : a > b ? a + log1p(exp(b - a)) : b + log1p(exp(a - b)); }
static int gid(int born) { int g = 0; while (birth[g] != born) g++; return g; }
static void prune(void) {                                    /* the heaviest cap / G of each birth stay */
  static double mx[GM]; static int bn[GM][402], c[GM], part[GM], one[GM], left[GM]; int room = cap / G > 0 ? cap / G : 1;
  for (int g = 0; g < G; g++) { mx[g] = -INFINITY; left[g] = 0; memset(bn[g], 0, sizeof bn[g]); }
  for (int q = 0; q < nm; q++) { int g = gid(R[q].born); left[g]++; if (R[q].lm > mx[g]) mx[g] = R[q].lm; }
#define BIN(q, g) ({ double x_ = (mx[g] - R[q].lm) * (4 / M_LN2); x_ > 400 ? 401 : (int)x_; })
  int any = 0; for (int g = 0; g < G; g++) any |= left[g] > room; if (!any) return;
  for (int q = 0; q < nm; q++) { int g = gid(R[q].born); bn[g][BIN(q, g)]++; }
  for (int g = 0; g < G; g++) { c[g] = 401; part[g] = 0; one[g] = 1; while (left[g] > room) { int o = left[g] - room; if (bn[g][c[g]] <= o && c[g] > 0) left[g] -= bn[g][c[g]--]; else { part[g] = o; left[g] = room; } } }
  int n = 0; double f[GM]; for (int g = 0; g < G; g++) f[g] = 0;
  for (int q = 0; q < nm; q++) { int g = gid(R[q].born), b = BIN(q, g);
    if (b > c[g]) { f[g] += exp(R[q].lm - mx[g]); continue; }
    if (b == c[g] && part[g]) { if (R[q].lm == mx[g] && one[g]) one[g] = 0; else { part[g]--; f[g] += exp(R[q].lm - mx[g]); continue; } }
    if (n != q) R[n] = R[q]; n++; }
  nm = n; for (int g = 0; g < G; g++) if (f[g] > 0) pend = ladd(pend, mx[g] + log(f[g]));
}
static void turn(void) {                                     /* end of row T_: thin the births, then give birth */
  int best = 0; for (int q = 1; q < nm; q++) if (R[q].lm > R[best].lm) best = q;
  int top_ = R[best].born;
  for (int g = 0; g + 2 < G;) { if (T_ + 1 - birth[g] < 2 * (T_ + 1 - birth[g + 2])) { int k = birth[g + 1] == top_ ? g : g + 1, dead = birth[k], n = 0; double m = -INFINITY;
      for (int q = 0; q < nm; q++) { if (R[q].born == dead) { m = ladd(m, R[q].lm); continue; } if (n != q) R[n] = R[q]; n++; }
      nm = n; pend = ladd(pend, m); for (int h = k; h + 1 < G; h++) birth[h] = birth[h + 1]; G--; if (g) g--; } else g++; }
  if (pend > -INFINITY) { double mx = -INFINITY; for (int q = 0; q < nm; q++) if (R[q].lm > mx) mx = R[q].lm; forced += exp(pend - mx); births++;
    rd *x = &R[nm++]; memset(x, 0, sizeof *x); memset(x->tb, -1, sizeof x->tb); x->cur = 12; x->lm = pend; x->born = T_ + 1; birth[G++] = T_ + 1; pend = -INFINITY; }
}
static double setm(const int *c) {                            /* chance of the kinds seen, summed over the 7 sets */
  static const double fa[] = {1, 1, 2, 6, 24, 120, 720, 5040, 40320, 362880, 3628800, 39916800, 479001600, 6227020800., 87178291200., 1307674368000., 20922789888000.};
  double m = 0; int n = c[0] + c[1] + c[2]; for (int S = 1; S < 8; S++) { int z = (S & 1) + (S >> 1 & 1) + (S >> 2); if ((c[0] && !(S & 1)) || (c[1] && !(S & 2)) || (c[2] && !(S & 4))) continue; m += fa[z - 1] / fa[n + z - 1]; }
  return m * fa[c[0]] * fa[c[1]] * fa[c[2]] / 7;
}
static void kinds(const unsigned char *c, double *p) {
  if (C_ > 0) { double t = c[0] + c[1] + c[2] + 3 * C_; for (int e = 0; e < 3; e++) p[e] = (c[e] + C_) / t; return; }
  static double T3[14][14][14][3]; double *h = T3[c[0]][c[1]][c[2]];
  if (h[0] == 0) { int d[3] = {c[0], c[1], c[2]}; double z = setm(d); for (int e = 0; e < 3; e++) { d[e]++; h[e] = setm(d) / z; d[e]--; } }
  memcpy(p, h, 3 * sizeof *p);
}
static void effect(int k) {
  int n0 = nm;
  for (int q = 0; q < n0; q++) {
    int i = R[q].cur; if (R[q].tb[i][k] >= 0) { R[q].cur = R[q].tb[i][k]; continue; }
    double e[3], base = R[q].lm; kinds(R[q].kc[k], e); int no = NN - 1 - (i != k); double lo = log(e[2] / no);
    for (int j = 0; j < NN; j++) if (j != i && j != k) { rd *x = &R[nm++]; *x = R[q]; x->lm = base + lo; x->tb[i][k] = j; x->kc[k][2]++; x->cur = j; }
    { rd *x = &R[nm++]; *x = R[q]; x->lm = base + log(e[1]); x->tb[i][k] = k; x->kc[k][1]++; x->cur = k; }
    R[q].lm = base + log(e[0]); R[q].tb[i][k] = i; R[q].kc[k][0]++;
  }
  if (nm > top) top = nm; prune();
}
static void row(const rd *b, int i, int k, double v, double *o) { /* o += v * where symbol k sends content i */
  if (b->tb[i][k] >= 0) { o[b->tb[i][k]] += v; return; }
  double e[3]; kinds(b->kc[k], e); int no = NN - 1 - (i != k);
  for (int j = 0; j < NN; j++) if (j != i && j != k) o[j] += v * e[2] / no;
  o[k] += v * e[1]; o[i] += v * e[0];
}
int main(int argc, char **argv) {
  int late = 0, lastb = 0;
  long seed = atol(argv[1]), T = atol(argv[2]); int L = atoi(argv[3]), watch = !strcmp(argv[4], "watch"); eps = atof(argv[5]); C_ = atof(argv[6]); cap = atoi(argv[7]);
  R = malloc(sizeof(rd) * ((cap + 2 * GM) * 14L + 16)); lg = malloc(8 * (2 * T + 64)); for (long i = 1; i < 2 * T + 64; i++) lg[i] = log(i * .5); double wid[6] = {0}, all = 0, F = 0;
  if (argc > 8 && !strcmp(argv[8], "swap")) { SW[1] = 2; SW[2] = 1; }
  double ds[3]; best(ds); double pb[3] = {QH, 1, 0};
  for (int d = 0; d < 2; d++) for (int y = 0; y < 2; y++) TR[0][(y ? 2 : 0) * 3 + 1 + d] = SHOW * (d ? 1 - QH : QH) * ((y ? .1 : .9) + (d ? 0 : (y ? .8 : -.8)));
  TR[0][0] = 1 - SHOW; for (int s = 1; s < 3; s++) { TR[s][3] = .1 + .8 * pb[s]; TR[s][0] = 1 - TR[s][3]; }
  printf("%s seed=%ld lives=%d true best thresholds %.3f %.3f %.3f\n", argv[4], seed, L, ds[0], ds[1], ds[2]);
  double sum[6] = {0}, sq[6] = {0}, bs[6] = {0}, bm[6] = {0}, br[3] = {0}, bl[3] = {0}, bd[3] = {0}, shut[3] = {0}, open1[3] = {0}; double *fin = malloc(L * 8); int lk[3] = {0};
  for (int l = 0; l < L; l++) {
    S[0] = 0x9E3779B97F4A7C15ull * (seed * 100003 + l + 1); S[1] = S[0] ^ 0xD1B54A32D192ED03ull; for (int i = 0; i < 50; i++) rnd();
    spent = forced = 0; T_ = 1; G = 1; birth[0] = 0; pend = -INFINITY; nm = 1; memset(R, 0, sizeof(rd)); memset(R[0].tb, -1, sizeof R[0].tb); R[0].cur = 12;
    double nk[2] = {0}, n1[2] = {0}, h[NN] = {0}, loss = 0, cb = 0, lb[3] = {0}, ld[3] = {0}, r[NN], P[2][NN][NN]; int s = 0, chg = 1, bit = rnd() < QH, m = 0, b = 0; long next = 1;
    for (long t = 1; t <= T; t++) {
      b = 0; for (int q = 1; q < nm; q++) if (R[q].lm > R[b].lm) b = q;
      { static signed char last[NN][NT]; chg = t == 1 || memcmp(last, R[b].tb, sizeof last); if (chg) memcpy(last, R[b].tb, sizeof last); } const rd *B = &R[b];
      if (t >= next || chg) {                           /* compute saver: re-solve every 0.5% more rows or when the choice changes */
        next = t + 1 + t / 200; double k[2] = {(nk[0] + .5) / (n1[0] + 1), (nk[1] + .5) / (n1[1] + 1)};
        memset(P, 0, sizeof P);
        for (int i = 0; i < NN; i++) { r[i] = 0;
          double m0[NN] = {0}, m1[NN] = {0}; row(B, i, 9, 1, m0); for (int w = 0; w < W; w++) row(B, i, w, (B->CC[i][w] + .5) / (B->CT[i] + .5 * W), m1);
          for (int j = 0; j < NN; j++) for (int f = 0; f < 2; f++) { if (m0[j] > 0) row(B, j, 10 + f, m0[j] * (f ? k[0] : 1 - k[0]), P[0][i]); if (m1[j] > 0) row(B, j, 10 + f, m1[j] * (f ? k[1] : 1 - k[1]), P[1][i]); }
          for (int w = 0; w < W; w++) r[i] += (B->CC[i][w] + .5) / (B->CT[i] + .5 * W) * VAL[w / 3]; }
        for (int it = 0; it < (chg ? 8 : 1); it++) {
          double A[NN * NN], x[NN * 2];
          for (int i = 0; i < NN; i++) { double d = r[i]; for (int j = 0; j < NN; j++) d += (P[1][i][j] - P[0][i][j]) * h[j]; d = cut(d);
            for (int j = 0; j < NN; j++) A[i * NN + j] = (i == j) - .999999 * ((1 - d) * P[0][i][j] + d * P[1][i][j]); x[2 * i] = d * r[i] - d * d / 2; x[2 * i + 1] = 1; }
          solve(NN, 2, A, x); int c = B->cur; double g = x[2 * c] / x[2 * c + 1]; for (int i = 0; i < NN; i++) h[i] = x[2 * i] - g * x[2 * i + 1];
        }
      }
      int z = B->cur; double dz = r[z]; for (int j = 0; j < NN; j++) dz += (P[1][z][j] - P[0][z][j]) * h[j];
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
      for (int q = 0; q < nm; q++) if (R[q].lm > mx) mx = R[q].lm;
      if (a) for (int q = 0; q < nm; q++) { rd *x = &R[q]; int k = x->cur; z0 += exp(x->lm - mx); x->lm += lg[2 * x->CC[k][w] + 1] - lg[2 * x->CT[k] + W]; x->CC[k][w]++; x->CT[k]++; z1 += exp(x->lm - mx); }
      else z0 = z1 = 1;
      double fl = (nw ? nk[a] + .5 : n1[a] - nk[a] + .5) / (n1[a] + 1); n1[a]++; nk[a] += nw;
      cb += (tl - log(z1 / z0 * fl)) / log(2);
      T_ = t; effect(a ? w : 9); effect(10 + nw); turn(); all += nm; if (m < 6 && t == MARK[m]) wid[m] += nm;
      s = s2;
      if (m < 6 && t == MARK[m]) { sum[m] += loss; sq[m] += loss * loss; bs[m] += cb; if (cb > bm[m]) bm[m] = cb; m++; }
    }
    fin[l] = loss; b = 0; for (int q = 1; q < nm; q++) if (R[q].lm > R[b].lm) b = q; if (R[b].born > 1) late++; if (R[b].born > lastb) lastb = R[b].born; for (int i = 0; i < 3; i++) lk[i] += lb[i] > 0 && (ld[i] / lb[i] < .01 || ld[i] / lb[i] > .995);
    F += forced;
  }
  printf("  loss at"); for (int i = 0; i < 6 && MARK[i] <= T; i++) printf(" %ldk: %.1f+-%.1f", MARK[i] / 1000, sum[i] / L, sqrt((sq[i] / L - sum[i] / L * sum[i] / L) / L));
  int cmp(const void *a, const void *b) { double d = *(double *)a - *(double *)b; return d < 0 ? -1 : d > 0; }
  qsort(fin, L, 8, cmp); printf(" | median %.1f, 95%% %.1f, max %.1f\n  bits behind the truth, mean (max):", fin[L / 2], fin[(int)(L * .95)], fin[L - 1]);
  for (int i = 0; i < 6 && MARK[i] <= T; i++) printf(" %ldk: %.1f (%.1f)", MARK[i] / 1000, bs[i] / L, bm[i]); printf("\n  readings after a row: mean %.1f, most before dropping %d, at marks", all / L / T, top); for (int i = 0; i < 6 && MARK[i] <= T; i++) printf(" %.1f", wid[i] / L); printf(" | belief handed to fresh readings, summed over a life %.3g\n  lives whose likeliest reading at the end was born after the start: %d of %d, latest birth %d\n", F / L, late, L, lastb); printf("  births alive at the end of the last life %d\n", G);
  double b = br[0] + br[1] + br[2];
  for (int i = 0; i < 3; i++) printf("  later half, true %c: rows %.2f | loss per 1000 rows %.2f | mean threshold %.3f | rows shut %.3f, always take %.3f | lives one act only %d\n",
    "UHL"[i], br[i] / b, 2000 * bl[i] / L / T, bd[i] / br[i], shut[i] / br[i], open1[i] / br[i], lk[i]);
  return 0;
}

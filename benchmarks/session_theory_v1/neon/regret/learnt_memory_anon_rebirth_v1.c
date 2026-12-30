/* v15 plus v16's reinjection. Each forced removal transfers its total mass to one
   new anonymous reading after that field. Common flag counts survive. Pass EPS=0.
   The hard limit excludes the one extra birth slot. Last-seen birth times are
   measurement only, and are never read by the filter or acting rule.
   v13's deterministic named table with the labels of previously unused names integrated out.
   Each particle stores one content path and a uniform injection of its anonymous contents into
   unseen names. Score the word first. Bind a new token only when it acts. Sum fresh destinations
   by multiplicity. Exact posterior weights before pruning, with the original prior over roles.
   C=0 averages the seven nonempty supports. C>0 means symmetric Dirichlet(C,C,C).
   Two shortcuts for comparison with v13 are the hard room limit and acting on the likeliest
   particle alone. Its one-row transition facts average the unresolved injection jointly over
   the word and flag. The present-way solve and compute-saving refit interval follow v13.
   gcc -O3 -march=native -o /var/tmp/oab/astra_rule/anon_birth learnt_memory_anon_rebirth_v1.c -lm
   /var/tmp/oab/astra_rule/anon_birth SEED T LIVES act|watch EPS C CAP [swap]
*/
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
typedef struct { double lm; int cur; unsigned anon, seen; int born; signed char tb[NN][NT]; unsigned char kc[NT][3]; int CT[NN], CC[NN][W]; } rd;
static rd *R; static int nm, cap, top; static double eps, C_, spent, forced; static long T_; static double *lg;  /* lg[i] = log(i / 2) */
static int field, *last;
static void prune(void) {
  if (nm == 1 || (eps == 0 && nm <= cap)) return;
  double mx = R[0].lm, z = 0; int best = 0;
  for (int q = 1; q < nm; q++) if (R[q].lm > mx) { mx = R[q].lm; best = q; }
  static double bm[402]; static int bn[402]; memset(bm, 0, sizeof bm); memset(bn, 0, sizeof bn);
#define BIN(q) ({ double x_ = (mx - R[q].lm) * (4 / M_LN2); x_ > 400 ? 401 : (int)x_; })
  for (int q = 0; q < nm; q++) { int b = BIN(q); double e = exp(R[q].lm - mx); bm[b] += e; bn[b]++; z += e; }
  double may = eps * T_ / (T_ + 1.) - spent, d = 0; int c = 401, left = nm; while (c > 0 && (d + bm[c]) / z <= may) { d += bm[c]; left -= bn[c--]; }
  spent += d / z; int part = 0; double f = 0;                /* bins <= c stay */
  while (left > cap) { int over = left - cap; if (bn[c] <= over && c > 0) { f += bm[c]; left -= bn[c--]; } else { part = over; left = cap; } }
  int n = 0;
  for (int q = 0; q < nm; q++) { int b = BIN(q); if (b > c) continue; if (b == c && part && q != best) { f += exp(R[q].lm - mx); part--; continue; } if (n != q) R[n] = R[q]; n++; }
  forced += f / z;
  nm = n;
  if (f > 0) {
    rd *x = &R[nm++];
    memset(x, 0, sizeof *x);
    memset(x->tb, -1, sizeof x->tb);
    x->cur = NT; x->born = field; x->lm = mx + log(f);
  }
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
/* Observed names occupy their own slots. anon marks the unnamed slots
   already in use. Their physical names form a uniform injection. */
#define NAMES ((1u << NT) - 1)
static int allocated;
static rd *append_reading(void) {
  if (nm == allocated) {
    allocated += allocated / 2 + 16;
    rd *more = realloc(R, sizeof(rd) * (size_t)allocated);
    if (!more) { perror("v15 particle allocation"); exit(2); }
    R = more;
  }
  return &R[nm++];
}

static void swap_slots(rd *x, int a, int b) {
  if (a == b) return;
  if (x->cur == a || x->cur == b) x->cur ^= a ^ b;
  int n = x->CT[a]; x->CT[a] = x->CT[b]; x->CT[b] = n;
  for (int w = 0; w < W; w++) {
    int c = x->CC[a][w]; x->CC[a][w] = x->CC[b][w]; x->CC[b][w] = c;
  }
  for (int t = 0; t < NT; t++) {
    signed char c = x->tb[a][t]; x->tb[a][t] = x->tb[b][t]; x->tb[b][t] = c;
    for (int i = 0; i < NN; i++) {
      int j = x->tb[i][t];
      if (j == a || j == b) x->tb[i][t] = j ^ a ^ b;
    }
  }
  if (((x->anon >> a) ^ (x->anon >> b)) & 1u) x->anon ^= (1u << a) | (1u << b);
}

static void bind_name(int k) {
  int n0 = nm;
  for (int q = 0; q < n0; q++) {
    if (R[q].seen & (1u << k)) continue;
    unsigned pool = NAMES & ~R[q].seen;
    int u = __builtin_popcount(pool);
    R[q].seen |= 1u << k;
    if (!R[q].anon) continue;
    rd old = R[q];
    unsigned unused = pool & ~old.anon;
    int first = 1;
    if (unused) {
      if (old.anon & (1u << k)) swap_slots(&R[q], k, __builtin_ctz(unused));
      R[q].lm += log((double)__builtin_popcount(unused) / u);
      first = 0;
    }
    for (unsigned mask = old.anon; mask; mask &= mask - 1) {
      rd *x = first ? &R[q] : append_reading();
      first = 0;
      *x = old;
      swap_slots(x, k, __builtin_ctz(mask));
      x->anon &= ~(1u << k);
      x->lm -= log((double)u);
    }
  }
}

static void effect(int k) {
  field++;
  bind_name(k);
  int n0 = nm;
  for (int q = 0; q < n0; q++) {
    int i = R[q].cur;
    if (R[q].tb[i][k] >= 0) { R[q].cur = R[q].tb[i][k]; continue; }
    rd old = R[q];
    double e[3]; kinds(old.kc[k], e);
    int no = NN - 1 - (i != k);
    double lo = log(e[2] / no);
    unsigned unused = NAMES & ~(old.seen | old.anon);
    unsigned separate = ((1u << NN) - 1) & ~(unused | (1u << i) | (1u << k));
    for (unsigned mask = separate; mask; mask &= mask - 1) {
      int j = __builtin_ctz(mask);
      rd *x = append_reading(); *x = old; x->lm += lo;
      x->tb[i][k] = j; x->kc[k][2]++; x->cur = j;
    }
    if (unused) {
      int j = __builtin_ctz(unused);
      rd *x = append_reading(); *x = old; x->lm += lo + log((double)__builtin_popcount(unused));
      x->anon |= 1u << j;
      x->tb[i][k] = j; x->kc[k][2]++; x->cur = j;
    }
    rd *x = append_reading(); *x = old; x->lm += log(e[1]);
    x->tb[i][k] = k; x->kc[k][1]++; x->cur = k;
    R[q].lm += log(e[0]); R[q].tb[i][k] = i; R[q].kc[k][0]++;
  }
  if (nm > top) top = nm;
  prune();
  for (int j = 0; j < nm; j++) last[R[j].born] = field;
}
/* Mean row conditional on a set of possible own slots. The other-role
   denominator differs when the incoming slot itself is the token's name. */
static void row(const rd *b, int i, int k, unsigned pool, double v, double *o) {
  if (b->tb[i][k] >= 0) { o[b->tb[i][k]] += v; return; }
  double e[3]; kinds(b->kc[k], e);
  if (b->seen & (1u << k)) pool = 1u << k;
  const int u = __builtin_popcount(pool), self = (pool >> i) & 1u;
  o[i] += v * e[0];
  for (int j = 0; j < NN; j++) {
    int own = (pool >> j) & 1u;
    if (own) o[j] += v * e[1] / u;
    if (j != i) o[j] += v * e[2] / u *
      ((double)self / (NN - 1) + (double)(u - self - own) / (NN - 2));
  }
}

/* Average the one-row facts of the selected particle. Two unseen labels
   are assigned without replacement, even when both are in one observation. */
static void mean_landing(const rd *b, int i, const double *mk, double *pass, double *take) {
  const unsigned pool = NAMES & ~b->seen;
  for (int f = 10; f <= 11; f++) {
    double common[2][NN] = {{0}};
    for (int w = 0; w <= 9; w++) {
      int act = w < W;
      double mass = act ? (b->CC[i][w] + .5) / (b->CT[i] + .5*W) : 1;
      mass *= f == 11 ? mk[act] : 1 - mk[act];
      if (b->seen & ((1u << w) | (1u << f))) {
        row(b, i, w, pool, mass, common[act]);
      } else {
        for (unsigned left = pool; left; left &= left - 1) {
          unsigned slot = 1u << __builtin_ctz(left);
          double mid[NN] = {0};
          row(b, i, w, slot, mass / __builtin_popcount(pool), mid);
          for (int j = 0; j < NN; j++) if (mid[j] > 0)
            row(b, j, f, pool ^ slot, mid[j], act ? take : pass);
        }
      }
    }
    for (int j = 0; j < NN; j++) for (int a = 0; a < 2; a++) if (common[a][j] > 0)
      row(b, j, f, pool, common[a][j], a ? take : pass);
  }
}
static int cmp(const void *a, const void *b) { double d = *(const double *)a - *(const double *)b; return d < 0 ? -1 : d > 0; }
int main(int argc, char **argv) {
  if (argc < 8) return 2;
  long seed = atol(argv[1]), T = atol(argv[2]); int L = atoi(argv[3]), watch = !strcmp(argv[4], "watch"); eps = atof(argv[5]); C_ = atof(argv[6]); cap = atoi(argv[7]);
  if (cap < 1 || cap > 10000000 || T <= 0 || L <= 0 || eps != 0 || C_ < 0) return 2;
  allocated = cap * 14 + 16; R = malloc(sizeof(rd) * (size_t)allocated); lg = malloc(8 * (2 * T + 64)); for (long i = 1; i < 2 * T + 64; i++) lg[i] = log(i * .5); double wid[6] = {0}, all = 0, F = 0;
  last = malloc((2*T + 1)*sizeof *last);
  if (!R || !lg || !last) return 2;
  if (argc > 8 && !strcmp(argv[8], "swap")) { SW[1] = 2; SW[2] = 1; }
  double ds[3]; best(ds); double pb[3] = {QH, 1, 0};
  for (int d = 0; d < 2; d++) for (int y = 0; y < 2; y++) TR[0][(y ? 2 : 0) * 3 + 1 + d] = SHOW * (d ? 1 - QH : QH) * ((y ? .1 : .9) + (d ? 0 : (y ? .8 : -.8)));
  TR[0][0] = 1 - SHOW; for (int s = 1; s < 3; s++) { TR[s][3] = .1 + .8 * pb[s]; TR[s][0] = 1 - TR[s][3]; }
  printf("%s seed=%ld lives=%d true best thresholds %.3f %.3f %.3f\n", argv[4], seed, L, ds[0], ds[1], ds[2]);
  double sum[6] = {0}, sq[6] = {0}, bs[6] = {0}, bm[6] = {0}, br[3] = {0}, bl[3] = {0}, bd[3] = {0}, shut[3] = {0}, open1[3] = {0}; double *fin = malloc(L * 8); int lk[3] = {0};
  for (int l = 0; l < L; l++) {
    S[0] = 0x9E3779B97F4A7C15ull * (seed * 100003 + l + 1); S[1] = S[0] ^ 0xD1B54A32D192ED03ull; for (int i = 0; i < 50; i++) rnd();
    field = 0; memset(last, 0, (2*T + 1)*sizeof *last); spent = forced = 0; T_ = 1; nm = 1; memset(R, 0, sizeof(rd)); memset(R[0].tb, -1, sizeof R[0].tb); R[0].cur = 12;
    double nk[2] = {0}, n1[2] = {0}, h[NN] = {0}, loss = 0, cb = 0, lb[3] = {0}, ld[3] = {0}, r[NN], P[2][NN][NN]; int s = 0, chg = 1, bit = rnd() < QH, m = 0, b = 0; long next = 1;
    for (long t = 1; t <= T; t++) {
      b = 0; for (int q = 1; q < nm; q++) if (R[q].lm > R[b].lm) b = q;
      { static signed char last[NN][NT]; chg = t == 1 || memcmp(last, R[b].tb, sizeof last); if (chg) memcpy(last, R[b].tb, sizeof last); } const rd *B = &R[b];
      if (t >= next || chg) {                           /* compute saver: re-solve every 0.5% more rows or when the choice changes */
        next = t + 1 + t / 200; double k[2] = {(nk[0] + .5) / (n1[0] + 1), (nk[1] + .5) / (n1[1] + 1)};
        memset(P, 0, sizeof P);
        for (int i = 0; i < NN; i++) { r[i] = 0;
          mean_landing(B, i, k, P[0][i], P[1][i]);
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
      T_ = t; effect(a ? w : 9); effect(10 + nw); all += nm; if (m < 6 && t == MARK[m]) wid[m] += nm;
      s = s2;
      if (m < 6 && t == MARK[m]) { sum[m] += loss; sq[m] += loss * loss; bs[m] += cb; if (cb > bm[m]) bm[m] = cb; m++; }
    }
    b = 0;
    for (int q = 1; q < nm; q++) if (R[q].lm > R[b].lm) b = q;
    int births = 0, one = 0, ten = 0, hundred = 0;
    for (int i = 1; i <= field-200; i++) if (last[i]) {
      births++; one += last[i]-i >= 2; ten += last[i]-i >= 20; hundred += last[i]-i >= 200;
    }
    printf("births %d retained_1_10_100 %d %d %d winner_field %d\n", births,one,ten,hundred,R[b].born);
    printf("life %d loss %.9f bits %.9f forced %.9g\n", l, loss, cb, forced);
    fin[l] = loss; for (int i = 0; i < 3; i++) lk[i] += lb[i] > 0 && (ld[i] / lb[i] < .01 || ld[i] / lb[i] > .995);
    F += forced;
  }
  printf("  loss at"); for (int i = 0; i < 6 && MARK[i] <= T; i++) printf(" %ldk: %.1f+-%.1f", MARK[i] / 1000, sum[i] / L, sqrt((sq[i] / L - sum[i] / L * sum[i] / L) / L));
  int cmp(const void *a, const void *b) { double d = *(double *)a - *(double *)b; return d < 0 ? -1 : d > 0; }
  qsort(fin, L, 8, cmp); printf(" | median %.1f, 95%% %.1f, max %.1f\n  bits behind the truth, mean (max):", fin[L / 2], fin[(int)(L * .95)], fin[L - 1]);
  for (int i = 0; i < 6 && MARK[i] <= T; i++) printf(" %ldk: %.1f (%.1f)", MARK[i] / 1000, bs[i] / L, bm[i]); printf("\n  readings after a row: mean %.1f, most before dropping %d, at marks", all / L / T, top); for (int i = 0; i < 6 && MARK[i] <= T; i++) printf(" %.1f", wid[i] / L); printf(" | belief dropped only for lack of room, summed over a life %.3g\n", F / L);
  double b = br[0] + br[1] + br[2];
  for (int i = 0; i < 3; i++) printf("  later half, true %c: rows %.2f | loss per 1000 rows %.2f | mean threshold %.3f | rows shut %.3f, always take %.3f | lives one act only %d\n",
    "UHL"[i], br[i] / b, 2000 * bl[i] / L / T, bd[i] / br[i], shut[i] / br[i], open1[i] / br[i], lk[i]);
  free(last); free(fin); free(R); free(lg);
  return 0;
}

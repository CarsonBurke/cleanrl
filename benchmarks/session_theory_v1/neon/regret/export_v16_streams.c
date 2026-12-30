/* Exact v16 runner + lossless stream exporter (without altering rnd() stream!) + third stream "leaky".
   Does NOT modify learnt_memory_v16.c. Verifies exact reproduction of v16 watch numbers on 384 and swap.
   Compile: gcc -O3 -march=native -o /var/tmp/oab/neon/export_v16_streams export_v16_streams.c -lm
   Usage:   export_v16_streams SEED T LIVES watch EPS C CAP [384|swap|leaky] [export_path]
   Export format: int32 L, int32 T, then L*T records of: uint8 a, uint8 w, uint8 nw, uint8 pad, float64 tl (12 bytes/row -> pack as separate arrays: u8 a[L*T], u8 w[L*T], u8 nw[L*T], f64 tl[L*T]).
*/
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <time.h>

#define W 9
static const double QH = .3, SHOW = .3, REP[2] = {.02, .03}, VAL[3] = {0, 1, 1 / .3};
static const long MARK[] = {1000, 3000, 10000, 30000, 100000, 300000};
static uint64_t S[2];
static double rnd(void) {
  uint64_t a = S[0], b = S[1]; S[0] = b; a ^= a << 23; S[1] = a ^ b ^ (a >> 17) ^ (b >> 26);
  return ((S[1] + b) >> 11) * 0x1.0p-53;
}
static double cut(double d) { return d < 0 ? 0 : d > 1 ? 1 : d; }
static int SW[3];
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
static void solve(int n, int m, double *A, double *B) {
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
static double TR[3][W];
#define NT 12
#define NN 13
typedef struct { double lm; int cur, born; signed char tb[NN][NT]; unsigned char kc[NT][3]; int CT[NN], CC[NN][W]; } rd;
static rd *R; static int nm, cap, top; static double eps, C_, spent, forced; static long T_; static double *lg;
static void prune(void) {
  if (nm == 1) return;
  double mx = -1e300, z = 0; for (int q = 0; q < nm; q++) if (R[q].lm > mx) mx = R[q].lm;
  static double bm[402]; static int bn[402]; memset(bm, 0, sizeof bm); memset(bn, 0, sizeof bn);
#define BIN(q) ({ double x_ = (mx - R[q].lm) * (4 / M_LN2); x_ > 400 ? 401 : (int)x_; })
  for (int q = 0; q < nm; q++) { int b = BIN(q); double e = exp(R[q].lm - mx); bm[b] += e; bn[b]++; z += e; }
  double may = eps * T_ / (T_ + 1.) - spent, d = 0; int c = 401, left = nm; while (c > 0 && (d + bm[c]) / z <= may) { d += bm[c]; left -= bn[c--]; }
  spent += d / z; int part = 0; double f;
  while (left > cap) { int over = left - cap; if (bn[c] <= over && c > 0) left -= bn[c--]; else { part = over; left = cap; } }
  int n = 0, one = 1; f = 0; for (int b = c + 1; b < 402; b++) f += bm[b]; f -= d;
  for (int q = 0; q < nm; q++) { int b = BIN(q); if (b > c) continue; if (b == c && part) { if (R[q].lm == mx && one) one = 0; else { part--; f += exp(R[q].lm - mx); continue; } } if (n != q) R[n] = R[q]; n++; }
  forced += f / z; nm = n;
  if (f > 0) { rd *x = &R[nm++]; memset(x, 0, sizeof *x); memset(x->tb, -1, sizeof x->tb); x->cur = 12; x->lm = mx + log(f); x->born = T_; }
}
static double setm(const int *c) {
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
static void row(const rd *b, int i, int k, double v, double *o) {
  if (b->tb[i][k] >= 0) { o[b->tb[i][k]] += v; return; }
  double e[3]; kinds(b->kc[k], e); int no = NN - 1 - (i != k);
  for (int j = 0; j < NN; j++) if (j != i && j != k) o[j] += v * e[2] / no;
  o[k] += v * e[1]; o[i] += v * e[0];
}
static int cmp_d(const void *a, const void *b) { double d = *(const double *)a - *(const double *)b; return d < 0 ? -1 : d > 0; }
static double now_sec(void) { struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts); return ts.tv_sec + 1e-9 * ts.tv_nsec; }

int main(int argc, char **argv) {
  long seed = atol(argv[1]), T = atol(argv[2]); int L = atoi(argv[3]), watch = !strcmp(argv[4], "watch");
  eps = atof(argv[5]); C_ = atof(argv[6]); cap = atoi(argv[7]);
  const char *body = (argc > 8) ? argv[8] : "384";
  const char *exp_path = (argc > 9) ? argv[9] : NULL;
  int is_swap = !strcmp(body, "swap");
  int is_leaky = !strcmp(body, "leaky");
  if (is_swap) { SW[1] = 2; SW[2] = 1; }

  R = malloc(sizeof(rd) * ((cap + 1) * 14L + 16));
  lg = malloc(8 * (2 * T + 64)); for (long i = 1; i < 2 * T + 64; i++) lg[i] = log(i * .5);

  double ds[3]; best(ds); double pb[3] = {QH, 1, 0};
  for (int d = 0; d < 2; d++) for (int y = 0; y < 2; y++) TR[0][(y ? 2 : 0) * 3 + 1 + d] = SHOW * (d ? 1 - QH : QH) * ((y ? .1 : .9) + (d ? 0 : (y ? .8 : -.8)));
  TR[0][0] = 1 - SHOW; for (int s = 1; s < 3; s++) { TR[s][3] = .1 + .8 * pb[s]; TR[s][0] = 1 - TR[s][3]; }

  uint8_t *ea = NULL, *ew = NULL, *enw = NULL; double *etl = NULL;
  if (exp_path) {
    ea = malloc((size_t)L * T); ew = malloc((size_t)L * T); enw = malloc((size_t)L * T); etl = malloc((size_t)L * T * sizeof(double));
  }

  /* Store per-life cumulative bits at MARK[0..3] = 1k, 3k, 10k, 30k */
  double *bits_mark[4]; for (int k = 0; k < 4; k++) bits_mark[k] = calloc(L, sizeof(double));
  double all_rd = 0;
  double t0 = now_sec();

  for (int l = 0; l < L; l++) {
    S[0] = 0x9E3779B97F4A7C15ull * (seed * 100003 + l + 1); S[1] = S[0] ^ 0xD1B54A32D192ED03ull; for (int i = 0; i < 50; i++) rnd();
    spent = forced = 0; T_ = 1; nm = 1; memset(R, 0, sizeof(rd)); memset(R[0].tb, -1, sizeof R[0].tb); R[0].cur = 12;
    double nk[2] = {0}, n1[2] = {0}, h[NN] = {0}, cb = 0, r[NN], P[2][NN][NN];
    int s = 0, chg = 1, bit = is_leaky ? 0 : (rnd() < QH), m = 0, b = 0; long next = 1;
    double z_cont = 0.0; /* continuous hidden state for leaky */

    for (long t = 1; t <= T; t++) {
      b = 0; for (int q = 1; q < nm; q++) if (R[q].lm > R[b].lm) b = q;
      { static signed char last[NN][NT]; chg = t == 1 || memcmp(last, R[b].tb, sizeof last); if (chg) memcpy(last, R[b].tb, sizeof last); }
      const rd *B = &R[b];
      if (!watch && (t >= next || chg)) {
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

      int a = 0, w = 0, nw = 0; double tl = 0.0;
      if (!is_leaky) {
        /* EXACT v16 watch RNG sequence: 1 rnd() for c, then if a: 2 rnd() for show & y, then 1 rnd() for nw, then if nw: 1 rnd() for u! */
        double pi = cut(ds[s]), c = rnd(); a = pi > c;
        int s2 = s, s0 = s;
        if (a) {
          int show = s == 0 && rnd() < SHOW, y = rnd() < (bit ? .9 : .1);
          if (s == 0) { w = (show && y ? 2 : 0) * 3 + (show ? (bit ? 1 : 2) : 0); if (show) s2 = bit ? 1 : 2; }
          else w = (y ? 1 : 0) * 3;
        }
        nw = rnd() < REP[a];
        if (nw) { double u = rnd(); if (SW[1] && s2) { s2 = SW[s2]; bit = !bit; } else { s2 = 0; bit = u < QH; } }
        tl = log((a ? TR[s0][w] : 1.0) * (nw ? REP[a] : 1.0 - REP[a]));
        s = s2;
      } else {
        /* Third stream: continuous leaky-balance OU state z_cont */
        double sig = 1.0 / (1.0 + exp(-z_cont));
        double pi = cut(0.15 + 0.70 * sig);
        a = rnd() < pi;
        double pw = 1.0;
        if (a) {
          double e0 = exp(-2.0 * z_cont), e1 = 1.0, e2 = exp(2.0 * z_cont), Z = e0 + e1 + e2;
          double py[3] = {e0 / Z, e1 / Z, e2 / Z};
          double uy = rnd(); int y = (uy < py[0]) ? 0 : ((uy < py[0] + py[1]) ? 1 : 2);
          double uu = rnd(); int u = (uu < 1.0 / 3.0) ? 0 : ((uu < 2.0 / 3.0) ? 1 : 2);
          w = 3 * y + u;
          pw = py[y] / 3.0;
          z_cont = 0.92 * z_cont + 0.55 * (u - 1.0);
        } else {
          z_cont = 0.92 * z_cont;
        }
        nw = rnd() < REP[a];
        if (nw) z_cont = 0.0;
        tl = log(pw * (nw ? REP[a] : 1.0 - REP[a]));
      }

      if (exp_path) {
        size_t pos = (size_t)l * T + (t - 1);
        ea[pos] = (uint8_t)a; ew[pos] = (uint8_t)w; enw[pos] = (uint8_t)nw; etl[pos] = tl;
      }

      /* EXACT v16 pre-row scoring + update */
      double mx = -1e300, z0 = 0, z1 = 0;
      for (int q = 0; q < nm; q++) if (R[q].lm > mx) mx = R[q].lm;
      if (a) for (int q = 0; q < nm; q++) { rd *x = &R[q]; int k = x->cur; z0 += exp(x->lm - mx); x->lm += lg[2 * x->CC[k][w] + 1] - lg[2 * x->CT[k] + W]; x->CC[k][w]++; x->CT[k]++; z1 += exp(x->lm - mx); }
      else z0 = z1 = 1;
      double fl = (nw ? nk[a] + .5 : n1[a] - nk[a] + .5) / (n1[a] + 1); n1[a]++; nk[a] += nw;
      cb += (tl - log(z1 / z0 * fl)) / log(2);
      T_ = t; effect(a ? w : 9); effect(10 + nw); all_rd += nm;
      if (m < 4 && t == MARK[m]) { bits_mark[m][l] = cb; m++; }
    }
  }
  double elap = now_sec() - t0;

  if (exp_path) {
    FILE *fp = fopen(exp_path, "wb");
    int32_t hdr[2] = {L, (int32_t)T};
    fwrite(hdr, sizeof(int32_t), 2, fp);
    fwrite(ea, 1, (size_t)L * T, fp);
    fwrite(ew, 1, (size_t)L * T, fp);
    fwrite(enw, 1, (size_t)L * T, fp);
    fwrite(etl, sizeof(double), (size_t)L * T, fp);
    fclose(fp);
    free(ea); free(ew); free(enw); free(etl);
  }

  printf("[v16 %5s seed=%ld cap=%d L=%d T=%ld] %.2fs (%.2f us/row, mean_rd=%.1f) | bits mean/med/max:",
         body, seed, cap, L, T, elap, 1e6 * elap / ((double)L * T), all_rd / L / T);
  for (int k = 0; k < 4; k++) {
    double s = 0; double *arr = malloc(L * sizeof(double));
    for (int l = 0; l < L; l++) { s += bits_mark[k][l]; arr[l] = bits_mark[k][l]; }
    qsort(arr, L, sizeof(double), cmp_d);
    double med = (L % 2 == 0) ? 0.5 * (arr[L / 2 - 1] + arr[L / 2]) : arr[L / 2];
    printf(" %ldk:%.1f/%.1f/%.1f", MARK[k] / 1000, s / L, med, arr[L - 1]);
    free(arr);
  }
  printf("\n");
  for (int k = 0; k < 4; k++) free(bits_mark[k]);
  free(R); free(lg);
  return 0;
}

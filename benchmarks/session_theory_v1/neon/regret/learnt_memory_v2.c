/* The agent of worth_on_belief_v3 (`now`, one shared replacement fact per act), but nobody tells it which beliefs
exist or how a row changes them. It starts with ONE label. Every pair (label, what the row showed) is a detail that
keeps counts of what the next take row showed. A detail is sent to the label whose rows explain its own best, by
marginal likelihood with an even birth; an empty label is always among the choices while there is room. That is the
whole memory rule: no threshold, no split or merge schedule. A label taken from an empty place inherits where its
rows lead, without evidence: as an address (same label as before) or, with `stay`, as a relation (a row that left
the old label unchanged leaves the new one unchanged). A label nothing leads to is empty again.
v2: `share` = whether a given kind of row leaves the memory as it was is one unknown chance per kind of row, shared by
all labels (even birth). The other labels' links are its evidence, and it enters each link's choice as a prior.
Told: what a row can show, the price law, that the replacement chance depends on the act only.
Weak spot by construction: the test looks one row ahead, so labels that differ only later look alike.
Loss is against the best agent told the body and the true belief.
gcc -O3 -march=native -o learnt_memory_v2 learnt_memory_v2.c -lm;  learnt_memory_v2 K SEED T LIVES [stay|share] */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#define KM 16
#define W 9
#define O (2 + 2 * W)
static const double QH = .3, SHOW = .3, REP[2] = {.02, .03}, VAL[3] = {0, 1, 1 / .3};
static const long MARK[] = {1000, 3000, 10000, 30000, 100000, 300000, 1000000};
static double *G5, *G45;
static uint64_t S[2];
static double rnd(void) {                                   /* xorshift128+ */
  uint64_t a = S[0], b = S[1]; S[0] = b; a ^= a << 23; S[1] = a ^ b ^ (a >> 17) ^ (b >> 26);
  return ((S[1] + b) >> 11) * 0x1.0p-53;
}
static double ev(const double *c) {                          /* log chance of counts, even birth over the words */
  double s = 0, t = 0;
  for (int i = 0; i < W; i++) { t += c[i]; s += G5[(long)c[i]]; }
  return s - G45[(long)t];
}
static void best(double *ds) {
  double h[3] = {0}, b[3] = {QH, 1, 0};
  for (int it = 0; it < 400000; it++) {
    double v[3];
    for (int i = 0; i < 3; i++) {
      double q0 = (1 - REP[0]) * h[i] + REP[0] * h[0], stay = i ? h[i] : (1 - SHOW) * h[0] + SHOW * (QH * h[1] + (1 - QH) * h[2]);
      double d = .1 + .8 * b[i] + (1 - REP[1]) * stay + REP[1] * h[0] - q0;
      ds[i] = d; v[i] = q0 + (d <= 0 ? 0 : d >= 1 ? d - .5 : .5 * d * d);
    }
    double v0 = v[0]; for (int i = 0; i < 3; i++) h[i] = .5 * h[i] + .5 * (v[i] - v0);
  }
}
static void solve(int n, double A[KM][KM], double x[KM][2]) { /* two right sides, partial pivoting */
  for (int c = 0; c < n; c++) {
    int p = c; for (int i = c + 1; i < n; i++) if (fabs(A[i][c]) > fabs(A[p][c])) p = i;
    if (p != c) { for (int j = 0; j < n; j++) { double t = A[c][j]; A[c][j] = A[p][j]; A[p][j] = t; }
      for (int j = 0; j < 2; j++) { double t = x[c][j]; x[c][j] = x[p][j]; x[p][j] = t; } }
    for (int i = 0; i < n; i++) if (i != c) {
      double f = A[i][c] / A[c][c]; if (f == 0) continue;
      for (int j = c; j < n; j++) A[i][j] -= f * A[c][j];
      x[i][0] -= f * x[c][0]; x[i][1] -= f * x[c][1];
    }
  }
  for (int i = 0; i < n; i++) { x[i][0] /= A[i][i]; x[i][1] /= A[i][i]; }
}
int main(int argc, char **argv) {
  int K = atoi(argv[1]); long seed = atol(argv[2]), T = atol(argv[3]); int L = atoi(argv[4]), share = argc > 5 && !strcmp(argv[5], "share"), stay = share || (argc > 5 && !strcmp(argv[5], "stay"));
  G5 = malloc((T + 9) * 8); G45 = malloc((T + 9) * 8);
  for (long i = 0; i < T + 9; i++) { G5[i] = lgamma(i + .5) - lgamma(.5); G45[i] = lgamma(i + .5 * W) - lgamma(.5 * W); }
  double ds[3]; best(ds);
  printf("K=%d seed=%ld lives=%d %s true best thresholds %.3f %.3f %.3f\n", K, seed, L, share ? "share" : stay ? "stay" : "address", ds[0], ds[1], ds[2]);
  double sum[7] = {0}, sq[7] = {0}; double *fin = malloc(L * 8), *pur = malloc(L * 8); double moves = 0, inuse = 0, bl[3] = {0}, br[3] = {0}, bd[3] = {0}, tk[3] = {0}, shut[3] = {0};
  for (int l = 0; l < L; l++) {
    S[0] = 0x9E3779B97F4A7C15ull * (seed * 100003 + l + 1); S[1] = S[0] ^ 0xD1B54A32D192ED03ull; for (int i = 0; i < 50; i++) rnd();
    static double D[KM][O][W], C[KM][W]; static int cl[KM][O], used[KM]; double lab[3][KM] = {{0}};
    memset(D, 0, sizeof D); memset(C, 0, sizeof C); memset(cl, 0, sizeof cl); memset(used, 0, sizeof used); used[0] = 1;
    double n1[2] = {0}, nk[2] = {0}, h[KM] = {0}, loss = 0; int z = 0, pz = -1, po = 0, s = 0, bit = rnd() < QH, m = 0;
    for (long t = 1; t <= T; t++) {
      double k0 = (nk[0] + .5) / (n1[0] + 1), k1 = (nk[1] + .5) / (n1[1] + 1), r[KM], P1[KM][KM] = {{0}}, P0[KM][KM] = {{0}};
      double A[KM][KM], x[KM][2], dd[KM];
      for (int i = 0; i < K; i++) {
        double tot = 1; for (int w = 0; w < W; w++) tot += C[i][w];
        r[i] = .5 / tot;
        for (int w = 0; w < W; w++) {
          r[i] += C[i][w] * VAL[w / 3] / tot; double g = (C[i][w] + 1. / W) / tot;
          P1[i][cl[i][2 + 2 * w]] += (1 - k1) * g; P1[i][cl[i][3 + 2 * w]] += k1 * g;
        }
        P0[i][cl[i][0]] += 1 - k0; P0[i][cl[i][1]] += k0;
        dd[i] = r[i]; for (int j = 0; j < K; j++) dd[i] += (P1[i][j] - P0[i][j]) * h[j];
      }
      for (int i = 0; i < K; i++) {
        double d = dd[i] < 0 ? 0 : dd[i] > 1 ? 1 : dd[i];
        for (int j = 0; j < K; j++) A[i][j] = (i == j) - .999999 * ((1 - d) * P0[i][j] + d * P1[i][j]); /* keeps it solvable */
        x[i][0] = d * r[i] - d * d / 2; x[i][1] = 1;
      }
      solve(K, A, x);
      double g0 = x[z][0] / x[z][1]; for (int i = 0; i < K; i++) h[i] = x[i][0] - g0 * x[i][1];
      double dz = r[z]; for (int j = 0; j < K; j++) dz += (P1[z][j] - P0[z][j]) * (h[j]);
      double c = rnd(), gap = ds[s] - c; int a = dz > c;
      loss += a ? (gap < 0 ? -gap : 0) : (gap > 0 ? gap : 0);
      if (t > T / 2) { lab[s][z]++; br[s]++; bl[s] += a ? (gap < 0 ? -gap : 0) : (gap > 0 ? gap : 0); bd[s] += dz; tk[s] += a; shut[s] += dz <= 0; }
      int w = 0, s2 = s;
      if (a) {
        int show = s == 0 && rnd() < SHOW, y = rnd() < (bit ? .9 : .1);
        if (s == 0) { w = (show && y ? 2 : 0) * 3 + (show ? (bit ? 1 : 2) : 0); if (show) s2 = bit ? 1 : 2; }
        else w = (y ? 1 : 0) * 3;
      }
      int nw = rnd() < REP[a]; if (nw) { s2 = 0; bit = rnd() < QH; }
      int o = a ? 2 + 2 * w + nw : nw;
      n1[a]++; nk[a] += nw;
      int moved = 0;
      if (a) {                                              /* this row is evidence for the detail that led here */
        C[z][w]++;
        if (pz >= 0) {
          double *mine = D[pz][po], u[W]; int old = cl[pz][po], bi = old, empty = -1; mine[w]++;
          for (int q = 0; q < W; q++) C[old][q] -= mine[q];
          double bv = -1e300, ps = 0, pm = 0;
          if (share) {                                      /* chance that this kind of row changes nothing, from the other labels */
            double a1 = .5, b1 = .5; int nu = 0;
            for (int j = 0; j < K; j++) if (used[j]) {
              nu++; double dn = 0; for (int q = 0; q < W; q++) dn += D[j][po][q];
              if (j != pz && dn > 0) { if (cl[j][po] == j) a1++; else b1++; }
            }
            ps = log(a1 / (a1 + b1)); pm = log(b1 / (a1 + b1)) - log(nu);   /* else even over the other labels and an empty one */
          }
          for (int e = -1; e < K; e++) {                    /* the present label first, so ties stay */
            int j = e < 0 ? old : e; if (e == old) continue;
            if (!used[j]) { if (empty < 0) empty = j; continue; }
            for (int q = 0; q < W; q++) u[q] = C[j][q] + mine[q];
            double v = ev(u) - ev(C[j]) + (j == pz ? ps : pm); if (v > bv + 1e-9) { bv = v; bi = j; }
          }
          if (empty >= 0 && ev(mine) + pm > bv + 1e-9) { bi = empty; for (int q = 0; q < O; q++) cl[bi][q] = stay && cl[old][q] == old ? bi : cl[old][q]; used[bi] = 1; }
          for (int q = 0; q < W; q++) C[bi][q] += mine[q];
          if (bi != old) { cl[pz][po] = bi; moves++; moved = 1; }
        }
      }
      int zn = cl[z][o];
      if (moved) {                                          /* free what nothing can lead to */
        int seen[KM] = {0}, st[KM * 2], n = 0; seen[0] = 1; st[n++] = 0; if (!seen[z]) { seen[z] = 1; st[n++] = z; } if (!seen[zn]) { seen[zn] = 1; st[n++] = zn; }
        while (n) { int i = st[--n]; for (int q = 0; q < O; q++) if (!seen[cl[i][q]]) { seen[cl[i][q]] = 1; st[n++] = cl[i][q]; } }
        for (int i = 0; i < K; i++) if (used[i] && !seen[i]) {
          for (int q = 0; q < O; q++) { if (seen[cl[i][q]]) for (int v = 0; v < W; v++) C[cl[i][q]][v] -= D[i][q][v]; memset(D[i][q], 0, sizeof D[i][q]); }
          memset(C[i], 0, sizeof C[i]); used[i] = 0; memset(cl[i], 0, sizeof cl[i]);
        }
      }
      pz = z; po = o; z = zn; s = s2;
      if (m < 7 && t == MARK[m]) { sum[m] += loss; sq[m] += loss * loss; m++; }
    }
    fin[l] = loss; double a = 0, b = 0; int c = 0;
    for (int j = 0; j < K; j++) { double mx = 0, tt = 0; for (int i = 0; i < 3; i++) { tt += lab[i][j]; if (lab[i][j] > mx) mx = lab[i][j]; } a += mx; b += tt; c += tt > .01 * T; }
    pur[l] = a / b; inuse += c;
  }
  printf("  loss at"); for (int i = 0; i < 7 && MARK[i] <= T; i++) printf(" %ldk: %.1f+-%.1f", MARK[i] / 1000, sum[i] / L, sqrt((sq[i] / L - sum[i] / L * sum[i] / L) / L));
  int cmp(const void *a, const void *b) { double d = *(double *)a - *(double *)b; return d < 0 ? -1 : d > 0; }
  qsort(fin, L, 8, cmp); qsort(pur, L, 8, cmp);
  printf(" | median %.1f, 95%% %.1f, max %.1f\n", fin[L / 2], fin[(int)(L * .95)], fin[L - 1]);
  printf("  rows where the label tells the true belief, later half: median %.3f, 5%% %.3f, min %.3f | labels with >2%% of rows %.1f | moves per life %.0f\n", pur[L / 2], pur[L / 20], pur[0], inuse / L, moves / L);
  printf("  later half by true belief U/H/L: rows %.2f %.2f %.2f | loss per 1000 rows %.2f %.2f %.2f | mean fitted threshold %.3f %.3f %.3f | share of its rows with take shut %.3f %.3f %.3f\n",
    br[0] / (br[0] + br[1] + br[2]), br[1] / (br[0] + br[1] + br[2]), br[2] / (br[0] + br[1] + br[2]), 2000 * bl[0] / L / T, 2000 * bl[1] / L / T, 2000 * bl[2] / L / T,
    bd[0] / br[0], bd[1] / br[1], bd[2] / br[2], shut[0] / br[0], shut[1] / br[1], shut[2] / br[2]);
  return 0;
}

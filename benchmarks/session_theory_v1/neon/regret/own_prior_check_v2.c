/* Is the belief as sure as it may be? The world's weights are drawn from the learner's own birth Gaussian and the learner is one
version, so its form, prior and range are right and no relabelling is left. For an exact posterior, averaged over such worlds,
  E (theta - x)' P^-1 (theta - x) = number of weights, at every row (P = posterior covariance, x = mean, theta = the truth).
Above that the learner is surer than its evidence allows. Also printed: bits over the truth, and the share of weights further than
3 of the learner's own sd from its mean (exact Gaussian: .0027). A check of the rule on data of known law; nothing is planned or chosen.
gcc -O3 -march=native -ffast-math -fno-finite-math-only -fopenmp-simd -DRULE='"belief_points_v11.c"' -o X own_prior_check_v1.c -lm
X D Q B SA ROWS WORLDS W0 */
#define main main_
#include RULE
#undef main
int main(int c, char **v) {
  D = atoi(v[1]); Q = atoi(v[2]); double B = atof(v[3]); SA = atof(v[4]); long T = atol(v[5]); int Wn = atoi(v[6]), W0 = atoi(v[7]);
  if (c > 10) { RU = atoi(v[8]); RW = atoi(v[9]); RR = atoi(v[10]); } lengths(RU, D, RAD[0], RWT[0]); lengths(RW, W - 1, RAD[1], RWT[1]); lengths(RR, 1, RAD[2], RWT[2]);
  S1 = MA = 1; F = 0; if (2 * D * RU * Q > PX && NPTS == D) return 2; n1 = D * D + D; n2 = D + 1; N = D + NT * n1 + WT * n2; points(NPTS); bel b; b.x = malloc(8 * N); b.P = malloc(8L * N * N); b.B = B; double *th = malloc(8 * N), *x0 = malloc(8 * N), *Lc = malloc(8L * N * N);
  const long MK[] = {10, 30, 100, 300, 1000, 3000, 10000};
  for (int wd = W0; wd < W0 + Wn; wd++) { S_[0] = 0x9E3779B97F4A7C15ull * (wd + 1001); S_[1] = S_[0] ^ 0xD1B54A32D192ED03ull; for (int i = 0; i < 50; i++) rnd();
    birth(&b); for (int i = D; i < N; i++) th[i] = b.x[i] + sqrt(b.P[i * N + i]) * gau();
    memcpy(x0, b.x, 8 * N); double m[16] = {0}, bits = 0; int last = -1, k = 0; const double hh = sqrt(M_PI) / 2 / B;
    for (long t = 0; t < T; t++) { int a = rnd() < .5, w = W, R;
      for (int z = 0; z < 2; z++) { int o = z ? w : last;
        if (o >= 0) { double u[16]; for (int i = 0; i < D; i++) { u[i] = th[o1(o) + D * D + i]; for (int j = 0; j < D; j++) u[i] += th[o1(o) + i * D + j] * m[j]; } for (int i = 0; i < D; i++) m[i] = B * erf(hh * u[i]); }
        if (!z && !a) { step(&b, last, 0, 0, 0); continue; }
        int k0 = z ? W + 2 * a : 0, K = z ? 2 : W, y = 0; double s[W], mx = -1e300, tot = 0; for (int i = 0; i < K; i++) { s[i] = th[o2(k0 + i) + D]; for (int j = 0; j < D; j++) s[i] += th[o2(k0 + i) + j] * m[j]; if (s[i] > mx) mx = s[i]; }
        for (int i = 0; i < K; i++) tot += s[i] = exp(s[i] - mx); double r = rnd() * tot; while (y < K - 1 && (r -= s[y]) > 0) y++;
        bits += (log(s[y] / tot) - step(&b, o, k0, K, y)) / M_LN2; if (z) R = y; else w = y; }
      last = W + 1 + R;
      if (k < 7 && t + 1 == MK[k]) { k++; int n = N - D, bad = 0, far = 0; double q = 0; double *zz = calloc(n, 8);
        for (int i = 0; i < n; i++) { double e = th[D + i] - b.x[D + i]; far += e * e > 9 * b.P[(D + i) * N + D + i]; for (int j = 0; j <= i; j++) { double s = b.P[(D + i) * N + D + j]; for (int l = 0; l < j; l++) s -= Lc[i * n + l] * Lc[j * n + l]; if (i == j) { if (s <= 0) { bad++; s = 1e300; } Lc[i * n + i] = sqrt(s); } else Lc[i * n + j] = s / Lc[j * n + j]; }
          for (int l = 0; l < i; l++) e -= Lc[i * n + l] * zz[l]; zz[i] = e / Lc[i * n + i]; q += zz[i] * zz[i]; } free(zz);
        double idle = 0, moved = 0; int ni = 0;          /* common shift of a group of K readout rows: no report can touch it */
        for (int g = 0; g < 3; g++) { int k0 = g ? W + 2 * (g - 1) : 0, K = g ? 2 : W; for (int j = 0; j < n2; j++) { double v = 0, d = 0; for (int a = 0; a < K; a++) { d += b.x[o2(k0 + a) + j] - x0[o2(k0 + a) + j]; for (int e = 0; e < K; e++) v += b.P[(o2(k0 + a) + j) * N + o2(k0 + e) + j]; } idle += v / K; moved += d * d / K; ni++; } }
        printf("world %d row %ld idle_var %.3e idle_moved2 %.3e weights %d chi2 %.4g far %.4f bits %.2f bad %d\n", wd, t + 1, idle / ni, moved / ni, n, q, far / (double)n, bits, bad); fflush(stdout); } } }
  return 0; }

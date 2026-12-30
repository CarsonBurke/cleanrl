/* Exporter for the two harder streams fixed BEFORE running anyone (cd3f6050):
   (a) wide8  : 8 separate discrete contents s in {0..7}, W=27 words (y in 0..8, cue in 0..2), NT=30 symbols
                (0..26 words, 27 passed, 28 nw=0, 29 nw=1). Transitions: cue=0 stay (76%), cue=1 (s+1)%8 (12%),
                cue=2 (s+3)%8 (12%), passed stay, nw=1 reflect s <- 7 - s.
   (b) hybrid : two hidden parts at once: discrete mode in {0,1} (flips on nw=1) + continuous z in R
                (z <- 0.92 z + 0.55 a (u-1), NO reset on nw=1!). W=9 words (3*y + u), NT=12 symbols.
                y ~ softmax(2.2 * [-s_eff, 0, +s_eff]) where s_eff = (2*mode - 1) * z (both parts strictly needed!).
   Binary format matches export_v16_streams.c identically: int32 L, int32 T, u8 a[L*T], u8 w[L*T], u8 nw[L*T], f64 tl[L*T].
   Compile: gcc -O3 -march=native -o /var/tmp/oab/neon/export_hard_streams export_hard_streams.c -lm
   Usage:   export_hard_streams BODY(wide8|hybrid) SEED T LIVES OUT_PATH
*/
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static const double REP[2] = {0.02, 0.03};
static uint64_t S[2];
static double rnd(void) {
  uint64_t a = S[0], b = S[1]; S[0] = b; a ^= a << 23; S[1] = a ^ b ^ (a >> 17) ^ (b >> 26);
  return ((S[1] + b) >> 11) * 0x1.0p-53;
}
static double cut(double d) { return d < 0 ? 0 : d > 1 ? 1 : d; }

int main(int argc, char **argv) {
  const char *body = argv[1];
  long seed = atol(argv[2]), T = atol(argv[3]);
  int L = atoi(argv[4]);
  const char *out_path = argv[5];
  int is_wide8 = !strcmp(body, "wide8");
  int is_hybrid = !strcmp(body, "hybrid");
  if (!is_wide8 && !is_hybrid) { fprintf(stderr, "Unknown body %s\n", body); return 1; }

  size_t N = (size_t)L * T;
  uint8_t *ea = malloc(N), *ew = malloc(N), *enw = malloc(N);
  double *etl = malloc(N * sizeof(double));
  double sum_h = 0.0; long act_cnt = 0;

  for (int l = 0; l < L; l++) {
    S[0] = 0x9E3779B97F4A7C15ull * (seed * 100003 + l + 1);
    S[1] = S[0] ^ 0xD1B54A32D192ED03ull;
    for (int i = 0; i < 50; i++) rnd();

    int s = (int)(rnd() * 8.0); if (s > 7) s = 7;
    int mode = rnd() < 0.5;
    double z = 0.0;

    for (long t = 0; t < T; t++) {
      int a = 0, w = 0, nw = 0;
      double pw = 1.0;

      if (is_wide8) {
        double pi = cut(0.25 + 0.08 * s);
        a = rnd() < pi;
        if (a) {
          double py[9];
          for (int k = 0; k < 9; k++) py[k] = 0.02;
          py[s] = 0.68;
          py[(s + 1) & 7] = 0.12;
          py[8] = 0.08;
          double uy = rnd(), acc = 0.0; int y = 8;
          for (int k = 0; k < 9; k++) { acc += py[k]; if (uy < acc) { y = k; break; } }
          double uc = rnd(); int cue = (uc < 0.76) ? 0 : ((uc < 0.88) ? 1 : 2);
          double pcue = (cue == 0) ? 0.76 : 0.12;
          w = 3 * y + cue;
          pw = py[y] * pcue;
          if (cue == 1) s = (s + 1) & 7;
          else if (cue == 2) s = (s + 3) & 7;
        }
        nw = rnd() < REP[a];
        if (nw) s = 7 - s;
      } else {
        /* hybrid: discrete mode (flipped by nw=1) x continuous z (NOT reset by nw=1!) */
        double s_eff = (mode ? z : -z);
        double pi = cut(0.25 + 0.50 / (1.0 + exp(-s_eff)));
        a = rnd() < pi;
        if (a) {
          double e0 = exp(-2.2 * s_eff), e1 = 1.0, e2 = exp(2.2 * s_eff), Z = e0 + e1 + e2;
          double py[3] = {e0 / Z, e1 / Z, e2 / Z};
          double uy = rnd(); int y = (uy < py[0]) ? 0 : ((uy < py[0] + py[1]) ? 1 : 2);
          double uu = rnd(); int u = (uu < 1.0 / 3.0) ? 0 : ((uu < 2.0 / 3.0) ? 1 : 2);
          w = 3 * y + u;
          pw = py[y] / 3.0;
          z = 0.92 * z + 0.55 * (u - 1.0);
        } else {
          z = 0.92 * z;
        }
        nw = rnd() < REP[a];
        if (nw) mode = 1 - mode;
      }

      double tl = log(pw * (nw ? REP[a] : 1.0 - REP[a]));
      size_t pos = (size_t)l * T + t;
      ea[pos] = (uint8_t)a; ew[pos] = (uint8_t)w; enw[pos] = (uint8_t)nw; etl[pos] = tl;
      sum_h += -tl / M_LN2; act_cnt += a;
    }
  }

  FILE *fp = fopen(out_path, "wb");
  int32_t hdr[2] = {L, (int32_t)T};
  fwrite(hdr, sizeof(int32_t), 2, fp);
  fwrite(ea, 1, N, fp); fwrite(ew, 1, N, fp); fwrite(enw, 1, N, fp);
  fwrite(etl, sizeof(double), N, fp);
  fclose(fp);
  printf("EXPORTED %s seed=%ld L=%d T=%ld -> %s | act_rate=%.3f true_H=%.3f bits/row\n",
         body, seed, L, T, out_path, (double)act_cnt / N, sum_h / N);
  free(ea); free(ew); free(enw); free(etl);
  return 0;
}

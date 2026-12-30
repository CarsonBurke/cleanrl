/* Generalized Exact Context-Tree Weighting (CTW) rival supporting arbitrary W words (W=9 or W=27).
   Context symbol: s_{t-1} = 2 * (a_{t-1} ? w_{t-1} : W) + nw_{t-1} in {0..2W+1}; BOS = 2W+2.
   Compile: gcc -O3 -march=native -o /var/tmp/oab/neon/ctw_gen ctw_gen.c -lm
   Usage:   ctw_gen STREAM_BIN W DEPTH
*/
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <time.h>

#define MAX_ALPHA 60
#define MAX_K 32

typedef struct {
  int ch[MAX_ALPHA];
  int cnt[MAX_K];
  int tot;
  double log_pe;
  double log_pw;
} Node;

typedef struct {
  Node *pool;
  int used, cap, K, depth, alpha;
} Tree;

static double logaddexp(double a, double b) {
  if (a < b) { double t = a; a = b; b = t; }
  return a + log1p(exp(b - a));
}

static void tree_init(Tree *tr, int K, int depth, int alpha, int max_nodes) {
  tr->pool = malloc((size_t)max_nodes * sizeof(Node));
  tr->cap = max_nodes; tr->K = K; tr->depth = depth; tr->alpha = alpha;
  tr->used = 1;
  memset(&tr->pool[0], 0, sizeof(Node));
  for (int i = 0; i < alpha; i++) tr->pool[0].ch[i] = -1;
}

static void tree_reset(Tree *tr) {
  tr->used = 1;
  memset(&tr->pool[0], 0, sizeof(Node));
  for (int i = 0; i < tr->alpha; i++) tr->pool[0].ch[i] = -1;
}

static int get_child(Tree *tr, int u, int sym) {
  int v = tr->pool[u].ch[sym];
  if (v < 0) {
    v = tr->used++;
    if (v >= tr->cap) { fprintf(stderr, "CTW pool overflow\n"); exit(1); }
    memset(&tr->pool[v], 0, sizeof(Node));
    for (int i = 0; i < tr->alpha; i++) tr->pool[v].ch[i] = -1;
    tr->pool[u].ch[sym] = v;
  }
  return v;
}

static double tree_step(Tree *tr, const int *ctx, int obs) {
  int path[64];
  int u = 0; path[0] = 0;
  for (int d = 0; d < tr->depth; d++) { u = get_child(tr, u, ctx[d]); path[d + 1] = u; }
  double before_root = tr->pool[0].log_pw;
  for (int d = tr->depth; d >= 0; d--) {
    Node *nd = &tr->pool[path[d]];
    double p_kt = (nd->cnt[obs] + 0.5) / (nd->tot + 0.5 * tr->K);
    nd->log_pe += log(p_kt); nd->cnt[obs]++; nd->tot++;
    if (d == tr->depth) nd->log_pw = nd->log_pe;
    else {
      double sum_ch = 0.0;
      for (int c = 0; c < tr->alpha; c++) { int ch = nd->ch[c]; if (ch >= 0) sum_ch += tr->pool[ch].log_pw; }
      nd->log_pw = logaddexp(nd->log_pe, sum_ch) - M_LN2;
    }
  }
  return tr->pool[0].log_pw - before_root;
}

static int cmp_d(const void *a, const void *b) { double d = *(const double *)a - *(const double *)b; return d < 0 ? -1 : d > 0; }
static double now_sec(void) { struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts); return ts.tv_sec + 1e-9 * ts.tv_nsec; }

int main(int argc, char **argv) {
  const char *path = argv[1]; int W = atoi(argv[2]), depth = atoi(argv[3]);
  int alpha = 2 * (W + 1) + 1, bos = 2 * (W + 1);
  FILE *fp = fopen(path, "rb"); int32_t hdr[2]; if (!fp || fread(hdr, 4, 2, fp) != 2) return 1;
  int L = hdr[0], T = hdr[1]; size_t N = (size_t)L * T;
  uint8_t *ea = malloc(N), *ew = malloc(N), *enw = malloc(N); double *etl = malloc(N * sizeof(double));
  if (fread(ea, 1, N, fp) != N || fread(ew, 1, N, fp) != N || fread(enw, 1, N, fp) != N || fread(etl, 8, N, fp) != N) return 1;
  fclose(fp);

  static const int MARK[4] = {1000, 3000, 10000, 30000};
  double *bm[4]; for (int k = 0; k < 4; k++) bm[k] = calloc(L, sizeof(double));
  int max_nodes = (depth + 1) * T + 64;
  Tree tw, tn0, tn1;
  tree_init(&tw, W, depth, alpha, max_nodes);
  tree_init(&tn0, 2, depth, alpha, max_nodes);
  tree_init(&tn1, 2, depth, alpha, max_nodes);
  int *hist = malloc((size_t)T * sizeof(int)); int ctx[64];
  double t0 = now_sec();

  for (int l = 0; l < L; l++) {
    tree_reset(&tw); tree_reset(&tn0); tree_reset(&tn1);
    double cb = 0.0; int m = 0; size_t base = (size_t)l * T;
    for (int t = 0; t < T; t++) {
      for (int d = 0; d < depth; d++) ctx[d] = (t - 1 - d >= 0) ? hist[t - 1 - d] : bos;
      int a = ea[base + t], w = ew[base + t], nw = enw[base + t]; double tl = etl[base + t];
      double lp = a ? (tree_step(&tw, ctx, w) + tree_step(&tn1, ctx, nw)) : tree_step(&tn0, ctx, nw);
      cb += (tl - lp) / M_LN2;
      hist[t] = 2 * (a ? w : W) + nw;
      if (m < 4 && (t + 1) == MARK[m]) { bm[m][l] = cb; m++; }
    }
  }
  double elap = now_sec() - t0;
  printf("[CTW W=%2d d=%2d %s] %.3fs (%.2f us/row) | mean/med/max:", W, depth, path + (strlen(path) > 22 ? strlen(path) - 22 : 0), elap, 1e6 * elap / ((double)L * T));
  for (int k = 0; k < 4; k++) {
    double s = 0; double *arr = malloc(L * sizeof(double));
    for (int l = 0; l < L; l++) { s += bm[k][l]; arr[l] = bm[k][l]; }
    qsort(arr, L, sizeof(double), cmp_d);
    double med = (L % 2 == 0) ? 0.5 * (arr[L / 2 - 1] + arr[L / 2]) : arr[L / 2];
    printf(" %dk:%.1f/%.1f/%.1f", MARK[k] / 1000, s / L, med, arr[L - 1]);
    free(arr);
  }
  printf("\n");
  return 0;
}

/* Independent brute-force certificate on short records. Enumerate each
   partition of queried entries, each group pointer and each partition
   of the global draws. Score only at the leaves using the joint prior.
   gcc -O2 learnt_memory_nameless_v1_check.c -lm -o check_names */
#define main experiment
#include "learnt_memory_nameless_v1.c"
#undef main
#define LEN 6
#define D (LEN + 1)
typedef struct {
  int n, cur, ng[NT], group[NT][D], ptr[NT][D], pointers[D], w[D][W];
} world;
enum { RAD = 200, GRID = 2 * RAD + 1 };
static long double pm[D][D][GRID], weights[GRID], oracle[W + 1], err;
static long leaves, checks;

static void enumerate(const world *x, const int *obs, int len) {
  if (!len) {
    leaves++;
    long double p = 1;
    int tot = 0;
    long double mass[GRID];
    memcpy(mass, weights, sizeof mass);
    for (int k = 0; k < NT; k++) {
      int used = 0;
      for (int i = 0; i < x->n; i++)
        used += !!x->group[k][i];
      if (used) {
        p /= 1 << x->ng[k];
        if (used > 1)
          for (int j = 0; j < GRID; j++)
            mass[j] *= pm[used][x->ng[k]][j];
      }
    }
    long double total = 0;
    for (int j = 0; j < GRID; j++)
      total += mass[j];
    p *= total;
    for (int i = 0; i < x->n; i++) {
      tot += x->pointers[i];
      for (int j = 1; j < x->pointers[i]; j++)
        p *= j;
      int n = 0;
      for (int w = 0; w < W; w++)
        for (int j = 0; j < x->w[i][w]; j++)
          p *= (2 * j + 1.L) / (W + 2 * n++);
    }
    for (int j = 2; j <= tot; j++)
      p /= j;
    oracle[W] += p;
    int n = 0;
    for (int w = 0; w < W; w++)
      n += x->w[x->cur][w];
    for (int w = 0; w < W; w++)
      oracle[w] += p * (2 * x->w[x->cur][w] + 1) / (W + 2 * n);
    return;
  }
  int k = *obs, i = x->cur, prev = x->group[k][i];
  for (int j = 1; j <= x->ng[k] + 1; j++) {
    if (prev && prev != j)
      continue;
    world y = *x;
    if (k < W)
      y.w[i][k]++;
    y.group[k][i] = j;
    if (j <= x->ng[k]) {
      int b = x->ptr[k][j - 1];
      y.cur = b < 0 ? i : b;
      enumerate(&y, obs + 1, len - 1);
    } else {
      y.ng[k]++;
      for (int b = -1; b <= x->n; b++) {
        world v = y;
        v.ptr[k][j - 1] = b;
        v.cur = b < 0 ? i : b;
        if (b >= 0) {
          v.n += b == x->n;
          v.pointers[b]++;
        }
        enumerate(&v, obs + 1, len - 1);
      }
    }
  }
}
static void compare(long double a, long double b) {
  long double delta = fabsl(a - b);
  if (!(delta < 1e-10L)) {
    fprintf(stderr, "%.16Lg != %.16Lg\n", a, b);
    abort();
  }
  err = fmaxl(err, delta);
  checks++;
}
static void test(const int *obs, int len) {
  world init = {.n = 1, .pointers = {1}};
  memset(oracle, 0, sizeof oracle);
  enumerate(&init, obs, len);
  birth(0);
  long double joint = 1, out[W + 1] = {0};
  for (int t = 0; t < len; t++) {
    if (obs[t] < W)
      joint *= score(obs[t]);
    effect(obs[t]);
  }
  assert(nm <= cap && forced == 0);
  for (int i = 0; i < nm; i++) {
    node *a = &R[i].a[R[i].cur];
    long double p = expl(R[i].lm);
    out[W] += p;
    for (int w = 0; w < W; w++)
      out[w] += p * (a->word[w] + .5L) / (a->total + .5L * W);
  }
  compare(joint, oracle[W]);
  compare(out[W], oracle[W]);
  for (int w = 0; w < W; w++)
    compare(out[w] / out[W], oracle[w] / oracle[W]);
  clear();
}
int main(void) {
  cap = 10000000;
  double logs[2 * LEN + W + 1];
  lg = logs;
  for (int j = 1; j <= 2 * LEN + W; j++)
    lg[j] = log(.5 * j);

  quadrature();
  /* Independent reference. Trapezoid in log odds of q. Expand (r)_g
     as a polynomial. E[1/r] is elementary, use dilogarithm reflection
     for E[1/r^2], and sum higher inverse moments directly. */
  for (int a = -RAD; a <= RAD; a++) {
    int ix = a + RAD;
    long double q = 1 / (1 + expl(-a * .2L)), v = 1 / (1 + expl(a * .2L));
#ifdef FIXED_Q
    if (a)
      continue;
    q = exp2l(-1.L / NT);
    v = 1 - q;
    weights[ix] = 1;
#else
    weights[ix] = .2L * q * v;
#endif
    long double inv[D] = {1, -q * log1pl(-v) / v};
    if (q < .01L)
      inv[1] = -q * logl(q) / v;
    long double b = fminl(v, q), dilog = 0, t = b;
    for (int j = 1; j < 100; j++, t *= b)
      dilog += t / j / j;
    if (v > q)
      dilog = acosl(-1) * acosl(-1) / 6 - logl(q) * logl(v) - dilog;
    inv[2] = q * dilog / v;
    t = q;
    for (int j = 1; j <= 1000000; j++, t *= v) {
      long double p = t / j / j;
      for (int h = 3; h <= LEN; h++)
        inv[h] += p /= j;
      if (t / j / j < 1e-23L)
        break;
    }
    long double coeff[D] = {1};
    for (int g = 1; g <= LEN; g++) {
      for (int j = g; j >= 1; j--)
        coeff[j] = coeff[j - 1] - (g - 1) * coeff[j];
      coeff[0] = 0;
      for (int n = g; n <= LEN; n++)
        for (int j = 1; j <= g; j++)
          pm[n][g][ix] += coeff[j] * inv[n - j];
    }
  }
  int tokens[] = {0, 3, 9, 10, 11}, obs[LEN];
  for (int j = 0; j < 625; j++) {
    int z = j;
    for (int i = 0; i < 4; i++, z /= 5)
      obs[i] = tokens[z % 5];
    test(obs, 4);
  }
  int streams[][LEN] = {{0, 10, 0, 10, 0, 10}, {9, 10, 3, 10, 9, 10}, {1, 10, 3, 11, 2, 10},
                        {8, 11, 8, 10, 3, 11}, {0, 0, 0, 0, 0, 0},    {0, 1, 2, 3, 4, 5}};
  for (int i = 0; i < 6; i++)
    test(streams[i], LEN);
  printf("records=631 leaves=%ld checks=%ld worst=%.5Lg peak=%d\n", leaves, checks, err, top);
#ifdef NAMELESS_PATH
  release_path_cache();
#endif
  free(buf);
  free(R);
}

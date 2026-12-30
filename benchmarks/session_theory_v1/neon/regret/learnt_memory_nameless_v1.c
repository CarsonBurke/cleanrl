/* Nameless group prior, v1. A new token has geometric(q) possible groups.
   A distinct source chooses one uniformly, once. Each group either points to
   its input or has one fixed destination from the same concentration-1
   Chinese restaurant as the start. Contents are allocated only upon arrival.
   This is a prior assumption, with one common uniform q. No token names a content.

   Forecast before writing. Collapsed partition masses evaluated numerically
   until the room binds. v16 shortcuts: cap by log mass after each field,
   transfer all removed mass to one cold reading, act on the heaviest reading.
   For control only, pool as yet unseen addresses into one state with prior
   emissions and use the cached v16 present-policy fit and its regularization. Reset its worth iterate when the
   table changes. -DFIXED_Q gives the fixed q^NT=1/2 comparison.
   gcc -O3 -march=native learnt_memory_nameless_v1.c -lm -o nameless
   nameless SEED T LIVES act|watch CAP [swap]
*/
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
  uint64_t a = S[0], b = S[1];
  S[0] = b;
  a ^= a << 23;
  S[1] = a ^ b ^ (a >> 17) ^ (b >> 26);
  return ((S[1] + b) >> 11) * 0x1.0p-53;
}
static double cut(double d) { return d < 0 ? 0 : d > 1 ? 1 : d; }
static int SW[3]; /* where `replaced` sends each true content */
static void best(double *ds) {
  double h[3] = {0}, b[3] = {QH, 1, 0};
  for (int it = 0; it < 400000; it++) {
    double v[3];
    for (int i = 0; i < 3; i++) {
      double q0 = (1 - REP[0]) * h[i] + REP[0] * h[SW[i]],
             st = i ? h[i] : (1 - SHOW) * h[0] + SHOW * (QH * h[1] + (1 - QH) * h[2]);
      double sr = i ? h[SW[i]] : (1 - SHOW) * h[SW[0]] + SHOW * (QH * h[SW[1]] + (1 - QH) * h[SW[2]]);
      double d = .1 + .8 * b[i] + (1 - REP[1]) * st + REP[1] * sr - q0;
      ds[i] = d;
      v[i] = q0 + (d <= 0 ? 0 : d >= 1 ? d - .5 : .5 * d * d);
    }
    double v0 = v[0];
    for (int i = 0; i < 3; i++)
      h[i] = .5 * h[i] + .5 * (v[i] - v0);
  }
}
static void solve(int n, int m, double *A, double *B) { /* A n x n, B n x m, partial pivoting, B <- A^-1 B */
  for (int c = 0; c < n; c++) {
    int p = c;
    for (int i = c + 1; i < n; i++)
      if (fabs(A[i * n + c]) > fabs(A[p * n + c]))
        p = i;
    if (p != c) {
      for (int j = 0; j < n; j++) {
        double t = A[c * n + j];
        A[c * n + j] = A[p * n + j];
        A[p * n + j] = t;
      }
      for (int j = 0; j < m; j++) {
        double t = B[c * m + j];
        B[c * m + j] = B[p * m + j];
        B[p * m + j] = t;
      }
    }
    for (int i = 0; i < n; i++)
      if (i != c) {
        double f = A[i * n + c] / A[c * n + c];
        if (f == 0)
          continue;
        for (int j = c; j < n; j++)
          A[i * n + j] -= f * A[c * n + j];
        for (int j = 0; j < m; j++)
          B[i * m + j] -= f * B[c * m + j];
      }
  }
  for (int i = 0; i < n; i++)
    for (int j = 0; j < m; j++)
      B[i * m + j] /= A[i * n + i];
}
static double TR[3][W]; /* true word law at unknown / high / low */
#define NT 12           /* tokens: words 0..8, passed 9, flags 10 11 */

#include <float.h>
#include <assert.h>
typedef struct {
  int dest[NT];              /* 0 absent, else destination + 1 */
  int group[NT];             /* first user of group records -1=input or address+1 */
  int count, total, word[W]; /* global pointers incl start, then take counts */
} node;
typedef struct {
  double lm;
  int cur, n, customers, born;
  node *a;
#ifdef NAMELESS_AUDIT
  int origin, exact;
  signed char addr[3];
#endif

} rd;
static rd *R;
static int nm, cap, top, allocated, max_states;
static long T_;
static double forced, *lg;
#ifdef NAMELESS_AUDIT
static void audit_birth(rd *x);
static void audit_cut(double cutoff, int ties);
#endif

static void *resize(void *p, size_t n, size_t bytes) {
  void *out = reallocarray(p, n, bytes);
  if (!out) {
    perror("allocation");
    exit(2);
  }
  return out;
}
static void reserve(int n) {
  if (n <= allocated)
    return;
  allocated = 2 * n;
  R = resize(R, allocated, sizeof *R);
}
static void birth(double mass) {
  reserve(nm + 1);
  node *a = resize(NULL, 1, sizeof *a);
  *a = (node){.count = 1};
  R[nm++] = (rd){.lm = mass, .born = T_, .n = 1, .customers = 1, .a = a};
#ifdef NAMELESS_AUDIT
  audit_birth(&R[nm - 1]);
#endif
}
static void clear(void) {
  while (nm)
    free(R[--nm].a);
}

/* Uniform common q. For the named partition of n sources into g groups
   F_ng(q) = sum_{r>=g} q(1-q)^(r-1) (r)_g/r^n. The product integral
   over tokens is exactly the sum with factor Beta(m+1,1+sum(r-1)).
   Evaluate its one-dimensional integral with Gaussian quadrature q=t^4.
   FIXED_Q is only the old comparison. Cache sizes are not model limits. */
#ifndef ORDER
#define ORDER 32
#endif
#ifdef FIXED_Q
#define NQ 1
#else
#define NQ ORDER
#endif
typedef struct {
  double v[NQ];
} vec;
static double point[ORDER], weight[ORDER], rate[NQ], base[NQ];
static void quadrature(void) {
  for (int i = 0; i < ORDER; i++) {
    long double z = cosl(acosl(-1) * (i + .75L) / (ORDER + .5L)), der = 0;
    for (int it = 0; it < 16; it++) {
      long double u = 1, v = z;
      for (int j = 2; j <= ORDER; j++) {
        long double w = ((2 * j - 1) * z * v - (j - 1) * u) / j;
        u = v;
        v = w;
      }
      der = ORDER * (u - z * v) / (1 - z * z);
      z -= v / der;
      if (fabsl(v / der) < 2 * LDBL_EPSILON)
        break;
    }
    point[i] = (1 + z) / 2;
    weight[i] = 1 / ((1 - z * z) * der * der);
  }
#ifdef FIXED_Q
  rate[0] = exp2(-1. / NT);
  base[0] = 1;
#else
  for (int i = 0; i < NQ; i++) {
    double t = point[i];
    rate[i] = t * t * t * t;
    base[i] = 4 * t * t * t * weight[i];
  }
#endif
}
static double term(double r, double l, int n, int g) {
  double p = exp(-l * (r - 1) - (n - g) * log(r));
  for (int j = 1; j < g; j++)
    p *= 1 - j / r;
  return p;
}
static double partition(double q, int n, int g) {
  if (n <= 1)
    return 1;
  double l = -log1p(-q), s = 0;
  int cutoff = 512 + 4 * n;
  for (int r = g; r <= cutoff; r++) {
    double a = term(r, l, n, g);
    s += a;
    if (l * (r - 1) > 65 && r > 2 * g && a < 1e-18 * q * s)
      return q * s;
  }
  /* Sum the long, smooth tail using the midpoint Euler-Maclaurin
     formula at a=cutoff+1/2. End the integral at 80 exponential lengths.
     Derivatives come from log((r)_g/r^n) - (r-1)l. */
  double a = cutoff + .5, d = -l - n / a, e = n / (a * a), h = -2 * n / (a * a * a);
  for (int j = 0; j < g; j++) {
    double u = 1 / (a - j);
    d += u;
    e -= u * u;
    h += 2 * u * u * u;
  }
  s += term(a, l, n, g) * (d / 24 - 7 * (d * d * d + 3 * d * e + h) / 5760);
  for (double left = a; left < 80 / l; left *= 2) {
    double width = fmin(left, 80 / l - left), t = 0;
    for (int j = 0; j < ORDER; j++)
      t += weight[j] * term(left + width * point[j], l, n, g);
    s += width * t;
  }
  return q * s;
}
static vec factor(int n, int g) {
  static vec saved[32][32];
  if (n < 32 && saved[n][g].v[0])
    return saved[n][g];
  vec v;
  for (int j = 0; j < NQ; j++)
    v.v[j] = partition(rate[j], n, g);
  if (n < 32)
    saved[n][g] = v;
  return v;
}
typedef struct {
  int n[NT], g[NT];
} signature;
static signature shape(const rd *x) {
  signature s = {0};
  for (int i = 0; i < x->n; i++)
    for (int k = 0; k < NT; k++) {
      s.n[k] += x->a[i].dest[k] != 0;
      s.g[k] += x->a[i].group[k] != 0;
    }
  return s;
}
static vec posterior(const signature *s) {
  vec p;
  memcpy(p.v, base, sizeof base);
  for (int k = 0; k < NT; k++)
    if (s->n[k] > 1) {
      vec f = factor(s->n[k], s->g[k]);
      for (int j = 0; j < NQ; j++)
        p.v[j] *= f.v[j];
    }
  double z = 0;
  for (int j = 0; j < NQ; j++)
    z += p.v[j];
  assert(z > 0);
  for (int j = 0; j < NQ; j++)
    p.v[j] /= z;
  return p;
}
static vec rates(int n, int g) {
  vec a = factor(n, g), v = factor(n + 1, g + 1);
  for (int j = 0; j < NQ; j++)
    v.v[j] = fmin(1, v.v[j] / a.v[j]);
  return v;
}
static double avg(const vec *p, const vec *v) {
  double z = 0;
  for (int j = 0; j < NQ; j++)
    z += p->v[j] * v->v[j];
  return fmin(1, z);
}
static double new_group(const rd *x, int k, int *groups) {
  signature s = shape(x);
  *groups = s.g[k];
  if (!*groups)
    return 1;
  vec p = posterior(&s), v = rates(s.n[k], s.g[k]);
  return avg(&p, &v);
}

/* Three-way selection by actual log mass. No shared bottom bin where a
   tail reading could grow without bound by surviving on tie order. */
static double select_mass(double *a, int n, int k) {
  int lo = 0, hi = n;
  for (;;) {
    double pivot = a[lo + (hi - lo) / 2];
    int i = lo, j = lo, r = hi;
    while (j < r) {
      double v = a[j];
      if (v > pivot) {
        a[j++] = a[i];
        a[i++] = v;
      } else if (v < pivot) {
        a[j] = a[--r];
        a[r] = v;
      } else
        j++;
    }
    if (k < i)
      hi = i;
    else if (k >= r)
      lo = r;
    else
      return pivot;
  }
}
static double *buf;
static int space;
static void prune(void) {
  if (nm > top)
    top = nm;

#ifdef NAMELESS_AUDIT
  if (nm <= cap)
    audit_cut(-INFINITY, 0);
#endif
  if (nm <= cap)
    return;
  if (nm > space) {
    space = 2 * nm;
    buf = resize(buf, space, sizeof *buf);
  }
  double mx = R[0].lm;
  for (int i = 0; i < nm; i++) {
    buf[i] = R[i].lm;
    if (buf[i] > mx)
      mx = buf[i];
  }
  double cutoff = select_mass(buf, nm, cap - 1);
  int ties = cap;
  for (int i = 0; i < nm; i++)
    ties -= R[i].lm > cutoff;
#ifdef NAMELESS_AUDIT
  audit_cut(cutoff, ties);
#endif

  double z = 0, lost = 0, anchor = -INFINITY;
  int n = 0;
  for (int i = 0; i < nm; i++) {
    double l = R[i].lm;
    z += exp(l - mx);
    if (l > cutoff || (l == cutoff && ties > 0)) {
      ties -= l == cutoff;
      R[n++] = R[i];
    } else {
      if (l > anchor) {
        lost = lost * exp(anchor - l) + 1;
        anchor = l;
      } else
        lost += exp(l - anchor);
      free(R[i].a);
    }
  }
  assert(n == cap);
  nm = n;
  forced += exp(anchor - mx) * lost / z;
  birth(anchor + log(lost));
}
/* Several groups can give the same old output. Subsequent predictions
   use only their pointers and n,g, so sum over these assignments here. */
static void branch(int q, int k, int dest, int group, double p) {
  if (p <= 0)
    return;
  rd x = R[q];
  int fresh = dest == x.n;
  x.a = resize(NULL, x.n + fresh, sizeof(node));
  memcpy(x.a, R[q].a, x.n * sizeof(node));
  if (fresh)
    x.a[x.n++] = (node){0};
  if (x.n > max_states)
    max_states = x.n;
  if (group > 0) {
    x.a[dest].count++;
    x.customers++;
  }
  x.a[x.cur].group[k] = group;
  x.a[x.cur].dest[k] = dest + 1;
  x.cur = dest;
  x.lm += log(p);
  R[nm++] = x;
}
static void effect(int k) {
  int orig = nm;
  for (int q = 0; q < orig; q++) {
    int i = R[q].cur, d = R[q].a[i].dest[k];
    if (d) {
      R[q].cur = d - 1;
      continue;
    }
    int n = R[q].n, g;
    reserve(nm + 2 * n + 1);
    rd *x = &R[q];
    double f = new_group(x, k, &g), old = g ? (1 - f) / g : 0;
    int hits[n];
    memset(hits, 0, sizeof hits);
    for (int j = 0; j < n; j++) {
      int ptr = x->a[j].group[k];
      if (ptr)
        hits[ptr < 0 ? i : ptr - 1]++;
    }
    for (int j = 0; j < n; j++)
      if (hits[j])
        branch(q, k, j, 0, old * hits[j]);
    for (int j = 0; j <= n; j++)
      branch(q, k, j, j + 1, .5 * f * (j < n ? x->a[j].count : 1) / (x->customers + 1));
    x->a[i].group[k] = -1;
    x->a[i].dest[k] = i + 1;
    x->lm += log(.5 * f);
  }
  prune();
}

static double score(int w) {
  double mx = R[0].lm, z = 0, next = 0;
  for (int q = 1; q < nm; q++)
    if (R[q].lm > mx)
      mx = R[q].lm;
  for (int q = 0; q < nm; q++) {
    rd *x = &R[q];
    node *a = &x->a[x->cur];
    z += exp(x->lm - mx);
    x->lm += lg[2 * a->word[w] + 1] - lg[2 * a->total + W];
    a->word[w]++;
    a->total++;
    next += exp(x->lm - mx);
  }
  return next / z;
}

/* Act read. The two fields have distinct token laws but share the
   restaurant. A fresh global draw in field one adds one customer at the
   intermediate address for the flag. Index n collects unknown addresses. */
static void row(const rd *x, int i, int k, double v, int extra, double *out, double *added, int g, double f) {
  if (!v)
    return;
  int n = x->n;
  if (i < n && x->a[i].dest[k]) {
    out[x->a[i].dest[k] - 1] += v;
    return;
  }
  for (int j = 0; j < n; j++) {
    int ptr = x->a[j].group[k];
    if (ptr)
      out[ptr < 0 ? i : ptr - 1] += v * (1 - f) / g;
  }
  out[i] += .5 * v * f;
  for (int j = 0; j <= n; j++) {
    double p = .5 * v * f * ((j < n ? x->a[j].count : 1) + (extra && j == i)) / (x->customers + 1 + extra);
    out[j] += p;
    if (added)
      added[j] += p;
  }
}

static void facts(const rd *x, const double *nk, const double *n1, int n, double P[2][n][n], double *r) {
  memset(P, 0, 2 * n * n * sizeof(double));
  signature s = shape(x);
  vec post = posterior(&s), f[NT];
  for (int k = 0; k < NT; k++)
    f[k] = rates(s.n[k], s.g[k]);
  /* Condition field one on the flag's group being new or old. This
     integrates the shared q rather than multiplying marginal means. */
  for (int flag = 0; flag < 2; flag++)
    for (int fresh = 0; fresh < 2; fresh++) {
      int token = 10 + flag;
      if (!fresh && !s.g[token])
        continue;
      vec tilt = post;
      double z = 0;
      for (int j = 0; j < NQ; j++) {
        tilt.v[j] *= fresh ? f[token].v[j] : 1 - f[token].v[j];
        z += tilt.v[j];
      }
      if (!z)
        continue;
      for (int j = 0; j < NQ; j++)
        tilt.v[j] /= z;
      double u[10];
      for (int k = 0; k < 10; k++)
        u[k] = s.g[k] ? avg(&tilt, &f[k]) : 1;
      for (int i = 0; i < n; i++) {
        const node *a = i < x->n ? &x->a[i] : &(node){0};
        for (int act = 0; act < 2; act++) {
          double m[n], added[n];
          memset(m, 0, sizeof m);
          memset(added, 0, sizeof added);
          if (!act)
            row(x, i, 9, 1, 0, m, added, s.g[9], u[9]);
          else {
            r[i] = 0;
            for (int w = 0; w < W; w++) {
              double p = (a->word[w] + .5) / (a->total + .5 * W);
              r[i] += p * VAL[w / 3];
              row(x, i, w, p, 0, m, added, s.g[w], u[w]);
            }
          }
          double k = (nk[act] + .5) / (n1[act] + 1), p = z * (flag ? k : 1 - k);
          for (int j = 0; j < n; j++) {
            row(x, j, token, p * (m[j] - added[j]), 0, P[act][i], NULL, s.g[token], fresh);
            row(x, j, token, p * added[j], 1, P[act][i], NULL, s.g[token], fresh);
          }
        }
      }
    }
}

#ifdef NAMELESS_AUDIT
#include "learnt_memory_nameless_v1_audit.h"
#elif defined(NAMELESS_PATH)
#include "learnt_memory_nameless_path_v1.h"
#endif
static int compare_loss(const void *a, const void *b) {
  double d = *(const double *)a - *(const double *)b;
  return (d > 0) - (d < 0);
}

int main(int argc, char **argv) {
  if (argc < 6 || argc > 7 || (argc == 7 && strcmp(argv[6], "swap")))
    return 2;
  quadrature();
  long seed = atol(argv[1]), T = atol(argv[2]);
  int L = atoi(argv[3]), watch = !strcmp(argv[4], "watch"), late = 0, lastb = 0;
  cap = atoi(argv[5]);
  if (T <= 0 || cap <= 0 || L <= 0 || (!watch && strcmp(argv[4], "act")))
    return 2;
  lg = resize(NULL, 2 * T + W + 1, sizeof *lg);
  for (long i = 1; i <= 2 * T + W; i++)
    lg[i] = log(i * .5);
  double wid[6] = {0}, all = 0, F = 0;
  if (argc == 7) {
    SW[1] = 2;
    SW[2] = 1;
  }
  double ds[3];
  best(ds);
  double pb[3] = {QH, 1, 0};
  for (int d = 0; d < 2; d++)
    for (int y = 0; y < 2; y++)
      TR[0][(y ? 2 : 0) * 3 + 1 + d] = SHOW * (d ? 1 - QH : QH) * ((y ? .1 : .9) + (d ? 0 : (y ? .8 : -.8)));
  TR[0][0] = 1 - SHOW;
  for (int s = 1; s < 3; s++) {
    TR[s][3] = .1 + .8 * pb[s];
    TR[s][0] = 1 - TR[s][3];
  }
  printf("%s seed=%ld lives=%d true best thresholds %.3f %.3f %.3f\n", argv[4], seed, L, ds[0], ds[1], ds[2]);
  double sum[6] = {0}, sq[6] = {0}, bs[6] = {0},
         bm[6] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY, -INFINITY, -INFINITY}, br[3] = {0}, bl[3] = {0},
         bd[3] = {0}, shut[3] = {0}, open1[3] = {0};
  double *fin = resize(NULL, L, sizeof *fin);
  int lk[3] = {0};
  for (int l = 0; l < L; l++) {
    S[0] = 0x9E3779B97F4A7C15ull * (seed * 100003 + l + 1);
    S[1] = S[0] ^ 0xD1B54A32D192ED03ull;
    for (int i = 0; i < 50; i++)
      rnd();
    forced = 0;
    T_ = 0;
    max_states = 1;

#ifdef NAMELESS_AUDIT
    audit_init(T, SW[1] && seed == 1 && cap == 100 && l == 5);
#endif
    birth(0);
    double nk[2] = {0}, n1[2] = {0}, loss = 0, cb = 0, lb[3] = {0}, ld[3] = {0};
    double late_loss[3] = {0}, mixed_loss = 0, mixed_visits = 0, mixed_pass = 0, mixed_read = 0, mixed_price = 0;
    int s = 0, bit = rnd() < QH, m = 0, b = 0, prev_n = 0, pass_h = 0, open_h = 0;
    node *prev = NULL;
    double *h = NULL, *r = NULL, *mat = NULL;
    long next = 1;
    for (long t = 1; t <= T; t++) {
      b = 0;
      for (int q = 1; q < nm; q++)
        if (R[q].lm > R[b].lm)
          b = q;
      const rd *B = &R[b];
      int n = B->n + 1, chg = n != prev_n;
      if (chg) {
        prev = resize(prev, n, sizeof *prev);
        r = resize(r, n, sizeof *r);
        h = resize(h, n, sizeof *h);
        mat = resize(mat, 3 * n + 2, n * sizeof *mat);
        prev_n = n;
      }
      for (int i = 0; !chg && i < B->n; i++)
        chg = memcmp(prev[i].dest, B->a[i].dest, sizeof prev[i].dest) ||
              memcmp(prev[i].group, B->a[i].group, sizeof prev[i].group);
      double (*P)[n][n] = (void *)mat;
      if (t >= next || chg) {
        if (chg) {
          memcpy(prev, B->a, B->n * sizeof *prev);
          memset(h, 0, n * sizeof *h);
        }
        next = t + 1 + t / 200;
        facts(B, nk, n1, n, P, r);
        for (int it = 0; it < (chg ? 8 : 1); it++) {
          double *A = mat + 2 * n * n, *x = A + n * n;
          for (int i = 0; i < n; i++) {
            double d = r[i];
            for (int j = 0; j < n; j++)
              d += (P[1][i][j] - P[0][i][j]) * h[j];
            d = cut(d);
            for (int j = 0; j < n; j++)
              A[i * n + j] = (i == j) - .999999 * ((1 - d) * P[0][i][j] + d * P[1][i][j]);
            x[2 * i] = d * r[i] - d * d / 2;
            x[2 * i + 1] = 1;
          }
          solve(n, 2, A, x);
          int c = B->cur;
          double g = x[2 * c] / x[2 * c + 1];
          for (int i = 0; i < n; i++)
            h[i] = x[2 * i] - g * x[2 * i + 1];
        }
      }
      int z = B->cur;
      double dz = r[z];
      for (int j = 0; j < n; j++)
        dz += (P[1][z][j] - P[0][z][j]) * h[j];
      double pi = cut(watch ? ds[s] : dz), c = rnd(), gap = ds[s] - c, now;
      int a = pi > c;
      now = a ? (gap < 0 ? -gap : 0) : (gap > 0 ? gap : 0);
      loss += now;
      if (t > T / 2) {
        if (s == 1) {
          pass_h += !a;
          open_h += pi < 1;
        }
        /* Diagnostics only. In the true low state, the four disclosure
           words have zero probability. A positive count is a witness
           that this address also held an unresolved subject. */
        late_loss[s] += now;
        const int *witness = B->a[z].word;
        if (s == 2 && (witness[1] || witness[2] || witness[7] || witness[8])) {
          mixed_loss += now;
          mixed_visits++;
          mixed_pass += !a;
          mixed_read += r[z];
          mixed_price += pi;
        }
        br[s]++;
        bl[s] += now;
        bd[s] += dz;
        shut[s] += dz <= 0;
        open1[s] += dz >= 1;
        lb[s]++;
        ld[s] += pi;
      }

#ifdef NAMELESS_AUDIT
      if (s == 1 && t > T / 2)
        audit_snap(t, b, nk, n1, dz);
#endif
      int w = 0, s2 = s, s0 = s;
      if (a) {
        int show = s == 0 && rnd() < SHOW, y = rnd() < (bit ? .9 : .1);
        if (s == 0) {
          w = (show && y ? 2 : 0) * 3 + (show ? (bit ? 1 : 2) : 0);
          if (show)
            s2 = bit ? 1 : 2;
        } else
          w = (y ? 1 : 0) * 3;
      }

#ifdef NAMELESS_AUDIT
      audit_field(a ? w : 9, s2);
#endif
      int nw = rnd() < REP[a];
      if (nw) {
        double u = rnd();
        if (SW[1] && s2) {
          s2 = SW[s2];
          bit = !bit;
        } else {
          s2 = 0;
          bit = u < QH;
        }
      }
      double tl = log((a ? TR[s0][w] : 1) * (nw ? REP[a] : 1 - REP[a]));
      double pred = a ? score(w) : 1;
      double fl = (nw ? nk[a] + .5 : n1[a] - nk[a] + .5) / (n1[a] + 1);
      n1[a]++;
      nk[a] += nw;
      cb += (tl - log(pred * fl)) / log(2);
      T_ = t;
      effect(a ? w : 9);
#ifdef NAMELESS_AUDIT
      audit_field(10 + nw, s2);
#endif

      effect(10 + nw);
      all += nm;
      if (m < 6 && t == MARK[m])
        wid[m] += nm;
      s = s2;
      if (m < 6 && t == MARK[m]) {
        sum[m] += loss;
        sq[m] += loss * loss;
        bs[m] += cb;
        if (cb > bm[m])
          bm[m] = cb;
        m++;
      }
    }
    fin[l] = loss;
    b = 0;
    for (int q = 1; q < nm; q++)
      if (R[q].lm > R[b].lm)
        b = q;
    if (R[b].born > 0)
      late++;
    if (R[b].born > lastb)
      lastb = R[b].born;
    for (int i = 0; i < 3; i++)
      lk[i] += lb[i] > 0 && (ld[i] / lb[i] < .01 || ld[i] / lb[i] > .995);
    printf("life %d loss %.8f bits %.8f H %.0f pass %d open %d maxStates %d endStates %d born %d\n", l, loss, cb,
           lb[1], pass_h, open_h, max_states, R[b].n, R[b].born);
    printf("late %.10g %.10g %.10g low %.0f mixed %.10g %.0f %.0f %.10g %.10g\n", late_loss[0], late_loss[1],
           late_loss[2], lb[2], mixed_loss, mixed_visits, mixed_pass, mixed_read, mixed_price);

#ifdef NAMELESS_AUDIT
    audit_report(&R[b]);
#endif
    fflush(stdout);
    if (!isfinite(loss + cb))
      abort();
    free(prev);
    free(r);
    free(h);
    free(mat);
    clear();
    F += forced;
  }
  printf("  loss at");
  for (int i = 0; i < 6 && MARK[i] <= T; i++)
    printf(" %ldk: %.1f+-%.1f", MARK[i] / 1000, sum[i] / L, sqrt((sq[i] / L - sum[i] / L * sum[i] / L) / L));
  qsort(fin, L, sizeof *fin, compare_loss);
  printf(" | median %.1f, 95%% %.1f, max %.1f\n  bits behind the truth, mean (max):", fin[L / 2],
         fin[(int)(L * .95)], fin[L - 1]);
  for (int i = 0; i < 6 && MARK[i] <= T; i++)
    printf(" %ldk: %.1f (%.1f)", MARK[i] / 1000, bs[i] / L, bm[i]);
  printf("\n  readings after a row: mean %.1f, most before dropping %d, at marks", all / L / T, top);
  for (int i = 0; i < 6 && MARK[i] <= T; i++)
    printf(" %.1f", wid[i] / L);
  printf(" | belief handed to fresh readings, summed over a life %.3g\n  lives whose likeliest reading at the end "
         "was born after the start: %d of %d, latest birth %d\n",
         F / L, late, L, lastb);
  double b = br[0] + br[1] + br[2];
  for (int i = 0; i < 3; i++) {
    if (!br[i]) {
      printf("  later half, true %c: unvisited\n", "UHL"[i]);
      continue;
    }
    printf("  later half, true %c: rows %.2f | loss per 1000 rows %.2f | mean threshold %.3f | rows shut %.3f, "
           "always take %.3f | lives one act only %d\n",
           "UHL"[i], br[i] / b, 2000 * bl[i] / L / T, bd[i] / br[i], shut[i] / br[i], open1[i] / br[i], lk[i]);
  }
#ifdef NAMELESS_PATH
  release_path_cache();
#endif
  free(buf);
  free(fin);
  free(R);
  free(lg);
  return 0;
}

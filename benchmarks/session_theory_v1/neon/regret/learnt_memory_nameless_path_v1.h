/* Nameless path v1. Include from learnt_memory_nameless_v1.c with
   -DNAMELESS_PATH. This is the exact small-record reference. Expensive
   sparse count convolutions replace the explicit group assignments.
   Carried readings use only anonymous destinations and word counts.
   There is no map from tokens to names. The same q quadrature as v1
   evaluates the final one-dimensional integral.

   For each token partition addressed sources into input groups and
   constant groups. All non-self entries must be constant. A self
   entry may also be constant. For each bucket of m sources assigned
   to the same kind of pointer, S(m,h) partitions make h groups.
   Sum the resulting monomials by exponent vector of global draws.
*/
typedef struct {
  int n, size, used;
  int *keys;
  vec *values;
  unsigned *index;
} polynomial;

static void release_poly(polynomial *p) {
  free(p->keys);
  free(p->values);
  free(p->index);
  *p = (polynomial){0};
}
static unsigned locate(const polynomial *p, const int *key) {
  unsigned h = 2166136261u;
  for (int i = 0; i < p->n; i++)
    h = (h ^ (unsigned)key[i]) * 16777619u;
  unsigned j = h & (p->size * 2 - 1);
  while (p->index[j] && memcmp(p->keys + (size_t)(p->index[j] - 1) * p->n, key, p->n * sizeof *key))
    j = (j + 1) & (p->size * 2 - 1);
  return j;
}
static vec *coefficient(polynomial *p, const int *key) {
  if (p->used == p->size) {
    p->size = p->size ? 2 * p->size : 4;
    p->keys = resize(p->keys, p->size, p->n * sizeof *key);
    p->values = resize(p->values, p->size, sizeof(vec));
    p->index = resize(p->index, 2 * p->size, sizeof(unsigned));
    memset(p->index, 0, 2 * p->size * sizeof(unsigned));
    for (int j = 0; j < p->used; j++)
      p->index[locate(p, p->keys + (size_t)j * p->n)] = j + 1;
  }
  unsigned h = locate(p, key);
  if (!p->index[h]) {
    memcpy(p->keys + (size_t)p->used * p->n, key, p->n * sizeof *key);
    p->values[p->used] = (vec){0};
    p->index[h] = ++p->used;
  }
  return &p->values[p->index[h] - 1];
}
typedef struct {
  int n, entries, *count, *self, *exp;
  double *stirling;
  polynomial *out;
} bucket;

static void add_bucket(bucket *b, int j, int inputs, int g, double ways) {
  int stride = b->n + 1;
  if (j == b->n) {
    vec *v = coefficient(b->out, b->exp);
    for (int h = !!inputs; h <= inputs; h++) {
      double w = ldexp(ways * b->stirling[inputs * stride + h], -(g + h));
      vec f = factor(b->entries, g + h);
      for (int a = 0; a < NQ; a++)
        v->v[a] += w * f.v[a];
    }
    return;
  }
  for (int input = 0; input <= b->self[j]; input++) {
    int m = b->count[j] - input;
    for (int h = !!m; h <= m; h++) {
      b->exp[j] = h;
      add_bucket(b, j + 1, inputs + input, g + h, ways * b->stirling[m * stride + h]);
    }
  }
}

static polynomial product(const polynomial *a, const polynomial *b) {
  int n = a->n, key[n];
  polynomial out = {.n = n};
  for (int i = 0; i < a->used; i++)
    for (int j = 0; j < b->used; j++) {
      for (int h = 0; h < n; h++)
        key[h] = a->keys[(size_t)i * n + h] + b->keys[(size_t)j * n + h];
      vec *v = coefficient(&out, key);
      for (int t = 0; t < NQ; t++)
        v->v[t] += a->values[i].v[t] * b->values[j].v[t];
    }
  return out;
}

/* Each column depends only on numbers arriving at each address and
   whether its own entry is among them. Order columns canonically for
   the cache. A cache collision causes a recomputation, never a merge. */
static int compare_column(const int *a, const int *b, int n) {
  for (int i = 0; i < n; i++)
    if (a[i] != b[i])
      return (a[i] > b[i]) - (a[i] < b[i]);
  return 0;
}
typedef struct {
  int n, second;
  int *key;
  double z;
} cached_z;
#define CACHE_SLOTS 16384
static cached_z path_cache[CACHE_SLOTS];
static void release_path_cache(void) {
  for (int i = 0; i < CACHE_SLOTS; i++) {
    free(path_cache[i].key);
    path_cache[i] = (cached_z){0};
  }
}
static double path_z(const node *a, int n, int second) {
  int key[NT][n];
  memset(key, 0, sizeof key);
  for (int i = 0; i < n; i++)
    for (int k = 0; k < NT; k++) {
      int j = a[i].dest[k] - 1;
      if (j >= 0)
        key[k][j] += 2 + (i == j);
    }
  for (int i = 1; i < NT; i++) {
    int j = i, t[n];
    memcpy(t, key[i], sizeof t);
    while (j && compare_column(key[j - 1], t, n) > 0) {
      memcpy(key[j], key[j - 1], sizeof t);
      j--;
    }
    memcpy(key[j], t, sizeof t);
  }
  unsigned hash = n + second;
  for (int k = 0; k < NT; k++)
    for (int i = 0; i < n; i++)
      hash = (hash ^ (unsigned)key[k][i]) * 16777619u;
  cached_z *cached = &path_cache[hash % CACHE_SLOTS];
  if (cached->n == n && cached->second == second && !memcmp(cached->key, key, sizeof key))
    return cached->z;

  int count[n], self[n], exps[n], init[n];
  memset(init, 0, sizeof init);
  init[0] = 1;
  if (second >= 0)
    init[second]++;
  double *st = calloc((size_t)(n + 1) * (n + 1), sizeof(double));
  if (!st)
    abort();
  st[0] = 1;
  for (int i = 1; i <= n; i++)
    for (int j = 1; j <= i; j++)
      st[i * (n + 1) + j] = j * st[(i - 1) * (n + 1) + j] + st[(i - 1) * (n + 1) + j - 1];
  polynomial all = {.n = n};
  vec *v = coefficient(&all, init);
  memcpy(v->v, base, sizeof base);
  for (int k = 0; k < NT; k++) {
    int m = 0;
    for (int i = 0; i < n; i++) {
      m += count[i] = key[k][i] / 2;
      self[i] = key[k][i] % 2;
    }
    if (!m)
      continue;
    polynomial col = {.n = n};
    bucket b = {n, m, count, self, exps, st, &col};
    add_bucket(&b, 0, 0, 0, 1);
    polynomial next = product(&all, &col);
    release_poly(&col);
    release_poly(&all);
    all = next;
  }
  free(st);
  double z = 0;
  for (int j = 0; j < all.used; j++) {
    int total = 0;
    double w = 1, s = 0;
    for (int i = 0; i < n; i++) {
      int num = all.keys[(size_t)j * n + i];
      assert(num > 0);
      for (int h = 0; h < num; h++)
        w *= (h ? h : 1.) / (++total);
    }
    for (int h = 0; h < NQ; h++)
      s += all.values[j].v[h];
    z += s * w;
  }
  release_poly(&all);
  assert(z > 0 && isfinite(z));
  if (cached->n != n)
    cached->key = resize(cached->key, NT, n * sizeof(int));
  cached->n = n;
  cached->second = second;
  cached->z = z;
  memcpy(cached->key, key, sizeof key);
  return z;
}

/* Ratios for one unvisited entry. The destinations exhaust all old
   addresses plus a single new address, so the denominator also equals
   the sum of the enlarged-table masses. */
static void path_distribution(node *a, int n, int i, int k, int second, double *p) {
  memset(p, 0, (n + 1) * sizeof *p);
  if (a[i].dest[k]) {
    p[a[i].dest[k] - 1] = 1;
    return;
  }
  double sum = 0;
  for (int j = 0; j <= n; j++) {
    a[i].dest[k] = j + 1;
    p[j] = path_z(a, n + (j == n), second);
    sum += p[j];
  }
  a[i].dest[k] = 0;
  for (int j = 0; j <= n; j++)
    p[j] /= sum;
}
static void path_effect(int k) {
  int orig = nm;
  for (int q = 0; q < orig; q++) {
    int i = R[q].cur, d = R[q].a[i].dest[k];
    if (d) {
      R[q].cur = d - 1;
      continue;
    }
    int n = R[q].n;
    reserve(nm + n);
    double p[n + 1];
    node *a = resize(NULL, n + 1, sizeof *a);
    memcpy(a, R[q].a, n * sizeof *a);
    a[n] = (node){0};
    path_distribution(a, n, i, k, -1, p);
    free(a);
    for (int j = 0; j <= n; j++)
      if (j != i)
        branch(q, k, j, 0, p[j]);
    R[q].a[i].dest[k] = i + 1;
    R[q].lm += log(p[i]);
  }
  prune();
}

/* Two-field ratios. A generic as-yet-unseen source in the control
   solve is represented by one further distinct restaurant draw.
   Newly reached addresses are pooled only in that solve. */
static void path_facts(const rd *x, const double *nk, const double *n1, int n, double P[2][n][n], double *r) {
  memset(P, 0, 2 * n * n * sizeof(double));
  node *a = resize(NULL, n + 2, sizeof *a);
  memcpy(a, x->a, x->n * sizeof *a);
  memset(a + x->n, 0, 3 * sizeof *a);
  for (int i = 0; i < n; i++) {
    int N = x->n + (i == x->n), second = i == x->n ? i : -1;
    r[i] = 0;
    for (int k = 0; k <= 9; k++) {
      double p[n + 2], w = k == 9 ? 1 : (a[i].word[k] + .5) / (a[i].total + .5 * W);
      int act = k != 9;
      if (act)
        r[i] += w * VAL[k / 3];
      path_distribution(a, N, i, k, second, p);
      int old = a[i].dest[k];
      for (int j = 0; j <= N; j++)
        if (p[j]) {
          a[i].dest[k] = j + 1;
          int M = N + (j == N);
          for (int f = 0; f < 2; f++) {
            double v[n + 2], b = (nk[act] + .5) / (n1[act] + 1);
            path_distribution(a, M, j, 10 + f, second, v);
            for (int t = 0; t <= M; t++)
              P[act][i][t < n ? t : n - 1] += w * p[j] * (f ? b : 1 - b) * v[t];
          }
        }
      a[i].dest[k] = old;
    }
  }
  free(a);
}
#define effect path_effect
#define facts path_facts

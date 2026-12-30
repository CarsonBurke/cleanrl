/* Build learnt_memory_nameless_v1.c with -DNAMELESS_AUDIT.
   No changes to weights, ordering, acts or random draws. Only reads
   the lived fields. Address 0 is the start of each individual reading.
   Epoch 2*t-1 follows the word or pass. Epoch 2*t follows the flag. */
typedef struct {
  double birth, mass, best, share, total;
  int last, rank, rank_hi, n, candidates, remained;
} history;
static history *hist;
static int epoch, *state, *token, target, when, who, nr;
static rd *snap;
static double flags[2], trials[2], cut_read;
static void audit_init(int T, int capture) {
  epoch = when = nr = 0;
  target = capture;
  hist = calloc(2 * T + 1, sizeof *hist);
  state = calloc(2 * T + 1, sizeof *state);
  token = calloc(2 * T + 1, sizeof *token);
}
static void audit_field(int k, int s) {
  state[++epoch] = s;
  token[epoch] = k;
}
static void audit_birth(rd *x) {
  hist[epoch].birth = x->lm;
  x->origin = epoch;
  x->exact = 1;
  memset(x->addr, -1, sizeof x->addr);
  x->addr[state[epoch]] = 0;
}
/* Last extinction of a birth's exact three-content path. Only the
   first-appearance numbering can match. No expanded encodings counted. */
static void audit_cut(double cutoff, int ties) {
  int label = state[epoch], used = 0;
  int ids[nm];
  double mx = R[0].lm;
  for (int i = 0; i < nm; i++)
    if (R[i].lm > mx)
      mx = R[i].lm;
  for (int i = 0; i < nm; i++) {
    rd *x = &R[i];
    int kept = x->lm > cutoff || (x->lm == cutoff && ties-- > 0);
    if (!x->exact)
      continue;
    if (x->addr[label] < 0) {
      for (int j = 0; j < 3; j++)
        if (x->addr[j] == x->cur)
          x->exact = 0;
      x->addr[label] = x->cur;
    }
    if (x->addr[label] != x->cur)
      x->exact = 0;
    if (!x->exact)
      continue;
    history *h = &hist[x->origin];
    if (h->last != epoch) {
      ids[used++] = x->origin;
      h->last = epoch;
      h->best = -INFINITY;
      h->mass = 0;
      h->remained = h->candidates = 0;
    }
    h->remained += kept;
    h->candidates++;
    h->mass += exp(x->lm - mx);
    if (h->best < x->lm)
      h->best = x->lm;
  }
  for (int i = 0; i < used; i++) {
    history *h = &hist[ids[i]];
    if (h->remained)
      continue;
    double z = 0;
    h->n = nm;
    h->rank = 1;
    h->rank_hi = 0;
    for (int j = 0; j < nm; j++) {
      z += exp(R[j].lm - mx);
      h->rank += R[j].lm > h->best;
      h->rank_hi += R[j].lm >= h->best;
    }
    h->share = exp(h->best - mx) / z;
    h->total = h->mass / z;
  }
}
static void audit_snap(long t, int b, const double *nk, const double *n1, double dz) {
  if (!target)
    return;
  when = t;
  who = b;
  cut_read = dz;
  memcpy(flags, nk, sizeof flags);
  memcpy(trials, n1, sizeof trials);
  for (int i = 0; i < nr; i++)
    free(snap[i].a);
  nr = nm;
  snap = resize(snap, nr, sizeof *snap);
  for (int i = 0; i < nr; i++) {
    snap[i] = R[i];
    snap[i].a = resize(NULL, R[i].n, sizeof(node));
    memcpy(snap[i].a, R[i].a, R[i].n * sizeof(node));
  }
}
static void report_pass(void) {
  double z = 0, stay = 0, norep = 0, missing = 0, newborn = 0, fixed = 0, implicit = 0;
  for (int i = 0; i < nr; i++)
    z += exp(snap[i].lm - snap[who].lm);
  printf("snapshot row=%d winner=%d threshold=%.12g replacement=%.12g\n", when, who, cut_read,
         (flags[0] + .5) / (trials[0] + 1));
  for (int i = 0; i < nr; i++) {
    rd *x = &snap[i];
    int j = x->cur, n = x->n + 1, g;
    double v = exp(x->lm - snap[who].lm) / z;
    double out[n], p[2][n][n], pay[n];
    memset(out, 0, sizeof out);
    double f = new_group(x, 9, &g);
    row(x, j, 9, 1, 0, out, NULL, g, f);
    /* Algebraic conditional landing on flag 0. */
    double fake[2] = {-.5, -.5};
    facts(x, fake, trials, n, p, pay);
    stay += v * out[j];
    norep += v * p[0][j][j];
    newborn += v * out[n - 1];
    if (!x->a[j].dest[9])
      missing += v;
    if (x->a[j].dest[9] == j + 1)
      fixed += v;
    if (!x->a[j].dest[9])
      implicit += v * out[j];
    printf("pass %d weight=%.14g birth=%d cur=%d direct=%d same=%.10g flag0=%.10g new=%.10g pay=%.10g groups=%d "
           "newgroup=%.10g edges",
           i, v, x->origin, j, x->a[j].dest[9] - 1, out[j], p[0][j][j], out[n - 1], pay[j], g, f);
    for (int u = 0; u < n - 1; u++)
      printf(" %d>%d(%d)@%.9g/%.9g", u, x->a[u].dest[9] - 1, x->a[u].group[9], out[u], pay[u]);
    printf(" log2weight=%.12g\n", (x->lm - snap[who].lm - log(z)) / M_LN2);
    free(x->a);
  }
  printf("posterior same=%.12g flag0=%.12g new=%.12g unvisited=%.12g fixed=%.12g implicit=%.12g\n", stay, norep,
         newborn, missing, fixed, implicit);
  free(snap);
  snap = NULL;
}

/* Evidence of the true path, integrating even the unseen group choices.
   Enumerate partitions only of addressed entries in its 3 x NT table.
   For each constant pointer include one draw at its required address.
   The restaurant probability is the exchangeable partition probability
   of these draws and the starting draw, in discovery order. */
typedef struct {
  int g, c[3];
} option;
typedef struct {
  int n, m, d[3];
  option opt[48];
} column;
static void options(column *a, int i, int g, int *ptr) {
  if (i == 3) {
    option *o = &a->opt[a->m++];
    o->g = g;
    for (int j = 0; j < g; j++)
      if (ptr[j] >= 0)
        o->c[ptr[j]]++;
    return;
  }
  if (a->d[i] == 0) {
    options(a, i + 1, g, ptr);
    return;
  }
  int d = a->d[i] - 1;
  for (int j = 0; j < g; j++)
    if ((ptr[j] < 0 ? i : ptr[j]) == d)
      options(a, i + 1, g, ptr);
  if (i == d) {
    ptr[g] = -1;
    options(a, i + 1, g + 1, ptr);
  }
  ptr[g] = d;
  options(a, i + 1, g + 1, ptr);
}
static double fact[3 * NT + 2], coef[4][4][NQ];
static double integrate(const column *table, int k, int *counts, int j) {
  while (k < NT && !table[k].n)
    k++;
  if (k == NT) {
    double v = 1;
    int n = 0;
    for (int i = 0; i < 3; i++)
      if (counts[i]) {
        v *= fact[counts[i] - 1];
        n += counts[i];
      }
    return v / fact[n];
  }
  const column *a = &table[k];
  double v = 0;
  for (int m = 0; m < a->m; m++) {
    const option *o = &a->opt[m];
    for (int i = 0; i < 3; i++)
      counts[i] += o->c[i];
    v += coef[a->n][o->g][j] * integrate(table, k + 1, counts, j);
    for (int i = 0; i < 3; i++)
      counts[i] -= o->c[i];
  }
  return v;
}
static double description(column *table, int start) {
  int ptr[3], counts[3] = {0};
  counts[start] = 1;
  fact[0] = 1;
  for (int i = 1; i <= 3 * NT + 1; i++)
    fact[i] = i * fact[i - 1];
  for (int n = 1; n <= 3; n++)
    for (int g = 1; g <= n; g++) {
      vec v = factor(n, g);
      for (int j = 0; j < NQ; j++)
        coef[n][g][j] = v.v[j] / (1 << g);
    }
  for (int k = 0; k < NT; k++)
    if (table[k].n)
      options(&table[k], 0, 0, ptr);
  double p = 0;
  for (int j = 0; j < NQ; j++)
    p += base[j] * integrate(table, 0, counts, j);
  return -log2(p);
}
static double word_bill(const node *a, int n) {
  double s = 0;
  for (int i = 0; i < n; i++) {
    s += lgamma(W * .5 + a[i].total) - lgamma(W * .5);
    for (int w = 0; w < W; w++)
      s -= lgamma(.5 + a[i].word[w]) - lgamma(.5);
  }
  return s / M_LN2;
}
static void death(int origin) {
  history *h = &hist[origin];
  printf("origin %d", origin);
  if (origin == epoch)
    printf(" untested\n");
  else if (h->remained)
    printf(" survived %d\n", h->remained);
  else {
    int e = h->last;
    assert(e > origin);
    int prior = 0;
    for (int a = origin + 1; a < e; a++)
      prior += (state[a - 1] == state[e - 1] && token[a] == token[e]);
    printf(" death %d row %d token %d from %c to %c rank %d %d of %d share %.10g count %d total %.10g prior %d\n",
           e, (e + 1) / 2, token[e], "UHL"[state[e - 1]], "UHL"[state[e]], h->rank, h->rank_hi, h->n, h->share,
           h->candidates, h->total, prior);
  }
}
/* Locate the first split or merge in the winner using only its visited edges. */
static void first_difference(const rd *b) {
  int map[3] = {-1, -1, -1}, address = 0;
  map[state[b->origin]] = 0;
  for (int e = b->origin + 1; e <= epoch; e++) {
    int next = b->a[address].dest[token[e]] - 1;
    assert(next >= 0);
    int j = state[e], other = -1;
    for (int k = 0; k < 3; k++)
      if (k != j && map[k] == next)
        other = k;
    if (other >= 0 || (map[j] >= 0 && map[j] != next)) {
      printf("difference %d token %d from %c to %c address %d landed %d instead %d other %c\n", e, token[e],
             "UHL"[state[e - 1]], "UHL"[j], address, next, map[j], other < 0 ? '-' : "UHL"[other]);
      assert(!b->exact);
      return;
    }
    map[j] = address = next;
  }
  assert(b->exact);
}
/* For actual 8s in 384, censor at next replacement, inclusive of the
   word preceding that flag. Count rows to a first bit or a decisive 3. */
static void twins(void) {
  int count = 0, erased = 0, hit = 0, bits = 0, first3 = 0, firstbit = 0, delay = 0, total = 0, zeros = 0;
  int birth = 0;
  for (int e = 1; e < epoch; e += 2) {
    if (token[e] != 8)
      continue;
    if (!count)
      birth = (e + 1) / 2;
    count++;
    if (token[e + 1] == 11) {
      erased++;
      continue;
    }
    int seen = 0, z = 0;
    for (int a = e + 2; a < epoch; a += 2) {
      int k = token[a];
      assert(k == 0 || k == 3 || k == 9);
      if (k == 0) {
        z++;
        zeros++;
      }
      if (!seen && (z == 3 || k == 3)) {
        seen = 1;
        bits++;
        if (!firstbit)
          firstbit = (a + 1) / 2;
        delay += (a - e) / 2;
      }
      if (k == 3) {
        hit++;
        total += (a - e) / 2;
        if (!first3)
          first3 = (a + 1) / 2;
        break;
      }
      if (token[a + 1] == 11)
        break;
    }
  }
  printf(
      "twin %d erased %d onebit %d decisive %d first %d bitrow %d threerow %d waitbit %d waitthree %d zeros %d\n",
      count, erased, bits, hit, birth, firstbit, first3, delay, total, zeros);
}

static void audit_report(const rd *b) {
  first_difference(b);
  if (!SW[1])
    twins();
  death(0);
  if (b->origin)
    death(b->origin);
  column y[NT] = {0};
  node a[3] = {0};
  double oracle = 0;
  for (int e = b->origin + 1; e <= epoch; e++) {
    int i = state[e - 1], j = state[e], k = token[e];
    if (!y[k].d[i])
      y[k].n++;
    else
      assert(y[k].d[i] == j + 1);
    y[k].d[i] = j + 1;
    if (k < W) {
      a[i].total++;
      a[i].word[k]++;
      oracle -= log2(TR[i][k]);
    }
  }
  double truth = word_bill(a, 3), link = description(y, state[b->origin]);
  double winner = (hist[b->origin].birth - b->lm) / M_LN2, word = word_bill(b->a, b->n);
  printf("evidence origin %d start %c exact %d truthWords %.9f truthLinks %.9f winnerWords %.9f winnerLinks %.9f "
         "advantage %.9f oracle %.9f\n",
         b->origin, "UHL"[state[b->origin]], b->exact, truth, link, word, winner - word, winner - truth - link,
         oracle);
  for (int i = 0; i < b->n; i++) {
    const node *u = &b->a[i];
    printf("table %d words", i);
    for (int k = 0; k < W; k++)
      printf(" %d", u->word[k]);
    printf(" dest");
    for (int k = 0; k < NT; k++)
      printf(" %d", u->dest[k] - 1);
    printf(" group");
    for (int k = 0; k < NT; k++)
      printf(" %d", u->group[k]);
    puts("");
  }
  if (when)
    report_pass();
  free(hist);
  free(state);
  free(token);
}

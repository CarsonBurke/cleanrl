/* Matched exact enumeration test on fixed records. Build as two translation units:
   gcc -O3 -DREFERENCE -c learnt_memory_v15_check.c -o /var/tmp/oab/astra_rule/ref.o
   gcc -O3 learnt_memory_v15_check.c /var/tmp/oab/astra_rule/ref.o -lm -o /var/tmp/oab/astra_rule/check15
   /var/tmp/oab/astra_rule/check15
   Add -DREBIRTH on the second compile line to check the anonymous rebirth variant.
   With pruning off, compare normalized predictions, record mass and pushes
   of two slot-invariant test functions through the action read at every prefix. */
#ifdef REFERENCE
#define main production_reference
#else
#define main production_anonymous
#endif
#ifdef REFERENCE
#include "learnt_memory_v13.c"
#define evaluate evaluate_reference
#else
#ifdef REBIRTH
#include "learnt_memory_anon_rebirth_v1.c"
#else
#include "learnt_memory_v15.c"
#endif
#define evaluate evaluate_anonymous
#endif
#undef main

enum { DEPTH = 5, NOUT = W + 5 };
typedef struct { double x[DEPTH+1][NOUT]; int width[DEPTH+1]; } report;

void evaluate(const int *tokens, double concentration, report *result) {
  cap = 600000;
  eps = 0;
  C_ = concentration;
  nm = 1;
#ifdef REFERENCE
  R = malloc(sizeof(rd) * (size_t)cap);
#else
  allocated = 256;
  R = malloc(sizeof(rd) * (size_t)allocated);
#ifdef REBIRTH
  int times[DEPTH+1] = {0};
  last = times; field = 0;
#else
  seen = 0;
#endif
#endif
  if (!R) abort();
  memset(R, 0, sizeof(rd)); memset(R[0].tb, -1, sizeof R[0].tb); R[0].cur = NT;
  memset(result, 0, sizeof *result);
  for (int t = 0; t <= DEPTH; t++) {
    result->width[t] = nm;
    double *out = result->x[t];
    long double total = 0, moments[NOUT] = {0};
    for (int q = 0; q < nm; q++) {
      const rd *b = R + q;
      double mass = exp(b->lm), mk[2] = {.02, .03};
      int i = b->cur;
      total += mass;
      for (int w = 0; w < W; w++) moments[w] += mass*(b->CC[i][w]+.5)/(b->CT[i]+.5*W);
      if (t == DEPTH) continue;
      double P[2][NN] = {{0}};
#ifdef REFERENCE
      double mid[2][NN] = {{0}};
      row(b, i, 9, 1, mid[0]);
      for (int w = 0; w < W; w++) row(b, i, w, (b->CC[i][w]+.5)/(b->CT[i]+.5*W), mid[1]);
      for (int a = 0; a < 2; a++) for (int j = 0; j < NN; j++) if (mid[a][j] > 0)
        for (int f = 0; f < 2; f++) row(b,j,10+f,mid[a][j]*(f ? mk[a] : 1-mk[a]),P[a]);
#else
      mean_landing(b, i, mk, P[0], P[1]);
#endif
      for (int a = 0; a < 2; a++) {
        double sum = 0;
        for (int j = 0; j < NN; j++) {
          sum += P[a][j];
          moments[W+2*a] += mass*P[a][j]*(j==i);
          moments[W+2*a+1] += mass*P[a][j]*b->CT[j];
        }
        if (fabs(sum-1)>1e-12) abort();
      }
    }
    for (int j = 0; j < NOUT-1; j++) out[j] = moments[j]/total;
    out[NOUT-1] = logl(total);
    if (t == DEPTH) break;
    T_ = 1+t;
    int token = tokens[t];
    if (token < W) for (int q = 0; q < nm; q++) {
      rd *b = R + q;
      int i = b->cur;
      b->lm += log((b->CC[i][token]+.5)/(b->CT[i]+.5*W));
      b->CC[i][token]++; b->CT[i]++;
    }
    if (nm*14 > cap) abort();
    effect(token);
  }
  if (forced || spent) abort();
  free(R);
}

#ifndef REFERENCE
void evaluate_reference(const int *, double, report *);
int main(void) {
  const int records[][DEPTH] = {
    {0,10,1,11,7}, {9,11,9,10,9}, {7,10,7,10,3}, {1,10,9,11,2},
    {8,11,2,10,0}, {3,10,3,11,3}, {9,10,0,10,8}, {2,11,9,11,7}
  };
  const double prior[] = {0, 1, .009394511183250446};
  double worst = 0;
  int cells = 0;
  for (int r = 0; r < sizeof(records)/sizeof(*records); r++)
    for (int p = 0; p < sizeof(prior)/sizeof(*prior); p++) {
      report a, b;
      evaluate_reference(records[r], prior[p], &a);
      evaluate_anonymous(records[r], prior[p], &b);
      for (int t = 0; t <= DEPTH; t++) {
        if (!p) printf("record %d prefix %d explicit %d anonymous %d\n",r,t,a.width[t],b.width[t]);
        for (int j = 0; j < NOUT; j++) {
          if (t == DEPTH && j >= W && j < NOUT-1) continue;
          double d = fabs(a.x[t][j]-b.x[t][j]);
          if (!(d <= 1e-9)) {
            fprintf(stderr,"mismatch r=%d p=%d t=%d j=%d %.17g %.17g\n",r,p,t,j,a.x[t][j],b.x[t][j]);
            return 1;
          }
          cells++;
          if (d > worst) worst = d;
        }
      }
    }
  printf("%d comparisons max error %.17g\n",cells,worst);
  return 0;
}
#endif

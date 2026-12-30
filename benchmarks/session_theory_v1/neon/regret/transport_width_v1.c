/* Static width test for belief_points_v9.c (d25470a6), D4, Q=128.
   Every informative step compares the symmetric static weight
   covariance with its Gaussian slab bound at this component's own
   report probability. Nothing here is written into the learner.
   MKL=/opt/intel/oneapi/mkl/latest
   gcc -O3 -march=native -ffast-math -fno-finite-math-only -fopenmp-simd \
      -I"$MKL/include" -L"$MKL/lib/intel64" -Wl,-rpath,"$MKL/lib/intel64" \
      -o width transport_width_v1.c -lmkl_intel_lp64 -lmkl_sequential -lmkl_core -lm
   width STREAM LIFE
*/
#include <float.h>
#include <mkl.h>
#define main original_v9_main
#include "belief_points_v9.c"
#undef main

enum { PARAM = 305, STARTS = 8 };
typedef struct {
    int count, valid, bad, uncertain, broken, lost, first;
    double drop, bad_drop, weight, bad_weight;
} Interval;
static double work[PARAM][PARAM], prior[PARAM][PARAM];

static double slab(double p) {
    if (p <= 0)
        return 0;
    if (p >= 1)
        return 1;
    double l = 0, h = 10;
    for (int i = 0; i < 64; ++i) {
        double a = (l + h) * .5;
        if (erf(a / M_SQRT2) < p)
            l = a;
        else
            h = a;
    }
    double a = (l + h) * .5;
    if (p < 1e-4) {
        double b = M_PI * p * p * .5;
        return b / 3 * (1 + b / 5);
    }
    return 1 - sqrt(2 / M_PI) * a * exp(-a * a / 2) / p;
}

static double entry(const bel *b, int i, int j) {
    return .5 * (b->P[(i + D) * N + j + D] + b->P[(j + D) * N + i + D]);
}

static double logdet(const bel *b) {
    for (int i = 0; i < PARAM; ++i)
        for (int j = i; j < PARAM; ++j)
            work[i][j] = entry(b, i, j);
    if (LAPACKE_dpotrf(LAPACK_COL_MAJOR, 'L', PARAM, *work, PARAM))
        return NAN;
    double ans = 0;
    for (int i = 0; i < PARAM; ++i)
        ans += log(work[i][i]);
    return 2 * ans / M_LN2;
}

static int positive_gap(const bel *b, double bound, double pad) {
    for (int i = 0; i < PARAM; ++i) {
        for (int j = i; j < PARAM; ++j)
            work[i][j] = entry(b, i, j) - bound * prior[i][j];
        work[i][i] += pad;
    }
    return !LAPACKE_dpotrf(LAPACK_COL_MAJOR, 'L', PARAM, *work, PARAM);
}

static double test(bel *b, int o, int k0, int K, int y, int t, double mass, double *old, Interval *d) {
    if (!K)
        return step(b, o, k0, K, y);
    double scale = 0;
    for (int i = 0; i < PARAM; ++i) {
        for (int j = i; j < PARAM; ++j)
            prior[i][j] = entry(b, i, j);
        scale += prior[i][i];
    }
    double lp = step(b, o, k0, K, y);
    ++d->count;
    d->weight += mass;
    double bound = slab(exp(lp)), now = logdet(b);
    if (isfinite(*old)) {
        int fail = !positive_gap(b, bound, 0);
        /* Exclude numerically marginal cases from the strict count.
           A genuine failure survives this additive backward tolerance
           on the test copy. Nothing in the filter is regularized. */
        int strict = fail && !positive_gap(b, bound, PARAM * DBL_EPSILON * scale);
        d->uncertain += fail - strict;
        if (!isfinite(now))
            ++d->broken;
        else {
            double loss = *old - now;
            ++d->valid;
            d->drop += loss;
            if (strict) {
                ++d->bad;
                if (!d->first)
                    d->first = t;
                d->bad_drop += loss;
                d->bad_weight += mass;
            }
        }
    } else
        ++d->lost;
    *old = now;
    return lp;
}

static double normalizer(bel *b) {
    double m = -INFINITY, total = 0;
    for (int i = 0; i < STARTS; ++i)
        m = fmax(m, b[i].lw);
    for (int i = 0; i < STARTS; ++i)
        total += exp(b[i].lw - m);
    return m + log(total);
}

int main(int argc, char **argv) {
    if (argc != 3 || (strcmp(argv[2], "0") && strcmp(argv[2], "1")))
        return 2;
    int life = atoi(argv[2]);
    D = 4;
    MA = 1;
    S1 = 1;
    F = 0;
    Q = 128;
    n1 = D * D + D;
    n2 = D + 1;
    N = D + NT * n1 + WT * n2;
    if (N != PARAM + D)
        return 2;
    points(D + n1);
    FILE *files[4];
    int32_t h[2];
    for (int j = 0; j < 4; ++j) {
        files[j] = fopen(argv[1], "rb");
        if (!files[j] || fread(h, 4, 2, files[j]) != 2 || h[0] <= life || h[1] < 10000)
            return 2;
        long pos = 8 + j * (long)h[0] * h[1] + life * (long)h[1] * (j == 3 ? 8 : 1);
        if (fseek(files[j], pos, SEEK_SET))
            return 2;
    }
    S_[0] = 0x9E3779B97F4A7C15ull * (life + 1);
    S_[1] = S_[0] ^ 0xD1B54A32D192ED03ull;
    for (int i = 0; i < 50; ++i)
        rnd();
    bel b[STARTS] = {0};
    double old[STARTS], base[STARTS];
    for (int j = 0; j < STARTS; ++j) {
        b[j].x = calloc(N, sizeof(double));
        b[j].P = calloc((size_t)N * N, sizeof(double));
        if (!b[j].x || !b[j].P)
            return 2;
        SA = j / 4 % 2 ? .3 : 1;
        birth(&b[j]);
        b[j].B = 1 << (j % 4);
        base[j] = old[j] = logdet(&b[j]);
    }
    Interval stats[STARTS][2] = {0};
    int last = -1, begin = 1;
    double oracle = 0;
    puts("life,start,from,until,kind,n,valid,violations,marginal,broken,lost,first,drop,bad_drop,cum_drop,prior_"
         "weights,bad_weights,final_weight,excess");
    for (int t = 1; t <= 10000; ++t) {
        int a = fgetc(files[0]), word = fgetc(files[1]), r = fgetc(files[2]);
        if ((unsigned)a > 1 || (unsigned)r > 1 || word < 0 || (a && word >= W))
            return 2;
        double z = normalizer(b);
        for (int i = 0; i < STARTS; ++i)
            b[i].lw += test(&b[i], last, 0, a ? W : 0, a ? word : 0, t, exp(b[i].lw - z), &old[i], &stats[i][0]);
        z = normalizer(b);
        for (int i = 0; i < STARTS; ++i)
            b[i].lw += test(&b[i], a ? word : W, W + 2 * a, 2, r, t, exp(b[i].lw - z), &old[i], &stats[i][1]);
        last = W + 1 + r;
        double truth;
        if (fread(&truth, 8, 1, files[3]) != 1)
            return 2;
        oracle += truth;
        if (t == 10 || t == 100 || t == 300 || t == 1000 || t == 3000 || t == 10000) {
            z = normalizer(b);
            for (int i = 0; i < STARTS; ++i)
                for (int j = 0; j < 2; ++j) {
                    Interval d = stats[i][j];
                    if (d.count != d.valid + d.broken + d.lost)
                        return 3;
                    printf("%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%.10g,%.10g,%.10g,%.10g,%.10g,%.10g,%.10g\n", life,
                           i + 1, begin, t, j + 1, d.count, d.valid, d.bad, d.uncertain, d.broken, d.lost, d.first,
                           d.drop, d.bad_drop, base[i] - old[i], d.weight, d.bad_weight, exp(b[i].lw - z),
                           (oracle - z + log(STARTS)) / M_LN2);
                }
            memset(stats, 0, sizeof(stats));
            begin = t + 1;
            fflush(stdout);
        }
    }
    for (int j = 0; j < 4; ++j)
        fclose(files[j]);
    for (int i = 0; i < STARTS; ++i) {
        free(b[i].x);
        free(b[i].P);
    }
    return 0;
}

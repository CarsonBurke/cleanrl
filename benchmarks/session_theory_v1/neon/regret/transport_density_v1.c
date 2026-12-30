/* Fixed-reading audit of v9 (d25470a6), seed 4 hybrid, D4.
   The fixed model is the first by training score only, from class_ceiling_v1.
   Primary density is averaged over all 384 signed permutations.
   Two fixed orientations also get the conditional-content diagnostic.
   Neither trajectory nor baseline ever reads audit results.
   MKL=/opt/intel/oneapi/mkl/latest
   gcc -O3 -march=native -ffast-math -fno-finite-math-only -fopenmp-simd \
      -I"$MKL/include" -L"$MKL/lib/intel64" -Wl,-rpath,"$MKL/lib/intel64" \
      -o density transport_density_v1.c -lmkl_intel_lp64 -lmkl_sequential -lmkl_core -lm
   Under mlq, pipe to "density STREAM LIFE [START]" using the line below.
   Optional START (one-based) gives the last crossings for that reading.
   python -c 'import numpy as np,sys; f=np.load(sys.argv[1]); i=f["order"][0]; sys.stdout.buffer.write(np.concatenate([f[n][i].ravel() for n in ("B","A","c","R","b")]).astype("d").tobytes())' FIT.npz
*/
#include <float.h>
#include <mkl.h>
#define main original_audit_main
#include "transport_audit_v1.c"
#undef main

enum { DIM = 4, PARAM = NT * 20 + WT * 5, REF = 2 };
typedef struct {
    double B, A[W + 4][DIM][DIM], shift[W + 4][DIM], read[WT][DIM], bias[WT];
} Fit;
typedef struct {
    double theta[PARAM + DIM], path[DIM], conditional[DIM], B;
    double log_density, norm, start_norm;
} Test;
typedef struct {
    int n;
    double model, cond, quad, quad_abs, actual, density, entropy, path_error, cond_var;
} Audit;
static Test alt[REF];
static double chol[DIM][DIM], volume;

static void check(int ok, const char *s) {
    if (!ok) {
        fprintf(stderr, "%s\n", s);
        exit(2);
    }
}

static void reference(const Fit *fit, double B) {
    memset(alt, 0, sizeof(alt));
    check(isfinite(fit->B) && fit->B > 0, "invalid fit range");
    for (int h = 0; h < REF; ++h) {
        alt[h].B = B;
        double a = (h ? -1 : 1) * B / fit->B;
        double *t = alt[h].theta;
        for (int o = 0; o < NT; ++o)
            for (int i = 0; i < D; ++i) {
                for (int j = 0; j < D; ++j)
                    t[o1(o) + i * D + j] = fit->A[o][i][j];
                t[o1(o) + D * D + i] = fit->shift[o][i] * a;
            }
        for (int k = 0; k < WT; ++k) {
            for (int i = 0; i < D; ++i)
                t[o2(k) + i] = fit->read[k][i] / a;
            t[o2(k) + D] = fit->bias[k];
        }
    }
}

/* Factor all 305 static weights. Whiten both fixed offsets and the
   memory cross-covariance to condition on each fixed parameter vector.
   A silent step changes only the memory rows. No inverse is formed. */
static int valid_tail = 1;
static void condition(const bel *b, int changed) {
    if (!valid_tail)
        return;
    static double L[PARAM][PARAM], rhs[REF + DIM][PARAM];
    if (changed) {
        for (int i = 0; i < PARAM; ++i)
            memcpy(L[i], b->P + (i + D) * N + D, PARAM * sizeof(double));
        if (LAPACKE_dpotrf(LAPACK_COL_MAJOR, 'L', PARAM, *L, PARAM)) {
            valid_tail = 0;
            return;
        }
        volume = 0;
        for (int i = 0; i < PARAM; ++i)
            volume += log(L[i][i]);
    }
    for (int j = 0; j < D; ++j)
        memcpy(rhs[j], b->P + N * j + D, PARAM * sizeof(double));
    if (changed)
        for (int h = 0; h < REF; ++h)
            for (int i = 0; i < PARAM; ++i)
                rhs[h + D][i] = alt[h].theta[D + i] - b->x[D + i];
    cblas_dtrsm(CblasColMajor, CblasLeft, CblasLower, CblasNoTrans, CblasNonUnit, PARAM, changed ? D + REF : D, 1,
                *L, PARAM, *rhs, PARAM);
    for (int h = 0; h < REF; ++h) {
        double *r = rhs[h + D];
        if (changed) {
            alt[h].norm = cblas_ddot(PARAM, r, 1, r, 1);
            alt[h].log_density = -.5 * alt[h].norm - volume;
            check(isfinite(alt[h].log_density), "invalid density");
        }
        for (int i = 0; i < D; ++i)
            alt[h].conditional[i] = b->x[i] + cblas_ddot(PARAM, r, 1, rhs[i], 1);
    }
    for (int i = 0; i < D; ++i)
        for (int j = 0; j <= i; ++j) {
            double v = b->P[i * N + j] - cblas_ddot(PARAM, rhs[i], 1, rhs[j], 1);
            for (int k = 0; k < j; ++k)
                v -= chol[i][k] * chol[j][k];
            if (i == j) {
                if (!(v >= -1e-8 && isfinite(v))) {
                    valid_tail = 0;
                    return;
                }
                chol[i][j] = sqrt(fmax(0, v));
            } else {
                if (!(chol[j][j] || fabs(v) < 1e-8)) {
                    valid_tail = 0;
                    return;
                }
                chol[i][j] = chol[j][j] ? v / chol[j][j] : 0;
            }
        }
}
static void move(const Test *a, int o, const double *x, double *next) {
    if (o < 0) {
        memcpy(next, x, D * sizeof(double));
        return;
    }
    const double *w = a->theta + o1(o);
    for (int i = 0; i < D; ++i) {
        double z = w[D * D + i];
        for (int j = 0; j < D; ++j)
            z += w[D * i + j] * x[j];
        next[i] = a->B * erf(.5 * sqrt(M_PI) * z / a->B);
    }
}
static double score(const Test *a, const double *m, int k0, int K, int y) {
    double z[W], max = -INFINITY, sum = 0;
    for (int k = 0; k < K; ++k) {
        const double *r = a->theta + o2(k0 + k);
        z[k] = r[D];
        for (int j = 0; j < D; ++j)
            z[k] += r[j] * m[j];
        max = fmax(max, z[k]);
    }
    for (int k = 0; k < K; ++k)
        sum += exp(z[k] - max);
    return z[y] - max - log(sum);
}
typedef struct {
    double point[625][DIM], weight[625];
    int size;
} Rule;
static Rule small, large;
static void quadrature(Rule *q, int n) {
    double x[5] = {0, -sqrt(3), sqrt(3)}, w[5] = {2. / 3, 1. / 6, 1. / 6};
    if (n == 5) {
        x[2] = sqrt(5 - sqrt(10));
        x[1] = -x[2];
        x[4] = sqrt(5 + sqrt(10));
        x[3] = -x[4];
        w[0] = 8. / 15;
        w[1] = w[2] = (7 + 2 * sqrt(10)) / 60;
        w[3] = w[4] = (7 - 2 * sqrt(10)) / 60;
    }
    q->size = n * n * n * n;
    for (int i = 0; i < q->size; ++i) {
        q->weight[i] = 1;
        for (int j = 0, r = i; j < D; ++j, r /= n) {
            q->point[i][j] = x[r % n];
            q->weight[i] *= w[r % n];
        }
    }
}
/* Integrate only the incoming conditional content for this one
   observed report. The transform on the row is evaluated exactly. */
static double integrate(const Test *a, int o, int k0, int K, int y, const Rule *q) {
    double z = 0;
    for (int t = 0; t < q->size; ++t) {
        double m[DIM], next[DIM];
        for (int i = 0; i < D; ++i) {
            m[i] = a->conditional[i];
            for (int j = 0; j <= i; ++j)
                m[i] += chol[i][j] * q->point[t][j];
        }
        move(a, o, m, next);
        z += q->weight[t] * exp(score(a, next, k0, K, y));
    }
    check(z > 0 && isfinite(z), "quadrature underflow");
    return log(z);
}
static double read_reference(Audit *r, bel *b, int o, int k0, int K, int y) {
    double old[REF], vol = volume;
    for (int h = 0; h < REF; ++h) {
        Test *a = alt + h;
        old[h] = a->log_density;
        ++r[h].n;
        for (int j = 0; j < D; ++j) {
            double d = (a->path[j] - a->conditional[j]) / b->B;
            r[h].path_error += d * d / D;
            for (int i = 0; i <= j; ++i)
                r[h].cond_var += chol[j][i] * chol[j][i] / (D * b->B * b->B);
        }
        double next[DIM];
        move(a, o, a->path, next);
        memcpy(a->path, next, sizeof(next));
        if (K) {
            r[h].actual += score(a, next, k0, K, y);
            if (!valid_tail)
                continue;
            double big = integrate(a, o, k0, K, y, &large), little = integrate(a, o, k0, K, y, &small);
            r[h].cond += big;
            r[h].quad += little;
            r[h].quad_abs += fabs(big - little);
        }
    }
    double lp = step(b, o, k0, K, y);
    condition(b, K > 0);
    for (int h = 0; h < REF; ++h) {
        r[h].model += lp;
        r[h].density += alt[h].log_density - old[h];
        r[h].entropy += vol - volume;
    }
    return lp;
}

enum { M = 8, IMAGES = 384 };
static double addlog(double x, double y) { return fmax(x, y) + log1p(exp(-fabs(x - y))); }

/* Evaluate the entire density orbit in the coordinates of the
   saved fit, including the change of measure for the fitted range.
   For π, ε, r=B/B_fit, m'_i=r ε_i m_{π(i)}.
   A'_{ij}=ε_i ε_j A_{π(i)π(j)}, c'_i=r ε_i c_{π(i)},
   R'_{ki}=ε_i R_{kπ(i)}/r. Bias stays fixed. */
typedef struct {
    double exact, a, b, low, high, skew;
} Density;
static Density orbit(const Fit *fit, const bel *b, int raw_only) {
    static double f[IMAGES][PARAM], L[PARAM][PARAM];
    int count = 0;
    double scale = b->B / fit->B;
    for (int i = 0; i < D; ++i)
        for (int j = 0; j < D; ++j)
            if (j != i)
                for (int u = 0; u < D; ++u)
                    if (u != i && u != j) {
                        int pi[] = {i, j, u, 6 - i - j - u};
                        for (int mask = 0; mask < 16; ++mask) {
                            double e[DIM];
                            for (int x = 0; x < D; ++x)
                                e[x] = ((mask >> x) & 1) ? -1 : 1;
                            double *p = f[count++];
                            for (int o = 0; o < NT; ++o)
                                for (int x = 0; x < D; ++x) {
                                    for (int y = 0; y < D; ++y)
                                        p[o1(o) - D + D * x + y] = e[x] * e[y] * fit->A[o][pi[x]][pi[y]];
                                    p[o1(o) - D + D * D + x] = scale * e[x] * fit->shift[o][pi[x]];
                                }
                            for (int k = 0; k < WT; ++k) {
                                for (int x = 0; x < D; ++x)
                                    p[o2(k) - D + x] = e[x] * fit->read[k][pi[x]] / scale;
                                p[o2(k)] = fit->bias[k];
                            }
                            for (int x = 0; x < PARAM; ++x)
                                p[x] -= b->x[D + x];
                        }
                    }
    check(count == IMAGES, "permutation count");
    /* Copies only. Keep the unmodified density on the symmetric
       part wherever it factors. The two eigenvalue resolutions
       diagnose the tail sensitivity when it does not. */
    Density d = {.exact = NAN};
    static double sym[PARAM][PARAM], rotated[IMAGES][PARAM];
    double jac = (NT - WT) * D * log(scale) - log(count) - .5 * PARAM * log(2 * M_PI);
    for (int i = 0; i < PARAM; ++i)
        for (int j = 0; j < PARAM; ++j) {
            double a = b->P[(i + D) * N + j + D], z = b->P[(j + D) * N + i + D];
            d.skew = fmax(d.skew, fabs(a - z));
            L[i][j] = sym[i][j] = (a + z) * .5;
        }
    if (!LAPACKE_dpotrf(LAPACK_COL_MAJOR, 'L', PARAM, *L, PARAM)) {
        double half = 0;
        for (int i = 0; i < PARAM; ++i)
            half += log(L[i][i]);
        memcpy(rotated, f, sizeof(f));
        cblas_dtrsm(CblasColMajor, CblasLeft, CblasLower, CblasNoTrans, CblasNonUnit, PARAM, count, 1, *L, PARAM,
                    *rotated, PARAM);
        double total = -INFINITY;
        for (int i = 0; i < count; ++i)
            total = addlog(total, -.5 * cblas_ddot(PARAM, rotated[i], 1, rotated[i], 1));
        d.exact = total + jac - half;
    }
    if (raw_only)
        return d;
    double eigen[PARAM];
    check(!LAPACKE_dsyevd(LAPACK_COL_MAJOR, 'V', 'L', PARAM, *sym, PARAM, eigen), "eigensolve");
    d.low = eigen[0];
    d.high = eigen[PARAM - 1];
    check(d.high > 0, "no static variance");
    cblas_dgemm(CblasColMajor, CblasTrans, CblasNoTrans, PARAM, count, PARAM, 1, *sym, PARAM, *f, PARAM, 0,
                *rotated, PARAM);
    for (int pass = 0; pass < 2; ++pass) {
        double tau = d.high * PARAM * DBL_EPSILON * (pass ? 1024 : 1);
        double half = 0, inv[PARAM], total = -INFINITY;
        for (int i = 0; i < PARAM; ++i) {
            double v = fmax(eigen[i], tau);
            inv[i] = 1 / v;
            half += .5 * log(v);
        }
        for (int i = 0; i < count; ++i) {
            double q = 0;
            for (int j = 0; j < PARAM; ++j)
                q += rotated[i][j] * rotated[i][j] * inv[j];
            total = addlog(total, -.5 * q);
        }
        if (pass)
            d.b = total + jac - half;
        else
            d.a = total + jac - half;
    }
    return d;
}

/* The incoming logits were stored before tilting by the observed
   outcome. Reconstruct every normalized probability, then check the
   issued likelihood against the baseline's own log probability. */
typedef struct {
    double loss, entropy, variation;
    int n;
} Calibration;
static void probabilities(int K, double *p, double weight) {
    double sums[KX] = {0};
    for (int q = 0; q < Q; ++q)
        for (int e = 0; e < 2 * K; ++e) {
            double den = 0, top = -INFINITY, r[KX];
            for (int k = 0; k < K; ++k)
                top = fmax(top, stencil[q][e][k]);
            for (int k = 0; k < K; ++k)
                den += (r[k] = exp(stencil[q][e][k] - top));
            for (int k = 0; k < K; ++k)
                sums[k] += r[k] / den;
        }
    for (int k = 0; k < K; ++k)
        p[k] += weight * sums[k] / (Q * 2 * K);
}
static double normalizer(bel *b) {
    double z = b[0].lw;
    for (int i = 1; i < M; ++i)
        z = addlog(z, b[i].lw);
    return z;
}

static double issue(bel *b, int tracked, Audit *audit, Calibration *c, int o, int k0, int K, int y) {
    double z = normalizer(b), p[KX] = {0};
    for (int i = 0; i < M; ++i) {
        Report scratch = {0};
        row = &scratch;
        double prior = exp(b[i].lw - z);
        double lp = i == tracked ? read_reference(audit, &b[i], o, k0, K, y) : step(&b[i], o, k0, K, y);
        if (K)
            probabilities(K, p, prior);
        b[i].lw += lp;
    }
    if (!K)
        return 0;
    double lp = normalizer(b) - z;
    double h = 0, v = 0, total = 0;
    for (int k = 0; k < K; ++k) {
        total += p[k];
        if (p[k] > 0)
            h -= p[k] * log(p[k]) / M_LN2;
    }
    for (int k = 0; k < K; ++k)
        if (p[k] > 0) {
            double x = log(p[k]) / M_LN2 + h;
            v += p[k] * x * x;
        }
    check(fabs(total - 1) < 1e-9 && fabs(log(p[y]) - lp) < 1e-8, "predictive normalization");
    c->n++;
    c->loss -= lp / M_LN2;
    c->entropy += h;
    c->variation += v;
    return lp;
}

static void snapshot(const Fit *fit, bel *b, int life, int t, double *birth, double excess, double truth,
                     Calibration *cal, Audit a[3][REF]) {
    double z = normalizer(b);
    Density d[M + 1] = {0};
    d[M].exact = d[M].a = d[M].b = -INFINITY;
    double omitted = -INFINITY;
    for (int i = 0; i < M; ++i) {
        d[i] = orbit(fit, b + i, 0);
        double lw = b[i].lw - z;
        if (isfinite(d[i].exact))
            d[M].exact = addlog(d[M].exact, d[i].exact + lw);
        else
            omitted = addlog(omitted, lw);
        d[M].a = addlog(d[M].a, d[i].a + lw);
        d[M].b = addlog(d[M].b, d[i].b + lw);
    }
    for (int i = 0; i <= M; ++i) {
        if (!t)
            birth[i] = d[i].exact;
        double lw = i == M ? 0 : b[i].lw - z;
        printf("orbit,%d,%d,%d,%.12g,%.12g,%.12g,%.12g,%.12g,%.12g,%.12g,%.12g,%.12g,%.12g\n", life, t,
               i == M ? 0 : i + 1, exp(lw), d[i].exact / M_LN2, (d[i].exact - birth[i]) / M_LN2, lw / M_LN2,
               d[i].low, d[i].high, d[i].skew, (d[i].a - birth[i]) / M_LN2, (d[i].b - birth[i]) / M_LN2,
               i == M ? omitted / M_LN2 : -INFINITY);
    }
    if (!t)
        return;
    for (int j = 0; j < REF; ++j) {
        double ref = truth, density = 0;
        for (int k = 0; k < 3; ++k) {
            ref -= a[k][j].actual;
            density += a[k][j].density - a[k][j].entropy;
        }
        if (!valid_tail) {
            printf("stopped,%d,%d,%.12g\n", life, t, ref / M_LN2);
            break;
        }
        check(fabs(density + .5 * (alt[j].norm - alt[j].start_norm)) < 1e-5 + 1e-11 * fabs(density), "density account");
        for (int k = 1; k < 3; ++k) {
            Audit r = a[k][j];
            printf("tail,%d,%d,%d,%d,%d,%.16g,%.16g,%.16g,%.16g,%.16g,%.16g,%.16g,%.16g,%.16g,%.16g,%.16g,%.16g\n", life, t,
                   j ? -1 : 1, k, r.n, ref / M_LN2, alt[j].start_norm, alt[j].norm, r.entropy / M_LN2,
                   r.density / M_LN2, (r.actual - r.model) / M_LN2, (r.actual - r.cond) / M_LN2,
                   (r.cond - r.model - r.density) / M_LN2, (r.cond - r.quad) / M_LN2,
                   r.n ? sqrt(r.path_error / r.n) : 0., r.n ? sqrt(r.cond_var / r.n) : 0., r.quad_abs / M_LN2);
        }
    }
    for (int k = 1; k < 3; ++k) {
        Calibration r = cal[k];
        printf("entropy,%d,%d,%d,%d,%.10g,%.10g,%.10g,%.10g,%.10g\n", life, t, k, r.n, excess, r.loss, r.entropy,
               r.loss - r.entropy, r.variation);
    }
    fflush(stdout);
}
/* For one prespecified reading only, score after each report with the
   same 384 triangular solves as the snapshot. Report the last downward
   crossings relative to birth and to the exact fixed path's gain. */
typedef struct {
    int t, kind, y;
    double before, after;
} Crossing;
static void date_crossing(const Fit *fit, bel *b, FILE **files, int life, int start) {
    reference(fit, b->B);
    Test *a = alt;
    double birth_density = orbit(fit, b, 1).exact;
    double previous = 0, evidence = 0, kind_gain[2] = {0}, kind_evidence[2] = {0};
    Crossing event[2] = {0};
    int last = -1;
    puts("life,start,t,word_gain,reply_gain,word_fit,reply_fit,cross_t,cross_kind,cross_y,before,after,"
         "lag_t,lag_kind,lag_y,lag_before,lag_after");
    for (int t = 1; t <= 10000; ++t) {
        int take = fgetc(files[0]), w = fgetc(files[1]), reply = fgetc(files[2]);
        check((unsigned)take <= 1 && (unsigned)reply <= 1 && w >= 0 && (!take || w < W), "bad symbol");
        for (int k = 0; k < 2; ++k) {
            int o = k ? (take ? w : W) : last;
            int k0 = k ? W + 2 * take : 0, K = k ? 2 : (take ? W : 0);
            int y = k ? reply : (take ? w : 0);
            double next[DIM];
            move(a, o, a->path, next);
            memcpy(a->path, next, sizeof(next));
            Report scratch = {0};
            row = &scratch;
            double lp = step(b, o, k0, K, y);
            if (!K)
                continue;
            double inc = (score(a, next, k0, K, y) - lp) / M_LN2;
            double now = (orbit(fit, b, 1).exact - birth_density) / M_LN2;
            check(isfinite(now), "no static density at report");
            for (int j = 0; j < 2; ++j) {
                double before = previous - j * evidence;
                double after = now - j * (evidence + inc);
                if (before >= 0 && after < 0)
                    event[j] = (Crossing){t, k + 1, y, before, after};
            }
            kind_gain[k] += now - previous;
            kind_evidence[k] += inc;
            previous = now;
            evidence += inc;
        }
        last = W + 1 + reply;
        if (t == 1 || t == 10 || t == 100 || t == 300 || t == 1000 || t == 3000 || t == 10000) {
            printf("%d,%d,%d,%.12g,%.12g,%.12g,%.12g", life, start, t, kind_gain[0], kind_gain[1],
                   kind_evidence[0], kind_evidence[1]);
            for (int j = 0; j < 2; ++j) {
                Crossing c = previous < j * evidence ? event[j] : (Crossing){0};
                printf(",%d,%d,%d,%.12g,%.12g", c.t, c.kind, c.y, c.before, c.after);
            }
            puts("");
            fflush(stdout);
        }
    }
}

int main(int argc, char **argv) {
    check((argc == 3 || argc == 4) && (strcmp(argv[2], "0") == 0 || strcmp(argv[2], "1") == 0), "density STREAM LIFE");
    int life = atoi(argv[2]), tracked = 6 - life;
    Fit fit;
    check(fread(&fit, sizeof(fit), 1, stdin) == 1 && fgetc(stdin) == EOF, "bad model");
    D = DIM;
    MA = 1;
    S1 = 1;
    F = 0;
    Q = 128;
    n1 = D * D + D;
    n2 = D + 1;
    N = D + NT * n1 + WT * n2;
    points(D + n1);
    quadrature(&small, 3);
    quadrature(&large, 5);
    FILE *f[4];
    int32_t h[2];
    for (int j = 0; j < 4; ++j) {
        f[j] = fopen(argv[1], "rb");
        check(f[j] && fread(h, 4, 2, f[j]) == 2 && h[0] > life && h[1] >= 10000, "stream");
        long pos = 8 + j * (long)h[0] * h[1] + life * (long)h[1] * (j == 3 ? 8 : 1);
        check(!fseek(f[j], pos, SEEK_SET), "position");
    }
    S_[0] = 0x9E3779B97F4A7C15ull * (life + 1);
    S_[1] = S_[0] ^ 0xD1B54A32D192ED03ull;
    for (int i = 0; i < 50; ++i)
        rnd();
    bel b[M] = {0};
    for (int j = 0; j < M; ++j) {
        b[j].x = calloc(N, sizeof(double));
        b[j].P = calloc((size_t)N * N, sizeof(double));
        check(b[j].x && b[j].P, "allocation");
        SA = j / 4 % 2 ? .3 : 1;
        birth(&b[j]);
        b[j].B = 1 << (j % 4);
    }
    if (argc == 4) {
        int start = atoi(argv[3]);
        check(start > 0 && start <= M, "start index");
        date_crossing(&fit, &b[start - 1], f, life, start);
        return 0;
    }
    reference(&fit, b[tracked].B);
    condition(&b[tracked], 1);
    for (int j = 0; j < REF; ++j)
        alt[j].start_norm = alt[j].norm;
    Audit a[3][REF] = {0};
    Calibration cal[3] = {0};
    double bits = 0, oracle = 0, prior[M + 1];
    int last = -1;
    snapshot(&fit, b, life, 0, prior, 0, 0, cal, a);
    for (int t = 1; t <= 10000; ++t) {
        int act = fgetc(f[0]), word = fgetc(f[1]), reply = fgetc(f[2]);
        check((unsigned)act <= 1 && (unsigned)reply <= 1 && word >= 0 && (!act || word < W), "bad symbol");
        double lp = issue(b, tracked, a[act], &cal[act], last, 0, act ? W : 0, act ? word : 0);
        lp += issue(b, tracked, a[2], &cal[2], act ? word : W, W + 2 * act, 2, reply);
        last = W + 1 + reply;
        double truth;
        check(fread(&truth, 8, 1, f[3]) == 1, "bad truth");
        bits += (truth - lp) / M_LN2;
        oracle += truth;
        if (t == 1 || t == 10 || t == 100 || t == 300 || t == 1000 || t == 3000 || t == 10000)
            snapshot(&fit, b, life, t, prior, bits, oracle, cal, a);
    }
    for (int j = 0; j < 4; ++j)
        fclose(f[j]);
    for (int i = 0; i < M; ++i) {
        free(b[i].x);
        free(b[i].P);
    }
}

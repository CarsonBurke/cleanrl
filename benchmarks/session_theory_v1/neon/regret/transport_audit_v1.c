/* Read-only diagnostic of belief_points_v9.c at d25470a6.
   Hybrid seed 4, D4, lives 0 and 1. The reported components were
   selected by their final odds in job 52494. This is an audit,
   not a selection rule. Reports are scored before any update.
   Kinds 0,1,2 mean silent, word and reply. Drops and mean motion
   are fractions of the original group trace. See NOTES_RULE.md.
   gcc -O3 -march=native -ffast-math -fno-finite-math-only -fopenmp-simd \
       -o transport_audit_v1 transport_audit_v1.c -lm
   transport_audit_v1 /var/tmp/oab/neon/stream_hybrid_s4.bin
*/
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#pragma omp declare simd notinbranch
extern double exp(double);
#pragma omp declare simd notinbranch
extern double log(double);
#ifndef W
#define W 9 /* words; -DW=12 for another alphabet */
#endif
#define NT (W + 3)
#define WT (W + 4)
#define NN 1024
#define NS 128
#define QX 2048
#define SIMD _Pragma("omp simd")
static int D, N, n1, n2, Q;
static double SA, S1, MA, F;
typedef struct {
    double *x, *P, lw, B;
} bel;
static uint64_t S_[2];
static double rnd(void) {
    uint64_t a = S_[0], b = S_[1];
    S_[0] = b;
    a ^= a << 23;
    S_[1] = a ^ b ^ (a >> 17) ^ (b >> 26);
    return ((S_[1] + b) >> 11) * 0x1.0p-53;
}
static double gau(void) { return sqrt(-2 * log(rnd() + 1e-300)) * cos(2 * M_PI * rnd()); }
static inline int o1(int o) { return D + o * n1; }
static inline int o2(int k) { return D + NT * n1 + k * n2; }
static void birth(bel *b) {
    memset(b->x, 0, 8 * N);
    memset(b->P, 0, 8L * N * N);
    b->lw = 0;
    const double e = sqrt(F), v = 1 - F;
    for (int k = 0; k < WT; k++)
        for (int j = 0; j < n2; j++) {
            int q = o2(k) + j;
            b->P[q * N + q] = v * S1 * S1;
            b->x[q] = F > 0 ? e * S1 * gau() : k < W && j < D ? S1 * gau() : 0;
        }
    for (int o = 0; o < NT; o++)
        for (int j = 0; j < n1; j++) {
            int q = o1(o) + j;
            double s = j < D * D ? SA : S1;
            b->P[q * N + q] = v * s * s;
            b->x[q] = (j < D * D && j / D == j % D ? MA : 0) + e * s * gau();
        }
}
static double XD[NS][QX];
static void rot(double *R, int K);
static double RO[QX][W * W], RO2[QX][4];
static void points(int n) { /* n = most coordinates ever used; the first k rows serve k */
    S_[0] = 0xA0761D6478BD642Full;
    S_[1] = 0xE7037ED1A0B428DBull;
    for (int i = 0; i < 50; i++)
        rnd();
    static double X[NS][QX];
    for (int k = 0; k < n; k++) {
        for (int i = 0; i < Q; i += 2)
            X[k][i + 1] = -(X[k][i] = gau());
        for (int r = 0; r < 2; r++)
            for (int j = 0; j < k; j++) {
                double c = 0;
                for (int i = 0; i < Q; i++)
                    c += X[k][i] * X[j][i];
                c /= Q;
                for (int i = 0; i < Q; i++)
                    X[k][i] -= c * X[j][i];
            }
        double c = 0;
        for (int i = 0; i < Q; i++)
            c += X[k][i] * X[k][i];
        c = sqrt(Q / c);
        for (int i = 0; i < Q; i++)
            XD[k][i] = X[k][i] *= c;
    }
    for (int i = 0; i < Q; i++) {
        rot(RO[i], W);
        rot(RO2[i], 2);
    }
}
#define KX W
#define EX (2 * KX)
static void rot(double *R, int K) {
    for (int k = 0; k < K; k++) {
        for (int j = 0; j < K; j++)
            R[k * K + j] = gau();
        for (int r = 0; r < 2; r++)
            for (int l = 0; l < k; l++) {
                double c = 0;
                for (int j = 0; j < K; j++)
                    c += R[k * K + j] * R[l * K + j];
                for (int j = 0; j < K; j++)
                    R[k * K + j] -= c * R[l * K + j];
            }
        double c = 0;
        for (int j = 0; j < K; j++)
            c += R[k * K + j] * R[k * K + j];
        c = 1 / sqrt(c);
        for (int j = 0; j < K; j++)
            R[k * K + j] *= c;
    }
}
/* The pre-report and tilted score variance both use the actual score
   stencil. The third is the analytic variance of those same scores if
   read under the Gaussian just written. None changes a prediction. */
typedef struct {
    double n, bits, info, before, tilted, projected, mean_error;
    double content, residual, loss[4], motion[4];
} Report;

static double stencil[QX][EX][KX];
static Report *row;

static void memory_residual(double mp[16][QX], int d1) {
    for (int i = 0; i < D; ++i) {
        double avg = 0, sq = 0, c[NS] = {0};
        for (int q = 0; q < Q; ++q)
            avg += mp[i][q] / Q;
        for (int q = 0; q < Q; ++q) {
            double x = mp[i][q] - avg;
            sq += x * x / Q;
            for (int j = 0; j < d1; ++j)
                c[j] += x * XD[j][q] / Q;
        }
        row->content += sq;
        for (int j = 0; j < d1; ++j)
            sq -= c[j] * c[j];
        row->residual += sq;
    }
}

static void store_scores(int q, int K, double z[KX][EX]) {
    for (int e = 0; e < 2 * K; ++e) {
        double center = 0;
        for (int j = 0; j < K; ++j)
            center += z[j][e] / K;
        for (int j = 0; j < K; ++j)
            stencil[q][e][j] = z[j][e] - center;
    }
}

static double post_mean[KX];
static void stencil_variance(int K, double lw[QX][EX], double tot) {
    double pm[KX] = {0}, a = 0, b = 0, p = 1. / (Q * 2 * K);
    memset(post_mean, 0, sizeof(post_mean));
    for (int q = 0; q < Q; ++q)
        for (int e = 0; e < 2 * K; ++e) {
            double w = lw[q][e] / tot;
            if (w > 0)
                row->info += w * log(w / p) / M_LN2;
            for (int j = 0; j < K; ++j) {
                double z = stencil[q][e][j];
                pm[j] += p * z;
                post_mean[j] += w * z;
                a += p * z * z;
                b += w * z * z;
            }
        }
    for (int j = 0; j < K; ++j) {
        a -= pm[j] * pm[j];
        b -= post_mean[j] * post_mean[j];
    }
    row->before += a / K;
    row->tilted += b / K;
}

/* Return Var(w' [memory;1]) for w = one readout or the average
   across the reported alphabet. The last two terms are Isserlis. */
static double bilinear(const bel *b, int start, int len, double *avg) {
    double w[5] = {0}, u[5] = {0}, R[5][5] = {{0}}, C[5][5] = {{0}};
    *avg = 0;
    for (int i = 0; i < n2; ++i) {
        u[i] = i < D ? b->x[i] : 1;
        for (int l = 0; l < len; ++l) {
            int a = o2(start + l) + i;
            w[i] += b->x[a] / len;
            for (int j = 0; j < n2; ++j) {
                if (j < D)
                    C[i][j] += b->P[a * N + j] / len;
                for (int r = 0; r < len; ++r)
                    R[i][j] += b->P[a * N + o2(start + r) + j] / (len * len);
            }
        }
        *avg += u[i] * w[i] + C[i][i];
    }
    double ans = 0;
    for (int i = 0; i < n2; ++i)
        for (int j = 0; j < n2; ++j) {
            double M = i < D && j < D ? b->P[i * N + j] : 0;
            ans += u[i] * R[i][j] * u[j] + w[i] * M * w[j] + 2 * u[i] * C[i][j] * w[j] + R[i][j] * M +
                   C[i][j] * C[j][i];
        }
    return ans;
}

static void post_variance(const bel *b, int start, int K) {
    double avg;
    double extra = -bilinear(b, start, K, &avg);
    for (int i = 0; i < K; ++i) {
        double mu;
        extra += bilinear(b, start + i, 1, &mu) / K;
        row->mean_error = fmax(row->mean_error, fabs(mu - avg - post_mean[i]));
    }
    row->projected += extra;
}

static int group(int i) {
    if (i < o2(0))
        return (i - D) % n1 < D * D ? 0 : 1;
    return i < o2(W) ? 2 : 3;
}
static double scaled(int i, double v) {
    int g = group(i);
    int size[] = {NT * D * D, NT * D, W * n2, 4 * n2};
    return v / (size[g] * (g ? 1. : SA * SA));
}

/* symbol o acts (o < 0: none, memory stays), then the report y among readout rows k0 .. k0+K-1 (K = 0: nothing is reported) */
static double step(bel *b, int o, int k0, int K, int y) {
    double *x = b->x, *P = b->P;
    int s[NS], n = 0;
    const int d1 = D + n1, d2 = K * n2;
    static double Y[NS * NN], A[NS * NN], V[NS * NS], U[NS][QX], mp[16][QX];
    for (int i = 0; i < D; i++)
        s[n++] = i;
    for (int j = 0; j < n1; j++)
        s[n++] = o1(o < 0 ? 0 : o) + j;
    for (int k = 0; k < K; k++)
        for (int j = 0; j < n2; j++)
            s[n++] = o2(k0 + k) + j;
    static double Lc[NS][NS];
    for (int k = 0; k < n; k++) {
        double *yy = Y + k * N;
        memcpy(yy, P + s[k] * N, 8 * N);
        for (int j = 0; j < k; j++) {
            double c = Y[j * N + s[k]], *q = Y + j * N;
            if (c != 0)
                SIMD for (int i = 0; i < N; i++) yy[i] -= c * q[i];
        }
        double p = yy[s[k]], v = p > 1e-11 * P[s[k] * N + s[k]] && p > 1e-300 ? 1 / sqrt(p) : 0;
        SIMD for (int i = 0; i < N; i++) yy[i] *= v;
    }
    for (int k = 0; k < n; k++)
        for (int j = 0; j <= k; j++)
            Lc[k][j] = Y[j * N + s[k]];
    for (int k = 0; k < n; k++) {
        double *u = U[k];
        for (int i = 0; i < Q; i++)
            u[i] = x[s[k]];
        for (int j = 0; j <= k && j < d1; j++) {
            double c = Lc[k][j], *q = XD[j];
            if (c != 0)
                SIMD for (int i = 0; i < Q; i++) u[i] += c * q[i];
        }
    }
    const double hh = sqrt(M_PI) / 2 / b->B;
    for (int i = 0; i < D; i++)
        for (int q = 0; q < Q; q++) {
            double t = o < 0 ? U[i][q] : U[D + D * D + i][q];
            if (o >= 0) {
                for (int j = 0; j < D; j++)
                    t += U[D + i * D + j][q] * U[j][q];
                t = b->B * erf(hh * t);
            }
            mp[i][q] = t;
        }
    memory_residual(mp, d1);
    double mu[NS] = {0}, mm[16] = {0}, C[16][NS] = {{0}}, CM[16][16] = {{0}}, lpy = 0;
    memset(V, 0, 8L * n * n); /* V: second moments first, then I - covariance */
    if (!K)
        for (int q = 0; q < Q; q++)
            for (int i = 0; i < D; i++) {
                mm[i] += mp[i][q] / Q;
                for (int k = 0; k < d1; k++)
                    C[i][k] += mp[i][q] * XD[k][q] / Q;
                for (int l = 0; l < D; l++)
                    CM[i][l] += mp[i][q] * mp[l][q] / Q;
            }
    else {
        static double G[QX][NS * KX], lw[QX][EX];
        const double sc = sqrt(K);
        double mx = -INFINITY;
        for (int q = 0; q < Q; q++) { /* U_q: how the K scores read the d2 whitened readout numbers */
            double T[KX][NS], S[KX][KX], zb[KX], *g = G[q], R1[17];
            for (int j = 0; j < D; j++)
                R1[j] = mp[j][q];
            R1[D] = 1;
            for (int k = 0; k < K; k++) {
                zb[k] = 0;
                for (int a = 0; a < d2; a++)
                    T[k][a] = 0;
                for (int j = 0; j < n2; j++) {
                    int r = d1 + k * n2 + j;
                    zb[k] += R1[j] * U[r][q];
                    for (int a = 0; a <= k * n2 + j; a++)
                        T[k][a] += R1[j] * Lc[r][d1 + a];
                }
            }
            for (int k = 0; k < K; k++)
                for (int l = 0; l <= k; l++) {
                    double c = 0;
                    for (int a = 0; a < (l + 1) * n2; a++)
                        c += T[k][a] * T[l][a];
                    S[k][l] = c;
                }
            for (int k = 0; k < K; k++) {
                double dg = S[k][k];
                for (int l = 0; l <= k; l++) {
                    double t = S[k][l];
                    for (int j = 0; j < l; j++)
                        t -= S[k][j] * S[l][j];
                    S[k][l] = k == l        ? (t > 1e-13 * dg && t > 1e-300 ? sqrt(t) : 0)
                              : S[l][l] > 0 ? t / S[l][l]
                                            : 0;
                }
                for (int a = 0; a < d2; a++) {
                    double t = T[k][a];
                    for (int j = 0; j < k; j++)
                        t -= S[k][j] * g[a * K + j];
                    g[a * K + k] = S[k][k] > 0 ? t / S[k][k] : 0;
                }
            }
            const double *ro = K == KX ? RO[q] : RO2[q];
            double z[KX][EX], m[EX], t[EX] = {0};
            const int E = 2 * K;
            for (int k = 0; k < K; k++)
                for (int e = 0; e < K; e++) {
                    double c = 0;
                    for (int j = 0; j <= k; j++)
                        c += S[k][j] * ro[e * K + j];
                    z[k][2 * e] = zb[k] + sc * c;
                    z[k][2 * e + 1] = zb[k] - sc * c;
                }
            store_scores(q, K, z);
            for (int e = 0; e < E; e++)
                m[e] = z[0][e];
            for (int k = 1; k < K; k++)
                SIMD for (int e = 0; e < E; e++) m[e] = m[e] > z[k][e] ? m[e] : z[k][e];
            for (int k = 0; k < K; k++)
                SIMD for (int e = 0; e < E; e++) t[e] += exp(z[k][e] - m[e]);
            SIMD for (int e = 0; e < E; e++) lw[q][e] = z[y][e] - m[e] - log(t[e]);
            for (int e = 0; e < E; e++)
                if (lw[q][e] > mx)
                    mx = lw[q][e];
        }
        double tot = 0;
        for (int q = 0; q < Q; q++)
            for (int e = 0; e < 2 * K; e++)
                tot += lw[q][e] = exp(lw[q][e] - mx);
        lpy = mx + log(tot / (Q * 2 * K));
        stencil_variance(K, lw, tot);
        for (int q = 0; q < Q; q++) {
            const double *ro = K == KX ? RO[q] : RO2[q], *g = G[q];
            double w0 = 0, e1[KX] = {0}, E2[KX][KX] = {{0}}, xi[NS];
            for (int e = 0; e < 2 * K; e++) {
                double w = lw[q][e] / tot, sg = e & 1 ? -sc : sc;
                const double *r = ro + (e >> 1) * K;
                w0 += w;
                for (int j = 0; j < K; j++) {
                    e1[j] += w * sg * r[j];
                    for (int l = 0; l < K; l++)
                        E2[j][l] += w * K * r[j] * r[l];
                }
            }
            for (int j = 0; j < K; j++)
                E2[j][j] -= w0; /* E[eps eps'] - I, zero on average over reports */
            for (int k = 0; k < d1; k++)
                xi[k] = XD[k][q];
            double ue[NS], GE[NS * KX];
            for (int a = 0; a < d2; a++) {
                double c = 0;
                for (int j = 0; j < K; j++)
                    c += g[a * K + j] * e1[j];
                ue[a] = c;
                for (int l = 0; l < K; l++) {
                    double t = 0;
                    for (int j = 0; j < K; j++)
                        t += g[a * K + j] * E2[j][l];
                    GE[a * K + l] = t;
                }
            }
            for (int k = 0; k < d1; k++) {
                double c = w0 * xi[k];
                mu[k] += c;
                for (int l = 0; l <= k; l++)
                    V[k * n + l] += c * xi[l];
            }
            for (int a = 0; a < d2; a++) {
                mu[d1 + a] += ue[a];
                double *vv = V + (d1 + a) * n;
                for (int k = 0; k < d1; k++)
                    vv[k] += ue[a] * xi[k];
                for (int c = 0; c <= a; c++) {
                    double t = 0;
                    for (int l = 0; l < K; l++)
                        t += GE[a * K + l] * g[c * K + l];
                    vv[d1 + c] += t;
                }
            }
            for (int i = 0; i < D; i++) {
                double c = mp[i][q];
                mm[i] += w0 * c;
                for (int k = 0; k < d1; k++)
                    C[i][k] += w0 * c * xi[k];
                for (int a = 0; a < d2; a++)
                    C[i][d1 + a] += c * ue[a];
                for (int l = 0; l < D; l++)
                    CM[i][l] += w0 * c * mp[l][q];
            }
        }
        for (int a = d1; a < n; a++)
            V[a * n + a] += 1;
        for (int k = 0; k < n; k++)
            for (int l = 0; l <= k; l++)
                V[l * n + k] = V[k * n + l] = (k == l) - (V[k * n + l] - mu[k] * mu[l]);
    }
    for (int i = 0; i < D; i++) {
        for (int k = 0; k < n; k++)
            C[i][k] -= mm[i] * mu[k];
        for (int l = 0; l < D; l++)
            CM[i][l] -= mm[i] * mm[l];
    }
    if (K) {
        memset(A, 0, 8L * n * N);
        for (int k = 0; k < n; k++) {
            double *a = A + k * N;
            for (int l = 0; l < n; l++) {
                double c = V[k * n + l], *q = Y + l * N;
                SIMD for (int i = 0; i < N; i++) a[i] += c * q[i];
            }
            double c = mu[k], *q = Y + k * N;
            SIMD for (int i = 0; i < N; i++) x[i] += c * q[i];
        }
        for (int i = D; i < N; i++) {
            double *p = P + i * N;
            for (int k = 0; k < n; k++) {
                double c = A[k * N + i], *q = Y + k * N;
                if (c != 0)
                    SIMD for (int j = D; j < N; j++) p[j] -= c * q[j];
            }
        }
    }
    for (int i = 0; i < D; i++) {
        double *p = P + i * N;
        memset(p, 0, 8 * N);
        for (int k = 0; k < n; k++) {
            double c = C[i][k], *q = Y + k * N;
            SIMD for (int j = D; j < N; j++) p[j] += c * q[j];
        }
        for (int j = D; j < N; j++)
            P[j * N + i] = p[j];
        x[i] = mm[i];
    }
    for (int i = 0; i < D; i++)
        for (int l = 0; l < D; l++)
            P[i * N + l] = CM[i][l];
    return lpy;
}
static double observe(Report *r, bel *b, int o, int k0, int K, int y) {
    row = r;
    double old[NN], prior[NN];
    for (int i = D; i < N; ++i) {
        old[i] = b->x[i];
        prior[i] = b->P[i * N + i];
    }
    ++r->n;
    double lp = step(b, o, k0, K, y);
    if (K)
        post_variance(b, k0, K);
    for (int i = D; i < N; ++i) {
        int g = group(i);
        double d = b->x[i] - old[i];
        r->loss[g] += scaled(i, prior[i] - b->P[i * N + i]);
        r->motion[g] += scaled(i, d * d);
    }
    r->bits -= lp / M_LN2;
    return lp;
}

static void output(Report *r, int life, int start, int t, int kind, double excess, const bel *b) {
    if (!r->n)
        return;
    double n = r->n;
    printf("%d,%d,%d,%d,%.8f,%.0f,%.7f,%.7f,%.9g,%.9g,%.9g,%.4g,%.9g,%.9g", life, start, t, kind, excess, n,
           r->bits, r->info, r->before / n, r->tilted / n, r->projected / n, r->mean_error, r->content / n,
           r->content ? r->residual / r->content : 0.);
    double total[4] = {0};
    for (int i = D; i < N; ++i)
        total[group(i)] += scaled(i, b->P[i * N + i]);
    for (int i = 0; i < 4; ++i)
        printf(",%.10g,%.10g,%.10g", total[i], r->loss[i], r->motion[i]);
    puts("");
    if (!isfinite(excess) || r->mean_error > 1e-7)
        exit(3);
}
int main(int argc, char **argv) {
    if (argc != 2)
        return 1;
    D = 4;
    MA = 1;
    S1 = 1;
    F = 0;
    Q = 128;
    n1 = D * D + D;
    n2 = D + 1;
    N = D + NT * n1 + WT * n2;
    points(D + n1);
    bel b = {.x = calloc(N, sizeof(double)), .P = calloc((size_t)N * N, sizeof(double))};
    if (!b.x || !b.P)
        return 2;
    puts("life,start,until,kind,excess,n,surprise,point_kl,prior,tilt,gaussian,mean_check,content,residual,A_end,"
         "A_drop,A_move,c_end,c_drop,c_move,R_end,R_drop,R_move,reply_end,reply_drop,reply_move");
    for (int run = 0; run < 3; ++run) {
        int life = run != 0, start = 7 - run;
        FILE *f[4];
        int32_t h[2];
        for (int j = 0; j < 4; ++j) {
            f[j] = fopen(argv[1], "rb");
            if (!f[j] || fread(h, 4, 2, f[j]) != 2 || h[0] <= life || h[1] < 10000)
                return 2;
            long pos = 8 + j * (long)h[0] * h[1] + life * (long)h[1] * (j == 3 ? 8 : 1);
            if (fseek(f[j], pos, SEEK_SET))
                return 2;
        }
        S_[0] = 0x9E3779B97F4A7C15ull * (life + 1);
        S_[1] = S_[0] ^ 0xD1B54A32D192ED03ull;
        for (int i = 0; i < 50; ++i)
            rnd();
        for (int j = 0; j < start; ++j) {
            SA = j / 4 % 2 ? .3 : 1;
            birth(&b);
            b.B = 1 << (j % 4);
        }
        double excess = 0;
        int last = -1;
        Report report[3] = {0};
        for (int t = 1; t <= 10000; ++t) {
            int a = fgetc(f[0]), word = fgetc(f[1]), r = fgetc(f[2]);
            if ((unsigned)a > 1 || (unsigned)r > 1 || word < 0 || (a && word >= W))
                return 2;
            double lp = observe(&report[a], &b, last, 0, a ? W : 0, a ? word : 0);
            lp += observe(&report[2], &b, a ? word : W, W + 2 * a, 2, r);
            last = W + 1 + r;
            double truth;
            if (fread(&truth, 8, 1, f[3]) != 1)
                return 2;
            excess += (truth - lp) / M_LN2;
            if (t == 300 || t == 1000 || t == 3000 || t == 10000) {
                for (int j = 0; j < 3; ++j)
                    output(&report[j], life, start, t, j, excess, &b);
                memset(report, 0, sizeof(report));
                fflush(stdout);
            }
        }
        for (int j = 0; j < 4; ++j)
            fclose(f[j]);
    }
    free(b.x);
    free(b.P);
    return 0;
}

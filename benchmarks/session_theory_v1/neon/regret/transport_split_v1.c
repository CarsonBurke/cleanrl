/* Keep conditional Gaussian components for nonlinear symbol transports.
   Prior and scalar cubature controls follow belief_points_v9.c at D=2.
   The half-stencil split is selected from the current nonlinear memory
   residual, before the report. Conditional on the report the two masses
   and their joint moments sum back to the v9 point rule. The following
   moment projections need not preserve the underlying law. No claim of
   posterior domination. Merge only equal squash ranges at minimum
   posterior-weighted increase in a conditional Gaussian coding cost.
   No content replay. Unsplit controls use the same code at capacity=start.
   Cloud 0 uses v9's seed, cloud 1 increments one seed word.
   gcc -O3 -march=native -ffast-math -fno-finite-math-only -fopenmp-simd \
       -o transport_split_v1 transport_split_v1.c -lm
   transport_split_v1 STREAM FIRST COUNT ROWS Q STARTS CAPACITY CLOUD
*/
#define _XOPEN_SOURCE 700
#include <float.h>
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
#define W 9
#define NT 12
#define WT (W + 4)
#define NN 1024
#define NS 128
#define QX 2048
#define SIMD _Pragma("omp simd")
static int D, N, n1, n2, Q;
static double SA, S1, MA, F;
typedef struct {
    double *x, *P, lw, B;
    uint64_t source;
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
static void points(int n, int cloud) { /* n = most coordinates ever used; the first k rows serve k */
    S_[0] = 0xA0761D6478BD642Full + cloud;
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

static void ensure(int ok, const char *why) {
    if (!ok) {
        fprintf(stderr, "transport_split_v1: %s\n", why);
        exit(2);
    }
}
static void *checked_calloc(size_t n, size_t s) {
    void *p = calloc(n, s);
    ensure(p != NULL, "out of memory");
    return p;
}
/* Rank transport contrasts using only the current outer stencil, before
   using its report. A row of map coefficients acts on the same standard
   coordinates as the old memory. Project onto their row span, then take
   the top eigenvector of sum_i T_i^T T_i on that span, where
   T_i = E[(m'_i-E m'_i) xi xi']. Only the even part survives pairing. */
static int choose_half(int o, double L[NS][NS], double mp[16][QX], int *side, int n) {
    if (o < 0)
        return 0;
    double basis[NS][NS], t[NS][NS], gram[NS][NS], eig[NS][NS];
    int rank = 0;
    for (int k = D; k < D + D * D; ++k) {
        double *v = basis[rank], old = 0, norm = 0;
        for (int j = 0; j < n; ++j) {
            v[j] = j <= k ? L[k][j] : 0;
            old += v[j] * v[j];
        }
        if (!old)
            continue;
        for (int pass = 0; pass < 2; ++pass)
            for (int i = 0; i < rank; ++i) {
                double c = 0;
                for (int j = 0; j < n; ++j)
                    c += v[j] * basis[i][j];
                for (int j = 0; j < n; ++j)
                    v[j] -= c * basis[i][j];
            }
        for (int j = 0; j < n; ++j)
            norm += v[j] * v[j];
        if (norm <= DBL_EPSILON * old)
            continue;
        double scale = 1 / sqrt(norm);
        for (int j = 0; j < n; ++j)
            v[j] *= scale;
        ++rank;
    }
    if (!rank)
        return 0;
    for (int i = 0; i < rank; ++i)
        for (int j = 0; j < rank; ++j) {
            gram[i][j] = 0;
            eig[i][j] = i == j;
        }
    for (int k = 0; k < D; ++k) {
        double even[QX / 2], mean = 0;
        for (int h = 0; h < Q / 2; ++h) {
            even[h] = (mp[k][2 * h] + mp[k][2 * h + 1]) * .5;
            mean += even[h] - even[0];
        }
        mean /= Q / 2;
        double offset = even[0];
        for (int h = 0; h < Q / 2; ++h)
            even[h] -= offset + mean;
        for (int i = 0; i < n; ++i)
            for (int j = 0; j <= i; ++j) {
                double val = 0;
                for (int h = 0; h < Q / 2; ++h)
                    val += even[h] * XD[i][2 * h] * XD[j][2 * h];
                t[i][j] = t[j][i] = val;
            }
        for (int i = 0; i < n; ++i) {
            double z[NS];
            for (int a = 0; a < rank; ++a) {
                z[a] = 0;
                for (int j = 0; j < n; ++j)
                    z[a] += t[i][j] * basis[a][j];
            }
            for (int a = 0; a < rank; ++a)
                for (int b = 0; b < rank; ++b)
                    gram[a][b] += z[a] * z[b];
        }
    }
    double tr = 0;
    for (int i = 0; i < rank; ++i)
        tr += gram[i][i];
    if (!(tr > 0))
        return 0;
    /* Cyclic Jacobi diagonalization, stopping at machine precision. */
    for (int sweep = 0; sweep < 64; ++sweep) {
        int changes = 0;
        for (int i = 0; i < rank; ++i)
            for (int j = i + 1; j < rank; ++j) {
                double xy = gram[i][j];
                if (fabs(xy) <= DBL_EPSILON * tr)
                    continue;
                double u = (gram[j][j] - gram[i][i]) / (2 * xy);
                double tangent = copysign(1 / (fabs(u) + hypot(1, u)), u);
                double c = 1 / sqrt(1 + tangent * tangent), s = tangent * c;
                gram[i][i] -= xy * tangent;
                gram[j][j] += xy * tangent;
                gram[i][j] = gram[j][i] = 0;
                for (int k = 0; k < rank; ++k) {
                    if (k != i && k != j) {
                        double x = gram[k][i], y = gram[k][j];
                        gram[k][i] = gram[i][k] = c * x - s * y;
                        gram[k][j] = gram[j][k] = s * x + c * y;
                    }
                    double x = eig[k][i], y = eig[k][j];
                    eig[k][i] = c * x - s * y;
                    eig[k][j] = s * x + c * y;
                }
                ++changes;
            }
        if (!changes)
            break;
    }
    int lead = 0;
    for (int i = 1; i < rank; ++i)
        if (gram[i][i] > gram[lead][lead])
            lead = i;
    double axis[NS] = {0};
    for (int k = 0; k < n; ++k)
        for (int j = 0; j < rank; ++j)
            axis[k] += basis[j][k] * eig[j][lead];
    for (int q = 0; q < Q; q += 2) {
        double v = 0;
        for (int k = 0; k < n; ++k)
            v += axis[k] * XD[k][q];
        side[q] = v < 0;
        side[q + 1] = !side[q];
    }
    return 1;
}
static int branch(const bel *b, int o, int k0, int K, int y, int split, bel *out) {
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

    int side[QX] = {0};
    int count = 1 + (split && choose_half(o, Lc, mp, side, d1));
    static double G[QX][NS * KX], lw[QX][EX];
    const double sc = sqrt(K);
    if (K) {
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
            for (int e = 0; e < E; e++)
                m[e] = z[0][e];
            for (int k = 1; k < K; k++)
                SIMD for (int e = 0; e < E; e++) m[e] = m[e] > z[k][e] ? m[e] : z[k][e];
            for (int k = 0; k < K; k++)
                SIMD for (int e = 0; e < E; e++) t[e] += exp(z[k][e] - m[e]);
            SIMD for (int e = 0; e < E; e++) lw[q][e] = z[y][e] - m[e] - log(t[e]);
        }
    }
    for (int half = 0; half < count; ++half) {
        double mu[NS] = {0}, mm[16] = {0}, C[16][NS] = {{0}}, CM[16][16] = {{0}};
        memset(V, 0, 8L * n * n);
        double lpy = -log(count);
        if (!K) {
            /* A silent symbol can partition static weights too. Updating
               only memory in the child would break the global balance. */
            double w0 = (double)count / Q;
            for (int q = 0; q < Q; ++q)
                if (side[q] == half) {
                    if (count > 1)
                        for (int k = 0; k < d1; ++k) {
                            double c = w0 * XD[k][q];
                            mu[k] += c;
                            for (int l = 0; l <= k; ++l)
                                V[k * n + l] += c * XD[l][q];
                        }
                    for (int i = 0; i < D; ++i) {
                        double c = w0 * mp[i][q];
                        mm[i] += c;
                        for (int k = 0; k < d1; ++k)
                            C[i][k] += c * XD[k][q];
                        for (int l = 0; l < D; ++l)
                            CM[i][l] += c * mp[l][q];
                    }
                }
        } else {
            /* Normalize each side separately to retain even tiny masses.
               Divide by ALL prior stencil points, not the half count. */
            double mx = -INFINITY, tot = 0;
            for (int q = 0; q < Q; ++q)
                if (side[q] == half)
                    for (int e = 0; e < 2 * K; ++e)
                        mx = fmax(mx, lw[q][e]);
            for (int q = 0; q < Q; ++q)
                if (side[q] == half)
                    for (int e = 0; e < 2 * K; ++e)
                        tot += lw[q][e] = exp(lw[q][e] - mx);
            lpy = mx + log(tot / (Q * 2 * K));
            for (int q = 0; q < Q; q++)
                if (side[q] == half) {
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
        }
        int update_static = K || count > 1;
        if (update_static) {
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

        bel *child = &out[half];
        child->B = b->B;
        child->lw = b->lw + lpy;
        double *x1 = child->x, *P1 = child->P;
        memcpy(x1, x, N * sizeof(double));
        memcpy(P1, P, (size_t)N * N * sizeof(double));
        if (update_static) {
            memset(A, 0, 8L * n * N);
            for (int k = 0; k < n; k++) {
                double *a = A + k * N;
                for (int l = 0; l < n; l++) {
                    double c = V[k * n + l], *q = Y + l * N;
                    SIMD for (int i = 0; i < N; i++) a[i] += c * q[i];
                }
                double c = mu[k], *q = Y + k * N;
                SIMD for (int i = 0; i < N; i++) x1[i] += c * q[i];
            }
            for (int i = D; i < N; i++) {
                double *p = P1 + i * N;
                for (int k = 0; k < n; k++) {
                    double c = A[k * N + i], *q = Y + k * N;
                    if (c != 0)
                        SIMD for (int j = D; j < N; j++) p[j] -= c * q[j];
                }
            }
        }
        for (int i = 0; i < D; i++) {
            double *p = P1 + i * N;
            memset(p, 0, 8 * N);
            for (int k = 0; k < n; k++) {
                double c = C[i][k], *q = Y + k * N;
                SIMD for (int j = D; j < N; j++) p[j] += c * q[j];
            }
            for (int j = D; j < N; j++)
                P1[j * N + i] = p[j];
            x1[i] = mm[i];
        }
        for (int i = 0; i < D; i++)
            for (int l = 0; l < D; l++)
                P1[i * N + l] = CM[i][l];
    }
    return count;
}
/* The price uses the best Gaussian code with each map or readout
   independent given memory. This restriction is ONLY for pricing.
   Factor memory first, then each group's covariance given memory.
   Cache the LDL factors in local column order. */
enum { CAP = 16, CHILD = 2 * CAP };
typedef struct {
    double diag[NN], repair[NN], *lower, logdet[NT + WT + 1];
} Factor;

static long repairs;
static int width;
static int block(int g, int *idx) {
    for (int k = 0; k < D; ++k)
        idx[k] = k;
    if (!g)
        return D;
    int len = g <= NT ? n1 : n2, start = g <= NT ? o1(g - 1) : o2(g - NT - 1);
    for (int k = 0; k < len; ++k)
        idx[D + k] = start + k;
    return D + len;
}

static void factor(const bel *b, Factor *f) {
    int idx[NS];
    for (int g = 0; g <= NT + WT; ++g) {
        double logdet = 0;
        int n = block(g, idx);
        for (int i = g ? D : 0; i < n; ++i) {
            int u = idx[i];
            double *l = f->lower + u * width;
            const double *p = b->P + u * N;
            double h[NS], diag = p[u];
            for (int j = 0; j < i; ++j) {
                int v = idx[j];
                double *r = f->lower + v * width;
                double t = p[v];
                for (int k = 0; k < j; ++k)
                    t -= h[k] * r[k];
                h[j] = t;
                l[j] = t / f->diag[v];
                diag -= l[j] * t;
            }
            /* Singular to working precision: resolve only to a numerical pivot.
               No modification to the covariance used to learn. */
            double pivot = fmax(diag, DBL_EPSILON * fmax(1., p[u]));
            f->repair[u] = pivot - diag;
            repairs += pivot != diag;
            f->diag[u] = pivot;
            logdet += log(pivot);
        }
        f->logdet[g] = logdet;
    }
}

/* Divided differences of LDL pivots avoid subtracting two almost
   equal log determinants when the light share t is tiny. If P is
   the pooled covariance, start with H=(P-P_b)/t. After each Schur
   complement H is the same quotient for the remaining variables. */
static double detdiff(const bel *a, const bel *b, const Factor *fa, const Factor *fb, double t, double u, int g) {
    int idx[NS], n = block(g, idx);
    double h[NS][NS], cost = 0, dx[NS];
    for (int i = 0; i < n; ++i) {
        int v = idx[i];
        dx[i] = a->x[v] - b->x[v];
        for (int j = 0; j <= i; ++j) {
            int pos = v * N + idx[j];
            h[i][j] = a->P[pos] - b->P[pos] + u * dx[i] * dx[j];
        }
        /* Apply the same numerical pivot repairs on both sides
           of the divided difference, only for ranking these pairs. */
        h[i][i] += fa->repair[v] - fb->repair[v];
    }
    for (int k = 0; k < n; ++k) {
        double d = fb->diag[idx[k]], dd = h[k][k], pivot = d + t * dd;
        if (!(pivot > 0))
            return INFINITY;
        if (!g || k >= D) {
            double z = dd / d;
            cost += t * z == 0 ? z : log1p(t * z) / t;
        }
        double cross[NS];
        for (int i = k + 1; i < n; ++i) {
            double r = fb->lower[idx[i] * width + k];
            cross[i] = d * r + t * h[i][k];
            double dl = (h[i][k] - r * dd) / pivot;
            for (int j = k + 1; j <= i; ++j)
                h[i][j] -= dl * cross[j] + r * h[j][k];
        }
    }
    return cost;
}

typedef struct {
    double value; /* log price, or lower bound from memory alone */
    int done;
} Price;
static double pluslog(double x, double y) { return fmax(x, y) + log1p(exp(-fabs(x - y))); }

/* alpha is the lighter share. The entropy increase divided by that
   share is (logdet(P)-logdet(B))/alpha + logdet(B)-logdet(A).
   Each conditional block's increase is nonnegative: two separate
   regressions can always emulate the pooled one. */
static double price(const bel *a, const bel *b, const Factor *fa, const Factor *fb, int full) {
    if (a->lw > b->lw)
        return price(b, a, fb, fa, full);
    double odds = exp(a->lw - b->lw), u = 1 / (1 + odds), t = u * odds;
    double sum = 0;
    for (int g = 0; g <= (full ? NT + WT : 0); ++g) {
        double v = detdiff(a, b, fa, fb, t, u, g) + fb->logdet[g] - fa->logdet[g];
        if (!isfinite(v))
            return INFINITY;
        sum += fmax(0, v);
    }
    return a->lw + log(fmax(sum, DBL_MIN));
}

static void join(bel *a, const bel *b) {
    a->source |= b->source;
    /* Merge the complete state, including all inter-map covariances. */
    double total = pluslog(a->lw, b->lw);
    double t = exp(a->lw - total), u = exp(b->lw - total);
    double d[NN];
    for (int i = 0; i < N; ++i)
        d[i] = a->x[i] - b->x[i];
    for (int i = 0; i < N; ++i) {
        double *p = a->P + i * N;
        const double *q = b->P + i * N;
        double z = t * u * d[i];
        SIMD for (int j = 0; j < N; ++j) p[j] = t * p[j] + u * q[j] + z * d[j];
        a->x[i] = t * a->x[i] + u * b->x[i];
    }
    a->lw = total;
}

static Price fees[CHILD][CHILD];
static Factor factors[CHILD];
static int active[CHILD];
static void refresh(bel *pool, int i, int n) {
    factor(&pool[i], &factors[i]);
    for (int j = 0; j < n; ++j)
        if (active[j] && j != i && pool[i].B == pool[j].B) {
            int lo = j < i ? j : i, hi = j < i ? i : j;
            fees[lo][hi] = (Price){price(pool + lo, pool + hi, factors + lo, factors + hi, 0), 0};
        }
}

static void compress(bel *src, int count, bel *dst, int cap) {
    for (int i = 0; i < count; ++i) {
        active[i] = 1;
        if (count > cap)
            refresh(src, i, i);
    }
    for (int live = count; live > cap;) {
        double best = INFINITY;
        int a = -1, b = -1;
        for (int i = 0; i < count; ++i)
            if (active[i])
                for (int j = i + 1; j < count; ++j)
                    if (active[j] && src[i].B == src[j].B && fees[i][j].value < best) {
                        a = i;
                        b = j;
                        best = fees[i][j].value;
                    }
        ensure(a >= 0, "no finite merge price");
        if (!fees[a][b].done) {
            fees[a][b] = (Price){price(src + a, src + b, factors + a, factors + b, 1), 1};
            continue;
        }
        join(src + a, src + b);
        active[b] = 0;
        --live;
        if (live > cap)
            refresh(src, a, count);
    }
    for (int i = 0, k = 0; i < count; ++i)
        if (active[i]) {
            bel tmp = dst[k];
            dst[k++] = src[i];
            src[i] = tmp;
        }
}
typedef struct {
    bel now[CAP], child[CHILD];
    int count, limit, split;
    long decisions;
    double eff, separated, err, pmax, split_err, within_bits;
    int checked[3];
    bel reference;
} Pool;

static void allocate(bel *b) {
    b->x = checked_calloc(N, sizeof(double));
    b->P = checked_calloc((size_t)N * N, sizeof(double));
}

static double logmass(const bel *b, int count) {
    double z = b[0].lw;
    for (int i = 1; i < count; ++i)
        z = pluslog(z, b[i].lw);
    ensure(isfinite(z), "nonfinite mixture mass");
    return z;
}

/* Audit collapse without a second pass over any data. Check full
   means and every diagonal raw moment, including the new memory. */
static void moments(const bel *b, int count, double *s) {
    memset(s, 0, 2 * N * sizeof(double));
    for (int i = 0; i < count; ++i) {
        double w = exp(b[i].lw);
        for (int j = 0; j < N; ++j) {
            double x = b[i].x[j];
            s[j] += w * x;
            s[N + j] += w * (b[i].P[j * N + j] + x * x);
        }
    }
}
/* On each life's first split of each report type, use the same
   incoming arrays to check the split against the unsplit integral,
   including every cross moment. The reference never enters the filter. */
static void audit_split(Pool *p, const bel *b, const bel *children, int o, int k0, int k, int y) {
    int type = k == 0 ? 0 : k == 2 ? 1 : 2;
    if (p->checked[type])
        return;
    p->checked[type] = 1;
    bel *ref = &p->reference;
    branch(b, o, k0, k, y, 0, ref);
    double lp = pluslog(children[0].lw, children[1].lw);
    double u = exp(children[0].lw - lp), v = exp(children[1].lw - lp);
    double err = fabs(lp - ref->lw);
    for (int i = 0; i < N; ++i) {
        double m = u * children[0].x[i] + v * children[1].x[i];
        err = fmax(err, fabs(m - ref->x[i]) / (1 + fabs(ref->x[i])));
        for (int j = 0; j < N; ++j) {
            double a = children[0].x[i] - children[1].x[i];
            double d = children[0].x[j] - children[1].x[j];
            double cov = u * children[0].P[i * N + j] + v * children[1].P[i * N + j] + u * v * a * d;
            double goal = ref->P[i * N + j];
            ensure(isfinite(cov) && isfinite(goal), "nonfinite branch covariance");
            err = fmax(err, fabs(cov - goal) / (1 + fabs(goal)));
        }
    }
    ensure(err < 1e-8, "split moment conservation failed");
    p->split_err = fmax(p->split_err, err);
}

static double update(Pool *p, int o, int k0, int k, int y) {
    double before[2 * NN], after[2 * NN], joint[CAP] = {0};
    int n = 0;
    double logjoint[CAP];
    for (int i = 0; i < p->count; ++i) {
        int part = branch(p->now + i, o, k0, k, y, p->split, p->child + n);
        if (part == 2)
            audit_split(p, p->now + i, p->child + n, o, k0, k, y);
        for (int s = 0; s < part; ++s)
            p->child[n + s].source = UINT64_C(1) << (2 * i + s);
        logjoint[i] = part == 2 ? pluslog(p->child[n].lw, p->child[n + 1].lw) : p->child[n].lw;
        if (part == 2)
            joint[i] = exp(logjoint[i]);
        n += part;
    }
    double lp = logmass(p->child, n);
    ensure(lp < 1e-8 && (k || fabs(lp) < 1e-8), "report normalization failed");
    for (int i = 0; i < n; ++i)
        p->child[i].lw -= lp;
    /* How much did this actual report distinguish the incoming
       readings at each range? Use the posterior-weighted conditional
       KL in bits. This read-only diagnostic never sets a merge. */
    if (k)
        for (int i = 0; i < p->count; ++i) {
            double prior = p->now[i].lw, post = logjoint[i];
            for (int j = 0; j < p->count; ++j)
                if (i != j && p->now[i].B == p->now[j].B) {
                    prior = pluslog(prior, p->now[j].lw);
                    post = pluslog(post, logjoint[j]);
                }
            p->within_bits += exp(logjoint[i] - lp) * ((logjoint[i] - post) - (p->now[i].lw - prior)) / log(2.);
        }
    if (n > p->limit)
        moments(p->child, n, before);
    compress(p->child, n, p->now, p->limit);
    if (n > p->limit) {
        moments(p->now, p->limit, after);
        for (int j = 0; j < 2 * N; ++j) {
            double e = fabs(after[j] - before[j]) / (1 + fabs(before[j]));
            ensure(isfinite(e), "moment audit failed");
            p->err = fmax(p->err, e);
        }
    }
    int old = p->count;
    p->count = n > p->limit ? p->limit : n;
    if (p->split && o >= 0) {
        double sq = 0, maxw = 0;
        for (int j = 0; j < p->count; ++j) {
            double w = exp(p->now[j].lw);
            sq += w * w;
            maxw = fmax(maxw, w);
            uint64_t bits = p->now[j].source;
            for (int i = 0; i < old; ++i)
                if (((bits >> (2 * i)) & 3) == 3)
                    joint[i] = 0;
        }
        for (int i = 0; i < old; ++i)
            p->separated += joint[i] / exp(lp);
        p->eff += 1 / sq;
        p->pmax += maxw;
        ++p->decisions;
    }
    return lp;
}

static int positive(const char *v) {
    char *end;
    long n = strtol(v, &end, 10);
    ensure(*v && !*end && n >= 0 && n <= INT32_MAX, "invalid argument");
    return (int)n;
}

int main(int argc, char **argv) {
    ensure(argc == 9, "STREAM FIRST COUNT ROWS Q STARTS CAPACITY CLOUD (STARTS=CAPACITY for unsplit)");
    const int cloud = positive(argv[8]);
    const int first = positive(argv[2]), count = positive(argv[3]), rows = positive(argv[4]);
    Q = positive(argv[5]);
    const int starts = positive(argv[6]), limit = positive(argv[7]);
    ensure(count > 0 && starts > 0 && starts <= limit && limit <= CAP, "invalid pool sizes");
    setvbuf(stdout, NULL, _IOLBF, 0);
    D = 2;
    MA = 1;
    S1 = 1;
    F = 0;
    n1 = D * D + D;
    n2 = D + 1;
    width = D + n1;
    N = D + NT * n1 + WT * n2;
    ensure(D + n1 + W * n2 <= NS && N <= NN && !(Q % 2) && Q >= 4 * width && Q <= QX, "invalid dimensions");
    FILE *stream[4];
    for (int i = 0; i < 4; ++i) {
        stream[i] = fopen(argv[1], "rb");
        ensure(stream[i] != NULL, "stream open");
    }
    int32_t h[2];
    ensure(fread(h, 4, 2, stream[0]) == 2 && h[0] > 0 && h[1] > 0, "stream header");
    ensure(first <= h[0] && count <= h[0] - first && rows > 0 && rows <= h[1], "stream range");
    int64_t plane = (int64_t)h[0] * h[1];
    const char *name = strrchr(argv[1], '/');
    name = name ? name + 1 : argv[1];
    points(width, cloud);
    Pool p = {0};
    allocate(&p.reference);
    p.limit = limit;
    p.split = limit > starts;
    for (int i = 0; i < limit; ++i)
        allocate(&p.now[i]);
    for (int i = 0; i < 2 * limit; ++i) {
        allocate(&p.child[i]);
        factors[i].lower = checked_calloc((size_t)N * width, sizeof(double));
    }
    double total = 0;
    for (int life = first; life < first + count; ++life) {
        for (int j = 0; j < 4; ++j)
            ensure(fseeko(stream[j], 8 + j * plane + (int64_t)life * h[1] * (j == 3 ? 8 : 1), SEEK_SET) == 0,
                   "seek");
        S_[0] = 0x9E3779B97F4A7C15ull * (life + 1);
        S_[1] = S_[0] ^ 0xD1B54A32D192ED03ull;
        for (int i = 0; i < 50; ++i)
            rnd();
        p.count = starts;
        p.eff = p.pmax = p.err = p.separated = 0;
        p.decisions = repairs = 0;
        p.split_err = p.within_bits = 0;
        memset(p.checked, 0, sizeof(p.checked));
        for (int i = 0; i < starts; ++i) {
            SA = i / 4 % 2 ? .3 : 1;
            birth(&p.now[i]);
            p.now[i].B = 1 << (i % 4);
            p.now[i].lw = -log(starts);
        }
        int last = -1;
        double bits = 0;
        clock_t begin = clock();
        for (int t = 1; t <= rows; ++t) {
            int a = fgetc(stream[0]), w = fgetc(stream[1]), flag = fgetc(stream[2]);
            ensure((unsigned)a < 2 && (unsigned)flag < 2 && w >= 0 && (!a || w < W), "bad symbol");
            double lp = update(&p, last, 0, a ? W : 0, a ? w : 0);
            lp += update(&p, a ? w : W, W + 2 * a, 2, flag);
            last = W + 1 + flag;
            double truth;
            ensure(fread(&truth, 8, 1, stream[3]) == 1 && isfinite(truth), "oracle");
            bits += (truth - lp) / log(2.);
            if (t == 1000 || t == 3000 || t == rows) {
                double denom = p.decisions ? p.decisions : 1;
                printf("%s Q=%d cloud=%d pool=%d/%d life=%d rows=%d bits=%.6f us=%.1f ESS=%.4f top=%.4f sep=%.4f "
                       "moment=%.2g branch=%.2g repairs=%ld within=%.6f\n",
                       name, Q, cloud, starts, limit, life, t, bits,
                       1e6 * (clock() - begin) / (t * (double)CLOCKS_PER_SEC), p.eff / denom, p.pmax / denom,
                       p.separated / denom, p.err, p.split_err, repairs, p.within_bits);
            }
        }
        total += bits;
    }
    printf("MEAN %s Q=%d cloud=%d pool=%d/%d count=%d rows=%d bits=%.6f\n", name, Q, cloud, starts, limit, count, rows,
           total / count);
    free(p.reference.x);
    free(p.reference.P);
    for (int i = 0; i < limit; ++i) {
        free(p.now[i].x);
        free(p.now[i].P);
    }
    for (int i = 0; i < 2 * limit; ++i) {
        free(p.child[i].x);
        free(p.child[i].P);
        free(factors[i].lower);
    }
    for (int j = 0; j < 4; ++j)
        fclose(stream[j]);
}

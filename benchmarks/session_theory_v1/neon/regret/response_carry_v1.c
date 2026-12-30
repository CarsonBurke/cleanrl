/* A one-pass code for triangular symbol maps. Each reading carries the
   exact linear function of ALL write amplitudes, from the first row.
   q' = a[o] q,  h' = r b[o] h + c[o] q. h = dot(c, response).
   Start q=1, h=0. The diagonal prior enumerates the identity and every
   one-symbol orientation change (neither token nor end privileged).
   r has the arcsine prior via twelve equal Chebyshev weights. Each word
   and each reply logit gets its own amplitudes, offset and coefficient
   of q. The readout filter is approximate. The odds are exact for its
   prequential forecasts. No fitted hidden contents, row buffer or replay.

   The paired control projects q and the response onto the affine span
   of r and all diagonal coefficients under the new odds after EACH symbol.
   Input: int32 L,T; action, word, reply uint8 planes; oracle log p float64.
   gcc -O3 -march=native -fopenmp-simd -o response_carry_v1 response_carry_v1.c -lm
   response_carry_v1 FIRST_LIFE COUNT ROWS WORD_COUNT STREAM [WORD_COUNT STREAM ...]
   The supplied alphabet size is metadata. The filename only labels output. */
#define _POSIX_C_SOURCE 200809L
#include <errno.h>
#include <float.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum { RADII = 12, GROUP = 3 * RADII, MAX_WORDS = 64, MAX_D = MAX_WORDS + 5 };
#define SIMD _Pragma("omp simd")
#define DOT _Pragma("omp simd reduction(+:sum)")

static void require(int ok, const char *message) {
    if (!ok) { fprintf(stderr, "response_carry_v1: %s\n", message); exit(2); }
}
static void *alloc(size_t n, size_t bytes) {
    void *p = calloc(n, bytes);
    require(p != NULL, "out of memory");
    return p;
}
static int number(const char *s) {
    char *end;
    errno = 0;
    long n = strtol(s, &end, 10);
    require(!errno && *s && !*end && n >= 0 && n <= INT32_MAX, "invalid integer");
    return (int)n;
}

typedef struct {
    double r, drive, logw, mass;
    int flip_q, flip_h;
} Mode;

typedef struct {
    int words, symbols, d, modes, control;
    Mode *mode;
    double *x;                   /* amplitude response, q, intercept */
    double *head[3];             /* separate word and both reply fits */
    double *res, *basis;         /* control workspace */
} Learner;

static Learner birth(int words, int control) {
    const int symbols = words + 3, d = symbols + 2, n = RADII + GROUP * symbols;
    Learner m = { .words=words, .symbols=symbols, .d=d, .modes=n, .control=control };
    m.mode = alloc(n, sizeof(Mode));
    m.x = alloc((size_t)n*d, sizeof(double));
    if (control) {
        m.res = alloc((size_t)n*(d+1), sizeof(double));
        m.basis = alloc(n, sizeof(double));
    }
    for (int a=0; a<3; ++a) {
        int stride = d * (d + (a ? 2 : words));
        m.head[a] = alloc((size_t)n*stride, sizeof(double));
        for (int i=0; i<n; ++i)
            for (int j=0; j<d; ++j) m.head[a][i*stride+j*d+j] = 1;
    }
    for (int i=0; i<n; ++i) {
        int pattern = i/RADII, token = pattern ? (pattern-1)/3 : -1;
        int departures = pattern ? 1 + (pattern-1)%3 : 0;
        double r = .5 + .5*cos(acos(-1.) * ((i%RADII)+.5) / RADII);
        m.mode[i] = (Mode){ .r=r, .drive=sqrt(1-r*r), .logw=-log(n), .mass=1./n,
            .flip_q=(departures & 1) ? token : -1, .flip_h=(departures & 2) ? token : -1 };
        /* Scale both constant inputs to give one unit of prior logit variance. */
        m.x[i*d+symbols] = m.x[i*d+symbols+1] = sqrt(.5);
    }
    return m;
}

static void release(Learner *m) {
    free(m->mode); free(m->x); free(m->res); free(m->basis);
    for (int a=0; a<3; ++a) free(m->head[a]);
}

/* One covariance C in feature coordinates per categorical head.
   Use the binary logistic-normal attenuation on pairwise contrasts:
   variance 2v gives alpha = 1/sqrt(1+pi*v/4). Approximate the score
   mean displacement by alpha Cx (onehot-p). Moment balance averaged
   over the K-1 output contrasts subtracts alpha² (1-|p|²)/(K-1) Cxx'C.
   Hence PSD in exact arithmetic (trace factor <=1/K). */
static inline double report(double *restrict head, const double *restrict x,
                            int d, int k, int y) {
    double cx[MAX_D], logits[MAX_WORDS] = {0}, p[MAX_WORDS], top = -INFINITY;
    double *coef = head + d*d;
    for (int j=0; j<d; ++j) {
        const double *row = head + j*d;
        double sum = 0;
        DOT for (int h=0; h<d; ++h) sum += row[h] * x[h];
        cx[j] = sum;
    }
    double v = 0;
    for (int j=0; j<d; ++j) v += x[j]*cx[j];
    const double alpha = 1/sqrt(1+(acos(-1.)/4)*v);
    for (int u=0; u<k; ++u) {
        const double *w = coef + u*d;
        double sum = 0;
        DOT for (int j=0; j<d; ++j) sum += w[j]*x[j];
        logits[u] = alpha*sum;
        if (logits[u] > top) top = logits[u];
    }
    double z = 0, norm = 0;
    for (int u=0; u<k; ++u) z += p[u] = exp(logits[u]-top);
    const double lp = (logits[y]-top) - log(z);
    for (int u=0; u<k; ++u) {
        p[u] /= z;
        norm += p[u]*p[u];
        const double gain = alpha*((u==y)-p[u]);
        double *w = coef + u*d;
        SIMD for (int j=0; j<d; ++j) w[j] += gain*cx[j];
    }
    double price = alpha*alpha*(1-norm)/(k-1);
    for (int j=0; j<d; ++j) {
        const double gain = price*cx[j];
        double *row = head+j*d;
        SIMD for (int h=0; h<d; ++h) row[h] -= gain*cx[h];
    }
    return lp;
}

/* Weighted Gram-Schmidt. Remove the direction in basis from every
   column of res over its support. The posterior is normalized. */
static void remove_direction(Learner *m, int start, int end) {
    int cols = m->d;
    double sums[MAX_D+1] = {0}, norm = 0;
    for (int i=start; i<end; ++i) {
        double w = m->mode[i].mass*m->basis[i];
        norm += w*m->basis[i];
        double *row = m->res+i*cols;
        SIMD for (int j=0; j<cols; ++j) sums[j] += w*row[j];
    }
    if (norm <= DBL_EPSILON) return;  /* numerical rank */
    for (int j=0; j<cols; ++j) sums[j] /= norm;
    for (int i=start; i<end; ++i) {
        double b = m->basis[i], *row = m->res+i*cols;
        SIMD for (int j=0; j<cols; ++j) row[j] -= b*sums[j];
    }
}

static void project(Learner *m) {
    const int n=m->modes, d=m->d, cols=d;
    /* Columns 1, r and, for each symbol, 1[a=-1], r*1[b=-1].
       This includes r as an extra coordinate of the transport. Other
       than 1,r, different symbols' departures have disjoint support. */
    for (int i=0; i<n; ++i) {
        double *row = m->res + i*cols;
        row[0]=1; row[1]=m->mode[i].r;
        /* Project the physical response to c, before its prior scaling.
           q is already affine: each mode changes at most one symbol,
           so q is 1 minus twice that symbol's odd-visit indicator
           times its flip indicator. Leave q exact in both arms. */
        const double inv = 1/m->mode[i].drive;
        SIMD for (int j=0; j<d-2; ++j) row[j+2] = inv*m->x[i*d+j];
    }
    for (int l=RADII; l<n; l+=GROUP) {
        double mass=0, cross=0;
        for (int i=l; i<l+GROUP; ++i) {
            Mode *b=m->mode+i;
            m->basis[i]=b->flip_q>=0;
            if (b->flip_q>=0) {
                mass+=b->mass;
                if (b->flip_h>=0) cross+=b->mass*b->r;
            }
        }
        remove_direction(m,l,l+GROUP);
        double shift = mass>0 ? cross/mass : 0;
        for (int i=l; i<l+GROUP; ++i) {
            Mode *b=m->mode+i;
            m->basis[i]=(b->flip_h>=0 ? b->r : 0) - shift*m->basis[i];
        }
        remove_direction(m,l,l+GROUP);
    }
    for (int j=0; j<2; ++j) {
        for (int i=0; i<n; ++i) m->basis[i] = m->res[i*cols+j];
        remove_direction(m,0,n);
    }
    for (int i=0; i<n; ++i) {
        double *x=m->x+i*d, *r=m->res+i*cols+2;
        const double drive = m->mode[i].drive;
        SIMD for (int j=0; j<d-2; ++j) x[j]-=drive*r[j];
    }
}

/* Finish any report before accepting its symbol. The pre-update
   log forecast is the log normalizer of the odds at that report. */
static double read_report(Learner *m, int channel, int y) {
    const int k=channel ? 2 : m->words, d=m->d, stride=d*(d+k);
    double top=-INFINITY, total=0;
    for (int i=0; i<m->modes; ++i) {
        Mode *b=m->mode+i;
        b->logw += report(m->head[channel]+i*stride, m->x+i*d, d, k, y);
        if (b->logw>top) top=b->logw;
    }
    for (int i=0; i<m->modes; ++i) {
        Mode *b=m->mode+i;
        total += b->mass = exp(b->logw-top);
    }
    double lp=top+log(total);
    require(isfinite(lp) && lp<=1e-9, "nonfinite or invalid mixture score");
    for (int i=0; i<m->modes; ++i) {
        m->mode[i].mass /= total;
        m->mode[i].logw -= lp;
    }
    return lp;
}
static void write_symbol(Learner *m, int symbol) {
    int d=m->d, s=m->symbols;
    for (int i=0; i<m->modes; ++i) {
        const Mode *b=m->mode+i;
        double *x=m->x+i*d, gain=b->flip_h==symbol ? -b->r : b->r;
        SIMD for (int j=0; j<s; ++j) x[j] *= gain;
        /* x[s] is q/sqrt(2), drives have prior sd sqrt(1-r²). */
        x[symbol] += b->drive*sqrt(2.)*x[s];
        if (b->flip_q==symbol) x[s] = -x[s];
    }
}

/* Read four planes through independent forward cursors. The oracle
   is read only after the two learners have finished the row. */
static void run(const char *path, int words, int first, int count, int rows) {
    FILE *fp[4];
    int32_t h[2];
    for (int i=0; i<4; ++i) {
        fp[i]=fopen(path,"rb");
        require(fp[i]!=NULL, "open stream");
    }
    require(fread(h,sizeof(*h),2,fp[0])==2 && h[0]>0 && h[1]>0, "bad stream header");
    require(first<=h[0] && count>0 && count<=h[0]-first && rows>0 && rows<=h[1], "range exceeds stream");
    const int64_t plane=(int64_t)h[0]*h[1];
    double totals[2][4]={{0}};
    int mark[4]={1000,3000,10000,30000};
    for (int l=first; l<first+count; ++l) {
        for (int j=0; j<4; ++j)
            require(!fseeko(fp[j],8+j*plane+(int64_t)l*h[1]*(j==3?8:1),SEEK_SET),"seek");
        Learner model[2] = {birth(words,0),birth(words,1)};
        double bill[2]={0}, deficit[2]={0};
        clock_t start=clock();
        for (int t=1; t<=rows; ++t) {
            int a=fgetc(fp[0]), w=fgetc(fp[1]), flag=fgetc(fp[2]);
            require((unsigned)a<=1 && (unsigned)flag<=1 && w>=0 && (!a || w<words),"invalid row");
            double lp[2]={0};
            for (int k=0; k<2; ++k) {
                Learner *m=&model[k];
                if (a) lp[k]+=read_report(m,0,w);
                if (m->control && t>1) project(m);
                write_symbol(m,a?w:words);
                lp[k]+=read_report(m,1+a,flag);
                if (m->control) project(m);
                write_symbol(m,words+1+flag);
                /* The following word, if reported, gets the exact
                   updated signature. Projection is deferred until
                   that report, or just before a pass is written. */
            }
            double oracle;
            require(fread(&oracle,sizeof(double),1,fp[3])==1 && isfinite(oracle),"invalid oracle");
            for (int k=0; k<2; ++k) {
                bill[k]+=(oracle-lp[k])/log(2.);
                deficit[k]-=lp[k]/log(2.);
                for (int j=0; j<4; ++j) if (mark[j]==t) totals[k][j]+=bill[k];
            }
            if (t==rows || t==1000 || t==3000 || t==10000)
                printf("%s life=%d rows=%d carry=%.4f projected=%.4f code=%.4f/%.4f pair_us=%.1f\n",
                    path,l,t,bill[0],bill[1],deficit[0],deficit[1],
                    1e6*(clock()-start)/(CLOCKS_PER_SEC*(double)t));
        }
        release(&model[0]); release(&model[1]);
    }
    for (int j=0; j<4; ++j) {
        fclose(fp[j]);
        if (mark[j]<=rows) printf("MEAN %s lives=%d rows=%d carry=%.4f projected=%.4f gap=%.4f\n",
            path,count,mark[j],totals[0][j]/count,totals[1][j]/count,(totals[1][j]-totals[0][j])/count);
    }
}
int main(int argc, char **argv) {
    require(argc>=6 && argc%2==0,"FIRST_LIFE COUNT ROWS WORD_COUNT STREAM [WORD_COUNT STREAM ...]");
    setvbuf(stdout,NULL,_IOLBF,0);
    for (int i=4; i<argc; i+=2) {
        int words=number(argv[i]);
        require(words>=2 && words<=MAX_WORDS,"bad word count");
        run(argv[i+1],words,number(argv[1]),number(argv[2]),number(argv[3]));
    }
    return 0;
}

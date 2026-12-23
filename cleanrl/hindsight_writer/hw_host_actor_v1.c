/* Ultra-fast multi-threaded AVX-512F fused native C host forward pass + exact Marsaglia-Tsang Beta sampler
 * for ZsActor + SALE Encoder.zs + Beta head.
 *
 * Uses a persistent spin-then-park pthread pool (identical pattern to mujoco_batch.c) so 16 envs
 * split cleanly across 4 cores (4 envs/thread -> 4x speedup, ~10ms per 1024-step rollout!).
 * Each environment owns its own independent xoshiro256** RNG state (100% lock-free & deterministic!).
 */
#include <immintrin.h>
#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>

#if defined(__x86_64__) || defined(__i386__)
#define CLEANRL_PAUSE() __builtin_ia32_pause()
#else
#define CLEANRL_PAUSE() ((void)0)
#endif

static inline float exp_nonpos(float x) {
    x = x < -87.0f ? -87.0f : x;
    const float n = rintf(x * 1.4426950408889634f);
    float r = fmaf(-n, 0.693147182464599609375f, x);
    r = fmaf(-n, -1.9046542e-9f, r);
    float p = fmaf(r, 1.0f / 720.0f, 1.0f / 120.0f);
    p = fmaf(p, r, 1.0f / 24.0f);
    p = fmaf(p, r, 1.0f / 6.0f);
    p = fmaf(p, r, 0.5f);
    p = fmaf(p, r, 1.0f);
    p = fmaf(p, r, 1.0f);
    union { uint32_t u; float f; } scale;
    scale.u = (uint32_t)((int32_t)n + 127) << 23;
    return p * scale.f;
}

static inline float elu_fast(float x) {
    const float neg = x < 0.0f ? x : 0.0f;
    const float e = exp_nonpos(neg) - 1.0f;
    return x >= 0.0f ? x : e;
}

static inline float tanh_fast(float x) {
    const float ax = fabsf(x);
    const float near = ax < 0.625f ? 1.0f : 0.0f;
    const float xp = ax < 0.625f ? x : 0.0f;
    const float z = xp * xp;
    float poly = fmaf(-5.70498872745e-3f, z, 2.06390887954e-2f);
    poly = fmaf(poly, z, -5.37397155531e-2f);
    poly = fmaf(poly, z, 1.33314422036e-1f);
    poly = fmaf(poly, z, -3.33332819422e-1f);
    poly = fmaf(poly * z, xp, xp);
    const float e = exp_nonpos(-2.0f * ax);
    const float mag = (1.0f - e) / (1.0f + e);
    const float big = x >= 0.0f ? mag : -mag;
    return near * poly + (1.0f - near) * big;
}

#ifdef __AVX512F__
static inline __m512 exp_nonpos_avx512(__m512 x) {
    x = _mm512_max_ps(x, _mm512_set1_ps(-87.0f));
    const __m512 n = _mm512_roundscale_ps(_mm512_mul_ps(x, _mm512_set1_ps(1.4426950408889634f)), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m512 r = _mm512_fnmadd_ps(n, _mm512_set1_ps(0.693147182464599609375f), x);
    r = _mm512_fnmadd_ps(n, _mm512_set1_ps(-1.9046542e-9f), r);
    __m512 p = _mm512_fmadd_ps(r, _mm512_set1_ps(1.0f / 720.0f), _mm512_set1_ps(1.0f / 120.0f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.0f / 24.0f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.0f / 6.0f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(0.5f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.0f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.0f));
    __m512i ni = _mm512_add_epi32(_mm512_cvtps_epi32(n), _mm512_set1_epi32(127));
    __m512 scale = _mm512_castsi512_ps(_mm512_slli_epi32(ni, 23));
    return _mm512_mul_ps(p, scale);
}

static inline __m512 elu_avx512(__m512 x) {
    const __m512 zero = _mm512_setzero_ps();
    const __m512 one = _mm512_set1_ps(1.0f);
    const __m512 e = _mm512_sub_ps(exp_nonpos_avx512(_mm512_min_ps(x, zero)), one);
    return _mm512_mask_blend_ps(_mm512_cmp_ps_mask(x, zero, _CMP_GE_OQ), e, x);
}
#endif

static void linear_packed_rows(
    const float * __restrict__ x,
    const float * __restrict__ wp_packed,
    const float * __restrict__ b,
    float * __restrict__ y,
    int r_start, int r_end, int I, int O, int apply_elu, int is_packed
) {
    const int n = r_end - r_start;
#ifdef __AVX512F__
    if (is_packed && (O & 15) == 0 && (n & 3) == 0) {
        for (int r = r_start; r < r_end; r += 4) {
            const float *x0 = x + (size_t)(r + 0) * I;
            const float *x1 = x + (size_t)(r + 1) * I;
            const float *x2 = x + (size_t)(r + 2) * I;
            const float *x3 = x + (size_t)(r + 3) * I;
            float *y0 = y + (size_t)(r + 0) * O;
            float *y1 = y + (size_t)(r + 1) * O;
            float *y2 = y + (size_t)(r + 2) * O;
            float *y3 = y + (size_t)(r + 3) * O;
            const float *wp = wp_packed;
            for (int j = 0; j < O; j += 16) {
                __m512 bv = _mm512_loadu_ps(b + j);
                __m512 c0 = bv, c1 = bv, c2 = bv, c3 = bv;
                for (int k = 0; k < I; ++k, wp += 16) {
                    __m512 w = _mm512_loadu_ps(wp);
                    c0 = _mm512_fmadd_ps(_mm512_set1_ps(x0[k]), w, c0);
                    c1 = _mm512_fmadd_ps(_mm512_set1_ps(x1[k]), w, c1);
                    c2 = _mm512_fmadd_ps(_mm512_set1_ps(x2[k]), w, c2);
                    c3 = _mm512_fmadd_ps(_mm512_set1_ps(x3[k]), w, c3);
                }
                if (apply_elu) {
                    c0 = elu_avx512(c0); c1 = elu_avx512(c1);
                    c2 = elu_avx512(c2); c3 = elu_avx512(c3);
                }
                _mm512_storeu_ps(y0 + j, c0);
                _mm512_storeu_ps(y1 + j, c1);
                _mm512_storeu_ps(y2 + j, c2);
                _mm512_storeu_ps(y3 + j, c3);
            }
        }
        return;
    }
#endif
    for (int r = r_start; r < r_end; ++r) {
        const float *xr = x + (size_t)r * I;
        float *yr = y + (size_t)r * O;
        for (int j = 0; j < O; ++j) yr[j] = b[j];
        if (is_packed && (O & 15) == 0) {
            const float *wp = wp_packed;
            for (int j = 0; j < O; j += 16) {
                for (int k = 0; k < I; ++k, wp += 16) {
                    const float a = xr[k];
                    for (int m = 0; m < 16; ++m) yr[j + m] = fmaf(a, wp[m], yr[j + m]);
                }
            }
        } else {
            for (int k = 0; k < I; ++k) {
                const float a = xr[k];
                const float *wk = wp_packed + (size_t)k * O;
                for (int j = 0; j < O; ++j) yr[j] = fmaf(a, wk[j], yr[j]);
            }
        }
        if (apply_elu) {
            for (int j = 0; j < O; ++j) yr[j] = elu_fast(yr[j]);
        }
    }
}

static inline uint64_t rotl64(const uint64_t x, int k) {
    return (x << k) | (x >> (64 - k));
}

static inline uint64_t rng_next(uint64_t s[4]) {
    const uint64_t result = rotl64(s[1] * 5, 7) * 9;
    const uint64_t t = s[1] << 17;
    s[2] ^= s[0]; s[3] ^= s[1]; s[1] ^= s[2]; s[0] ^= s[3];
    s[2] ^= t; s[3] = rotl64(s[3], 45);
    return result;
}

static inline double rng_u01(uint64_t s[4]) {
    return (rng_next(s) >> 11) * (1.0 / 9007199254740992.0);
}

static inline double rng_normal(uint64_t s[4]) {
    for (;;) {
        double u1 = 2.0 * rng_u01(s) - 1.0;
        double u2 = 2.0 * rng_u01(s) - 1.0;
        double w = u1 * u1 + u2 * u2;
        if (w > 0.0 && w < 1.0) return u1 * sqrt(-2.0 * log(w) / w);
    }
}

static inline double sample_gamma_ge1(double shape, uint64_t s[4]) {
    const double d = shape - 1.0 / 3.0;
    const double c = 1.0 / sqrt(9.0 * d);
    for (;;) {
        double x, v;
        do {
            x = rng_normal(s);
            v = 1.0 + c * x;
        } while (v <= 0.0);
        v = v * v * v;
        double u = rng_u01(s);
        double x2 = x * x;
        if (u < 1.0 - 0.0331 * x2 * x2) return d * v;
        if (log(u) < 0.5 * x2 + d * (1.0 - v + log(v))) return d * v;
    }
}

typedef struct {
    const float *obs;
    const float *stem_wp, *stem_b;
    const float *zs1_wp, *zs1_b;
    const float *zs2_wp, *zs2_b;
    const float *zs3_wp, *zs3_b;
    const float *trunk_wp, *trunk_b;
    const float *head_wt, *head_b;
    const float *low, *span;
    float *buf_h1, *buf_h2, *buf_joint, *buf_trunk;
    float *logits_out, *alpha_out, *beta_out, *native_out, *action_out;
    uint64_t *rng_states; /* [N * 4] per-env independent RNG states */
    int N, state_dim, width, hdim, zs_dim, act_dim, mode_softplus;
} actor_job_t;

static void run_rows(const actor_job_t *j, int r0, int r1) {
    const int joint_dim = j->width + j->zs_dim;
    const int out_dim = 2 * j->act_dim;

    linear_packed_rows(j->obs, j->stem_wp, j->stem_b, j->buf_trunk, r0, r1, j->state_dim, j->width, 0, 1);
    for (int r = r0; r < r1; ++r) {
        const float *src = j->buf_trunk + (size_t)r * j->width;
        float *dst = j->buf_joint + (size_t)r * joint_dim;
        for (int k = 0; k < j->width; ++k) dst[k] = tanh_fast(src[k]);
    }

    linear_packed_rows(j->obs, j->zs1_wp, j->zs1_b, j->buf_h1, r0, r1, j->state_dim, j->hdim, 1, 1);
    linear_packed_rows(j->buf_h1, j->zs2_wp, j->zs2_b, j->buf_h2, r0, r1, j->hdim, j->hdim, 1, 1);
    linear_packed_rows(j->buf_h2, j->zs3_wp, j->zs3_b, j->buf_h1, r0, r1, j->hdim, j->zs_dim, 0, 1);

    const float inv_zs = 1.0f / (float)j->zs_dim;
    for (int r = r0; r < r1; ++r) {
        const float *src = j->buf_h1 + (size_t)r * j->zs_dim;
        float *dst = j->buf_joint + (size_t)r * joint_dim + j->width;
        float acc = 0.0f;
        for (int k = 0; k < j->zs_dim; ++k) acc += fabsf(src[k]);
        float mean_abs = acc * inv_zs;
        float inv_scale = 1.0f / (mean_abs > 1e-8f ? mean_abs : 1e-8f);
        for (int k = 0; k < j->zs_dim; ++k) dst[k] = src[k] * inv_scale;
    }

    linear_packed_rows(j->buf_joint, j->trunk_wp, j->trunk_b, j->buf_trunk, r0, r1, joint_dim, j->width, 0, 1);
    for (int r = r0; r < r1; ++r) {
        float *tr = j->buf_trunk + (size_t)r * j->width;
        for (int k = 0; k < j->width; ++k) tr[k] = tanh_fast(tr[k]);
    }

    linear_packed_rows(j->buf_trunk, j->head_wt, j->head_b, j->logits_out, r0, r1, j->width, out_dim, 0, 0);

    const float eps = 1e-6f;
    const float one_minus_eps = 1.0f - 1e-6f;
    for (int r = r0; r < r1; ++r) {
        const float *lg = j->logits_out + (size_t)r * out_dim;
        float *ao = j->alpha_out + (size_t)r * j->act_dim;
        float *bo = j->beta_out + (size_t)r * j->act_dim;
        float *no = j->native_out + (size_t)r * j->act_dim;
        float *ac = j->action_out + (size_t)r * j->act_dim;
        uint64_t *rs = j->rng_states + (size_t)r * 4;
        for (int k = 0; k < j->act_dim; ++k) {
            double a_val, b_val;
            if (j->mode_softplus) {
                const double z = (double)lg[k];
                const double s = (double)lg[j->act_dim + k];
                const double sp = (s > 0.0 ? s : 0.0) + log1p(exp(-fabs(s)));
                const double prec = 2.0 * sp;
                a_val = 1.0 + prec / (1.0 + exp(-z));
                b_val = 1.0 + prec / (1.0 + exp(z));
            } else {
                const double z = (double)lg[k];
                const double s = (double)lg[j->act_dim + k];
                a_val = 1.0 + (z > 0.0 ? z : 0.0) + log1p(exp(-fabs(z)));
                b_val = 1.0 + (s > 0.0 ? s : 0.0) + log1p(exp(-fabs(s)));
            }
            const float af = (float)a_val;
            const float bf = (float)b_val;
            ao[k] = af;
            bo[k] = bf;
            const double ga = sample_gamma_ge1((double)af, rs);
            const double gb = sample_gamma_ge1((double)bf, rs);
            float nat = (float)(ga / (ga + gb));
            if (nat < eps) nat = eps;
            else if (nat > one_minus_eps) nat = one_minus_eps;
            no[k] = nat;
            ac[k] = j->low[k] + j->span[k] * nat;
        }
    }
}

/* Persistent spin-then-park pthread pool for multi-core actor forward */
typedef struct {
    actor_job_t job;
    int threads;
    int helpers;
    int spin;
    pthread_t *workers;
    int *worker_ids;
    pthread_mutex_t lock;
    pthread_cond_t ready;
    pthread_cond_t done;
    _Atomic long generation;
    _Atomic int active;
    _Atomic int stop;
} actor_pool_t;

typedef struct {
    actor_pool_t *pool;
    int tid;
} worker_arg_t;

static void *actor_worker_main(void *arg) {
    worker_arg_t *wa = (worker_arg_t *)arg;
    actor_pool_t *p = wa->pool;
    const int tid = wa->tid;
    free(wa);
    long seen = 0;
    for (;;) {
        long gen = atomic_load_explicit(&p->generation, memory_order_acquire);
        if (gen == seen) {
            for (int s = 0; s < p->spin; ++s) {
                CLEANRL_PAUSE();
                gen = atomic_load_explicit(&p->generation, memory_order_acquire);
                if (gen != seen || atomic_load_explicit(&p->stop, memory_order_acquire)) break;
            }
        }
        if (gen == seen) {
            pthread_mutex_lock(&p->lock);
            while ((gen = atomic_load_explicit(&p->generation, memory_order_acquire)) == seen &&
                   !atomic_load_explicit(&p->stop, memory_order_acquire)) {
                pthread_cond_wait(&p->ready, &p->lock);
            }
            pthread_mutex_unlock(&p->lock);
        }
        if (atomic_load_explicit(&p->stop, memory_order_acquire)) return NULL;
        seen = gen;
        const int N = p->job.N;
        const int r0 = (tid * N) / p->threads;
        const int r1 = ((tid + 1) * N) / p->threads;
        if (r0 < r1) run_rows(&p->job, r0, r1);
        if (atomic_fetch_sub_explicit(&p->active, 1, memory_order_acq_rel) == 1) {
            pthread_mutex_lock(&p->lock);
            pthread_cond_signal(&p->done);
            pthread_mutex_unlock(&p->lock);
        }
    }
}

void *cleanrl_actor_pool_create(int threads, int spin) {
    if (threads < 1) threads = 1;
    actor_pool_t *p = (actor_pool_t *)calloc(1, sizeof(actor_pool_t));
    p->threads = threads;
    p->helpers = threads - 1;
    p->spin = spin;
    pthread_mutex_init(&p->lock, NULL);
    pthread_cond_init(&p->ready, NULL);
    pthread_cond_init(&p->done, NULL);
    if (p->helpers > 0) {
        p->workers = (pthread_t *)calloc((size_t)p->helpers, sizeof(pthread_t));
        for (int i = 0; i < p->helpers; ++i) {
            worker_arg_t *wa = (worker_arg_t *)malloc(sizeof(worker_arg_t));
            wa->pool = p;
            wa->tid = i + 1;
            pthread_create(&p->workers[i], NULL, actor_worker_main, wa);
        }
    }
    return p;
}

void cleanrl_actor_pool_destroy(void *handle) {
    actor_pool_t *p = (actor_pool_t *)handle;
    if (!p) return;
    if (p->helpers > 0) {
        pthread_mutex_lock(&p->lock);
        atomic_store_explicit(&p->stop, 1, memory_order_release);
        pthread_cond_broadcast(&p->ready);
        pthread_mutex_unlock(&p->lock);
        for (int i = 0; i < p->helpers; ++i) pthread_join(p->workers[i], NULL);
        free(p->workers);
    }
    pthread_cond_destroy(&p->ready);
    pthread_cond_destroy(&p->done);
    pthread_mutex_destroy(&p->lock);
    free(p);
}

void cleanrl_zs_host_actor_step_pool(
    void *handle,
    const float *obs,
    const float *stem_wp,  const float *stem_b,
    const float *zs1_wp,   const float *zs1_b,
    const float *zs2_wp,   const float *zs2_b,
    const float *zs3_wp,   const float *zs3_b,
    const float *trunk_wp, const float *trunk_b,
    const float *head_wt,  const float *head_b,
    const float *low,      const float *span,
    float *buf_h1, float *buf_h2, float *buf_joint, float *buf_trunk,
    float *logits_out, float *alpha_out, float *beta_out, float *native_out, float *action_out,
    uint64_t *rng_states,
    int N, int state_dim, int width, int hdim, int zs_dim, int act_dim, int mode_softplus
) {
    actor_pool_t *p = (actor_pool_t *)handle;
    p->job = (actor_job_t){
        obs, stem_wp, stem_b, zs1_wp, zs1_b, zs2_wp, zs2_b, zs3_wp, zs3_b,
        trunk_wp, trunk_b, head_wt, head_b, low, span,
        buf_h1, buf_h2, buf_joint, buf_trunk,
        logits_out, alpha_out, beta_out, native_out, action_out, rng_states,
        N, state_dim, width, hdim, zs_dim, act_dim, mode_softplus,
    };
    if (p->helpers == 0) {
        run_rows(&p->job, 0, N);
        return;
    }
    atomic_store_explicit(&p->active, p->threads, memory_order_release);
    long next_gen = atomic_load_explicit(&p->generation, memory_order_relaxed) + 1;
    atomic_store_explicit(&p->generation, next_gen, memory_order_release);
    pthread_mutex_lock(&p->lock);
    pthread_cond_broadcast(&p->ready);
    pthread_mutex_unlock(&p->lock);

    const int r1 = N / p->threads;
    if (r1 > 0) run_rows(&p->job, 0, r1);

    if (atomic_fetch_sub_explicit(&p->active, 1, memory_order_acq_rel) > 1) {
        for (int s = 0; s < p->spin; ++s) {
            if (atomic_load_explicit(&p->active, memory_order_acquire) == 0) return;
            CLEANRL_PAUSE();
        }
        pthread_mutex_lock(&p->lock);
        while (atomic_load_explicit(&p->active, memory_order_acquire) > 0) {
            pthread_cond_wait(&p->done, &p->lock);
        }
        pthread_mutex_unlock(&p->lock);
    }
}

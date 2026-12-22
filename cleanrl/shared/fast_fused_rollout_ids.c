/* Ultra-fast 16-core zero-Python fused rollout engine for Q-SALE HalfCheetah-v4.
 * Executes ALL num_steps (e.g. 1024) of:
 *   1. AVX-512 ZsActor + SALE Encoder.zs + exact Marsaglia-Tsang Beta sampler
 *   2. Exact MuJoCo mj_step x frame_skip + mj_rnePostConstraint + HalfCheetah-v4 reward & autoreset
 *   3. Exact FP64 PooledObsNorm (Chan merge, matching TrackingObsNorm) + VectorRewardNorm
 *   4. Direct write into RolloutTransfer pinned float32 staging buffers
 * in ONE C call using 16 persistent spin-barrier pthreads (1 Zen 5 core per env, ~50ns barrier!).
 *
 * Indexed variant (copy of fast_fused_rollout.c): the actor adds qsd_opt_v3's odd IndexHead,
 *   logits += sum_k out(0.5*(relu(x(joint)+z(z)) + relu(x(joint)-z(z))))[j*K+k] * z_k,
 * with a per-env behavior index z drawn uniform on the sqrt(K-1) sphere in {sum z = 0} at
 * create and at each reset of that env. z has its own per-env xoshiro stream (z_seed), so the
 * act/env streams are byte-identical to the original engine; with out.weight == 0 so is the rollout.
 *
 * IDS variant (copy of fast_fused_rollout_indexed.c): per-env explore flag (Python-owned uint8).
 *   explore env: indexed law with its z, stochastic Beta draw (exactly the indexed engine);
 *   exploit env: z = 0 (index head skipped, its output is exactly 0), deterministic Beta mean,
 *                act_rngs untouched.
 * Flags are reassigned only at an env's reset (phase 2, thread 0, env order) towards n_explore:
 *   explore[e] = (#other envs exploring) < n_explore. z is still redrawn at every reset.
 */
#include <immintrin.h>
#include <math.h>
#include <mujoco/mujoco.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#if defined(__x86_64__) || defined(__i386__)
#define FUSED_PAUSE() __builtin_ia32_pause()
#else
#define FUSED_PAUSE() ((void)0)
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

static inline void linear_1row_packed(
    const float * __restrict__ x,
    const float * __restrict__ wp,
    const float * __restrict__ b,
    float * __restrict__ y,
    int I, int O, int apply_elu
) {
#ifdef __AVX512F__
    if ((O & 15) == 0) {
        const float *w = wp;
        for (int j = 0; j < O; j += 16) {
            __m512 c = _mm512_loadu_ps(b + j);
            for (int k = 0; k < I; ++k, w += 16) {
                c = _mm512_fmadd_ps(_mm512_set1_ps(x[k]), _mm512_loadu_ps(w), c);
            }
            if (apply_elu) c = elu_avx512(c);
            _mm512_storeu_ps(y + j, c);
        }
        return;
    }
#endif
    for (int j = 0; j < O; ++j) {
        float acc = b[j];
        const float *w = wp + (size_t)j * I;
        for (int k = 0; k < I; ++k) acc = fmaf(x[k], w[k], acc);
        if (apply_elu && acc < 0.0f) acc = exp_nonpos(acc) - 1.0f;
        y[j] = acc;
    }
}

/* xoshiro256** per-env RNG */
typedef struct { uint64_t s[4]; } rng_t;
static inline uint64_t rotl64(uint64_t x, int k) { return (x << k) | (x >> (64 - k)); }
static inline uint64_t rng_next(rng_t *r) {
    const uint64_t res = rotl64(r->s[1] * 5, 7) * 9;
    const uint64_t t = r->s[1] << 17;
    r->s[2] ^= r->s[0]; r->s[3] ^= r->s[1]; r->s[1] ^= r->s[2]; r->s[0] ^= r->s[3];
    r->s[2] ^= t; r->s[3] = rotl64(r->s[3], 45);
    return res;
}
static inline double rng_u01(rng_t *r) {
    return ((rng_next(r) >> 11) + 0.5) * (1.0 / 9007199254740992.0);
}
static inline double rng_norm(rng_t *r) {
    double u1 = rng_u01(r), u2 = rng_u01(r);
    return sqrt(-2.0 * log(u1)) * cos(6.28318530717958647692 * u2);
}
static inline double rng_gamma(rng_t *r, double shape) {
    if (shape < 1.0) {
        double g = rng_gamma(r, shape + 1.0);
        return g * pow(rng_u01(r), 1.0 / shape);
    }
    double d = shape - 1.0 / 3.0;
    double c = 1.0 / sqrt(9.0 * d);
    for (;;) {
        double x, v;
        do { x = rng_norm(r); v = 1.0 + c * x; } while (v <= 0.0);
        v = v * v * v;
        double u = rng_u01(r);
        double x2 = x * x;
        if (u < 1.0 - 0.0331 * x2 * x2) return d * v;
        if (log(u) < 0.5 * x2 + d * (1.0 - v + log(v))) return d * v;
    }
}

typedef struct {
    int num_envs, obs_dim, act_dim, zs_dim, actor_w, beta_head_mode, frame_skip, horizon;
    double dt, forward_weight, cost_weight, reset_noise_scale;
    double gamma, obs_eps, obs_clip, rew_eps, rew_clip;

    const mjModel **models;
    mjData **data;
    const double *init_qpos;  /* [nq] */
    const double *init_qvel;  /* [nv] */
    int nq, nv;

    /* Policy weights (packed [O/16, I, 16] for O%16==0, raw [O, I] for head) */
    float *zs1_w, *zs1_b, *zs2_w, *zs2_b, *zs3_w, *zs3_b;
    float *st_w, *st_b, *tr_w, *tr_b, *hd_w, *hd_b;
    float *act_low, *act_high;

    /* Index head: K = index dim, IW = index width. x [IW, W+Z] + bias, z [IW, K], out [2D*K, IW]
     * (packed like the others when O%16==0); idx_zero_b is a shared zero bias of max(IW, 2D*K). */
    int heads, index_w;
    float *ix_w, *ix_b, *iz_w, *io_w, *idx_zero_b;
    float *cur_z;           /* [num_envs, K] current behavior index (owned by Python, updated in place!) */
    float *out_z;           /* [num_steps, num_envs, K] z used per action (0 for exploit), or NULL */
    uint8_t *explore;       /* [num_envs] explore flags (owned by Python, updated in place!) */
    int n_explore;          /* target explore count for the active run */
    uint8_t *out_explore;   /* [num_steps, num_envs] flag used per action, or NULL */

    /* Normalizer state (owned by Python numpy arrays -> updated in place!) */
    double *obs_means;      /* [num_envs, obs_dim] */
    double *obs_vars;       /* [num_envs, obs_dim] */
    double *obs_counts;     /* [num_envs] */
    float  *obs_raw;        /* [num_envs, obs_dim] */
    float  *cur_norm_obs;   /* [num_envs, obs_dim] */

    double *rew_returns;    /* [num_envs] */
    double *rew_means;      /* [num_envs] */
    double *rew_vars;       /* [num_envs] */
    double *rew_counts;     /* [num_envs] */

    /* Episode tracking (updated in place!) */
    float *ep_returns;      /* [num_envs] */
    int32_t *ep_lengths;    /* [num_envs] */
    int32_t *elapsed_steps; /* [num_envs] */
    uint8_t *suppress;      /* [num_envs] */

    /* Per-step scratch between phases (16 envs!) */
    double *step_raw_next;  /* [num_envs, obs_dim] */
    double *step_raw_trans; /* [num_envs, obs_dim] */
    uint8_t *step_trunc;    /* [num_envs] */
    double *step_raw_rew;   /* [num_envs] */

    /* Completed episode log for the current rollout */
    int32_t *log_step;      /* [max_ep_logs] */
    int32_t *log_env;
    float   *log_ret;
    int32_t *log_len;
    uint8_t *log_explore;
    int32_t  max_ep_logs;
    int32_t  num_ep_logs;

    /* Pinned RolloutTransfer target buffers for the active run_rollout call */
    int num_steps;
    float *out_rew, *out_term, *out_trunc, *out_trans_obs;
    float *out_obs, *out_native, *out_alpha, *out_beta;
    float *out_raw_obs, *out_raw_next, *out_raw_rew;

    /* Per-env RNGs (independent for policy and env resets) */
    rng_t *act_rngs;
    rng_t *env_rngs;
    rng_t *z_rngs;          /* index draws only */

    /* Persistent 16-thread pool with spin-barrier */
    int n_threads;
    pthread_t *threads;
    pthread_mutex_t lock;
    pthread_cond_t ready, done;
    _Atomic long job_gen;
    _Atomic int active_workers;
    _Atomic int stop;
    /* Lightweight spin barrier inside run_rollout (2 barriers per step, ~50ns each!) */
    _Atomic int bar_count[2];
    _Atomic int bar_sense[2];
} fused_rollout_t;

static inline void spin_barrier(fused_rollout_t *f, int slot, int *local_sense) {
    int s = !(*local_sense);
    *local_sense = s;
    if (atomic_fetch_add_explicit(&f->bar_count[slot], 1, memory_order_acq_rel) == f->n_threads - 1) {
        atomic_store_explicit(&f->bar_count[slot], 0, memory_order_relaxed);
        atomic_store_explicit(&f->bar_sense[slot], s, memory_order_release);
    } else {
        while (atomic_load_explicit(&f->bar_sense[slot], memory_order_acquire) != s) {
            FUSED_PAUSE();
        }
    }
}

/* Scratch bounds for the fixed-size stack arrays below; checked at create. */
#define FUSED_MAX_Z 256
#define FUSED_MAX_JOINT 320
#define FUSED_MAX_W 64
#define FUSED_MAX_D 8
#define FUSED_MAX_IW 256
#define FUSED_MAX_K 64
#define FUSED_MAX_IROWS 512 /* 2D*K */
#define FUSED_MAX_ENVS 64   /* b_idx[64] in phase 2 */

/* z uniform on the sqrt(K-1) sphere in {sum z = 0}: centred iid normals, rescaled (FP64). */
static void draw_index(fused_rollout_t *f, int e) {
    const int K = f->heads;
    rng_t *rng = &f->z_rngs[e];
    double u[FUSED_MAX_K], mean = 0.0, sq = 0.0;
    for (int k = 0; k < K; ++k) { u[k] = rng_norm(rng); mean += u[k]; }
    mean /= (double)K;
    for (int k = 0; k < K; ++k) { u[k] -= mean; sq += u[k] * u[k]; }
    const double scale = sqrt((double)(K - 1) / sq);
    float *z = f->cur_z + (size_t)e * K;
    for (int k = 0; k < K; ++k) z[k] = (float)(u[k] * scale);
}

static inline void act_one_env(
    fused_rollout_t *f, int e, const float *obs_in,
    float *native_out, float *action_out, float *alpha_out, float *beta_out
) {
    const int S = f->obs_dim, D = f->act_dim, Z = f->zs_dim, W = f->actor_w;
    const int K = f->heads, IW = f->index_w, R = 2 * D * K;
    float z1[256], z2[256], zs[256], joint[320], h2[64], logits[16];
    float ih[FUSED_MAX_IW], iu[FUSED_MAX_IW], irows[FUSED_MAX_IROWS];

    linear_1row_packed(obs_in, f->zs1_w, f->zs1_b, z1, S, Z, 1);
    linear_1row_packed(z1, f->zs2_w, f->zs2_b, z2, Z, Z, 1);
    linear_1row_packed(z2, f->zs3_w, f->zs3_b, zs, Z, Z, 0);
    float sum_abs = 0.0f;
    for (int j = 0; j < Z; ++j) sum_abs += fabsf(zs[j]);
    float inv = 1.0f / fmaxf(sum_abs * (1.0f / (float)Z), 1e-8f);
    for (int j = 0; j < Z; ++j) joint[W + j] = zs[j] * inv;

    linear_1row_packed(obs_in, f->st_w, f->st_b, joint, S, W, 0);
    for (int j = 0; j < W; ++j) joint[j] = tanh_fast(joint[j]);

    linear_1row_packed(joint, f->tr_w, f->tr_b, h2, W + Z, W, 0);
    for (int j = 0; j < W; ++j) h2[j] = tanh_fast(h2[j]);

    linear_1row_packed(h2, f->hd_w, f->hd_b, logits, W, 2 * D, 0);

    const int explore = f->explore[e];
    if (explore) {
    /* IndexHead on the same joint: even part in u = z(z), then contract out(even) with z. */
    const float *zi = f->cur_z + (size_t)e * K;
    linear_1row_packed(joint, f->ix_w, f->ix_b, ih, W + Z, IW, 0);
    linear_1row_packed(zi, f->iz_w, f->idx_zero_b, iu, K, IW, 0);
    for (int j = 0; j < IW; ++j) {
        const float a = ih[j] + iu[j], b = ih[j] - iu[j];
        ih[j] = 0.5f * ((a > 0.0f ? a : 0.0f) + (b > 0.0f ? b : 0.0f));
    }
    linear_1row_packed(ih, f->io_w, f->idx_zero_b, irows, IW, R, 0);
    for (int j = 0; j < 2 * D; ++j) {
        const float *r = irows + (size_t)j * K;
        float acc = 0.0f;
        for (int k = 0; k < K; ++k) acc = fmaf(r[k], zi[k], acc);
        logits[j] += acc;
    }
    }

    rng_t *rng = &f->act_rngs[e];
    for (int d = 0; d < D; ++d) {
        const double z = (double)logits[d];
        const double s = (double)logits[D + d];
        double a_val, b_val;
        if (f->beta_head_mode == 1) {
            /* mode_softplus (exact match to mode_beta_concentrations(precision_map="softplus")) */
            const double sp = (s > 0.0 ? s : 0.0) + log1p(exp(-fabs(s)));
            const double prec = 2.0 * sp;
            a_val = 1.0 + prec / (1.0 + exp(-z));
            b_val = 1.0 + prec / (1.0 + exp(z));
        } else {
            /* softplus alpha/beta >= 1 */
            a_val = 1.0 + (z > 0.0 ? z : 0.0) + log1p(exp(-fabs(z)));
            b_val = 1.0 + (s > 0.0 ? s : 0.0) + log1p(exp(-fabs(s)));
        }
        const float af = (float)a_val;
        const float bf = (float)b_val;
        alpha_out[d] = af;
        beta_out[d] = bf;
        double u;
        if (explore) {
            double ga = rng_gamma(rng, (double)af);
            double gb = rng_gamma(rng, (double)bf);
            u = ga / (ga + gb);
        } else {
            u = (double)af / ((double)af + (double)bf); /* mean of the recorded law */
        }
        if (u < 1e-6) u = 1e-6; else if (u > 1.0 - 1e-6) u = 1.0 - 1e-6;
        float nf = (float)u;
        native_out[d] = nf;
        float lo = f->act_low[d], hi = f->act_high[d];
        float act = lo + nf * (hi - lo);
        if (act < lo) act = lo; else if (act > hi) act = hi;
        action_out[d] = act;
    }
}

static inline void step_one_env_cheetah(fused_rollout_t *f, int e, const float *action_f32) {
    const mjModel *m = f->models[e];
    mjData *d = f->data[e];
    const int nu = f->act_dim, nq = f->nq, nv = f->nv;
    double x_before = d->qpos[0];
    double ctrl_sq = 0.0;
    for (int j = 0; j < nu; ++j) {
        float af = action_f32[j];
        if (af < -1.0f) af = -1.0f; else if (af > 1.0f) af = 1.0f;
        d->ctrl[j] = (double)af;
        ctrl_sq += (double)(af * af);
    }
    for (int k = 0; k < f->frame_skip; ++k) {
        mj_step(m, d);
    }
    mj_rnePostConstraint(m, d);
    double x_after = d->qpos[0];
    double rew = f->forward_weight * ((x_after - x_before) / f->dt) - f->cost_weight * ctrl_sq;
    f->step_raw_rew[e] = rew;

    /* Build raw_transition observation: [qpos[1..nq-1], qvel[0..nv-1]] */
    double *trans = f->step_raw_trans + (size_t)e * f->obs_dim;
    const int pos_w = nq - 1;
    memcpy(trans, d->qpos + 1, (size_t)pos_w * sizeof(double));
    memcpy(trans + pos_w, d->qvel, (size_t)nv * sizeof(double));

    f->ep_returns[e] += (float)rew;
    f->ep_lengths[e] += 1;
    f->elapsed_steps[e] += 1;
    int trunc = (f->elapsed_steps[e] >= f->horizon) ? 1 : 0;
    f->step_trunc[e] = (uint8_t)trunc;

    double *next = f->step_raw_next + (size_t)e * f->obs_dim;
    if (!trunc) {
        memcpy(next, trans, (size_t)f->obs_dim * sizeof(double));
    } else {
        /* Reset HalfCheetah-v4 with exact Gymnasium noise distribution */
        mj_resetData(m, d);
        rng_t *rng = &f->env_rngs[e];
        const double ns = f->reset_noise_scale;
        for (int j = 0; j < nq; ++j) {
            d->qpos[j] = f->init_qpos[j] + (2.0 * rng_u01(rng) - 1.0) * ns;
        }
        for (int j = 0; j < nv; ++j) {
            d->qvel[j] = f->init_qvel[j] + rng_norm(rng) * ns;
        }
        mj_forward(m, d);
        draw_index(f, e); /* the new episode's first action uses a fresh index */
        memcpy(next, d->qpos + 1, (size_t)pos_w * sizeof(double));
        memcpy(next + pos_w, d->qvel, (size_t)nv * sizeof(double));
    }
}

static inline void pooled_obs_update(
    fused_rollout_t *f, const double *batch, const int *indices, int k, float *out_norm_all, int update_raw
) {
    const int S = f->obs_dim;
    const int E = f->num_envs;
    double *mean = f->obs_means; /* row 0 holds shared mean */
    double *var = f->obs_vars;   /* row 0 holds shared var */
    double count = f->obs_counts[0];
    double total = count + (double)k;
    double inv_k = 1.0 / (double)k;

    for (int j = 0; j < S; ++j) {
        double sum = 0.0;
        for (int i = 0; i < k; ++i) {
            int e = indices ? indices[i] : i;
            sum += batch[(size_t)e * S + j];
        }
        double bm = sum * inv_k;
        double m2 = 0.0;
        for (int i = 0; i < k; ++i) {
            int e = indices ? indices[i] : i;
            double diff = batch[(size_t)e * S + j] - bm;
            m2 += diff * diff;
        }
        double delta = bm - mean[j];
        double nm = mean[j] + delta * ((double)k / total);
        double nv = (var[j] * count + m2 + delta * delta * (count * (double)k / total)) / total;
        mean[j] = nm;
        var[j] = nv;
        double inv_std = 1.0 / sqrt(nv + f->obs_eps);
        for (int i = 0; i < k; ++i) {
            int e = indices ? indices[i] : i;
            double v = batch[(size_t)e * S + j];
            double z = (v - nm) * inv_std;
            if (z < -f->obs_clip) z = -f->obs_clip;
            else if (z > f->obs_clip) z = f->obs_clip;
            out_norm_all[(size_t)e * S + j] = (float)z;
            if (update_raw) f->obs_raw[(size_t)e * S + j] = (float)v;
        }
    }
    /* Replicate shared stats to rows 1..E-1 at end of rollout (keep row 0 authoritative during loop!) */
    f->obs_counts[0] = total;
}

static void worker_run_rollout(fused_rollout_t *f, int tid) {
    const int E = f->num_envs;
    const int S = f->obs_dim;
    const int D = f->act_dim;
    const int T = f->num_steps;
    int sense0 = atomic_load_explicit(&f->bar_sense[0], memory_order_relaxed);
    int sense1 = atomic_load_explicit(&f->bar_sense[1], memory_order_relaxed);

    for (int step = 0; step < T; ++step) {
        /* Phase 1 (100% parallel across 16 Zen 5 cores!): actor + MuJoCo physics + reward norm */
        for (int e = tid; e < E; e += f->n_threads) {
            size_t row = (size_t)step * E + e;
            const float *obs_cur = f->cur_norm_obs + (size_t)e * S;
            memcpy(f->out_obs + row * S, obs_cur, (size_t)S * sizeof(float));
            memcpy(f->out_raw_obs + row * S, f->obs_raw + (size_t)e * S, (size_t)S * sizeof(float));

            if (f->out_explore) f->out_explore[row] = f->explore[e];
            if (f->out_z) {
                if (f->explore[e]) {
                    memcpy(f->out_z + row * f->heads, f->cur_z + (size_t)e * f->heads, (size_t)f->heads * sizeof(float));
                } else {
                    memset(f->out_z + row * f->heads, 0, (size_t)f->heads * sizeof(float));
                }
            }
            float action[8];
            act_one_env(
                f, e, obs_cur,
                f->out_native + row * D, action,
                f->out_alpha + row * D, f->out_beta + row * D
            );
            step_one_env_cheetah(f, e, action);

            /* VectorRewardNorm (exact per-env FP64 update, terminated is always 0 for HalfCheetah!) */
            double raw_r = f->step_raw_rew[e];
            f->out_raw_rew[row] = (float)raw_r;
            f->out_term[row] = 0.0f;
            f->out_trunc[row] = (float)f->step_trunc[e];

            double ret = f->rew_returns[e] * f->gamma + raw_r;
            f->rew_returns[e] = ret;
            double tc = f->rew_counts[e] + 1.0;
            double delta = ret - f->rew_means[e];
            f->rew_means[e] += delta / tc;
            f->rew_vars[e] = (f->rew_vars[e] * f->rew_counts[e] + delta * delta * f->rew_counts[e] / tc) / tc;
            f->rew_counts[e] = tc;
            double nr = raw_r / sqrt(f->rew_vars[e] + f->rew_eps);
            if (nr < -f->rew_clip) nr = -f->rew_clip;
            else if (nr > f->rew_clip) nr = f->rew_clip;
            f->out_rew[row] = (float)nr;

            /* Write raw_next (= raw_transition!) into pinned transfer buffer */
            const double *rt = f->step_raw_trans + (size_t)e * S;
            float *dst_rn = f->out_raw_next + row * S;
            for (int j = 0; j < S; ++j) dst_rn[j] = (float)rt[j];
        }

        /* Barrier 0: all 16 envs finished step_one_env_cheetah */
        spin_barrier(f, 0, &sense0);

        /* Phase 2 (Thread 0, ~400 ns!): PooledObsNorm + episode completion log */
        if (tid == 0) {
            float *trans_dst = f->out_trans_obs + (size_t)step * E * S;
            pooled_obs_update(f, f->step_raw_trans, NULL, E, trans_dst, 1);
            memcpy(f->cur_norm_obs, trans_dst, (size_t)E * S * sizeof(float));

            int b_idx[64], n_b = 0;
            int n_exploring = 0;
            for (int e = 0; e < E; ++e) n_exploring += f->explore[e] ? 1 : 0;
            for (int e = 0; e < E; ++e) {
                if (f->step_trunc[e]) {
                    b_idx[n_b++] = e;
                    if (f->suppress[e]) {
                        f->suppress[e] = 0;
                    } else if (f->num_ep_logs < f->max_ep_logs) {
                        int k = f->num_ep_logs++;
                        f->log_step[k] = step;
                        f->log_env[k] = e;
                        f->log_ret[k] = f->ep_returns[e];
                        f->log_len[k] = f->ep_lengths[e];
                        f->log_explore[k] = f->explore[e];
                    }
                    /* Reassign the finished env's flag for its next episode, towards n_explore. */
                    const int others = n_exploring - (f->explore[e] ? 1 : 0);
                    f->explore[e] = (uint8_t)(others < f->n_explore ? 1 : 0);
                    n_exploring = others + f->explore[e];
                    f->ep_returns[e] = 0.0f;
                    f->ep_lengths[e] = 0;
                    f->elapsed_steps[e] = 0;
                }
            }
            if (n_b > 0) {
                pooled_obs_update(f, f->step_raw_next, b_idx, n_b, f->cur_norm_obs, 1);
            }
        }

        /* Barrier 1: cur_norm_obs ready for next step */
        spin_barrier(f, 1, &sense1);
    }

    if (tid == 0) {
        /* Sync shared PooledObsNorm stats across all rows 1..E-1 */
        for (int e = 1; e < E; ++e) {
            memcpy(f->obs_means + (size_t)e * S, f->obs_means, (size_t)S * sizeof(double));
            memcpy(f->obs_vars + (size_t)e * S, f->obs_vars, (size_t)S * sizeof(double));
            f->obs_counts[e] = f->obs_counts[0];
        }
    }
}

typedef struct { fused_rollout_t *f; int tid; } w_arg_t;

static void *worker_main(void *arg) {
    w_arg_t *wa = (w_arg_t *)arg;
    fused_rollout_t *f = wa->f;
    int tid = wa->tid;
    free(wa);
    long seen = 0;
    for (;;) {
        long gen = atomic_load_explicit(&f->job_gen, memory_order_acquire);
        if (gen == seen) {
            pthread_mutex_lock(&f->lock);
            while ((gen = atomic_load_explicit(&f->job_gen, memory_order_acquire)) == seen &&
                   !atomic_load_explicit(&f->stop, memory_order_acquire)) {
                pthread_cond_wait(&f->ready, &f->lock);
            }
            pthread_mutex_unlock(&f->lock);
            if (atomic_load_explicit(&f->stop, memory_order_acquire)) return NULL;
        }
        seen = gen;
        worker_run_rollout(f, tid);
        if (atomic_fetch_sub_explicit(&f->active_workers, 1, memory_order_release) == 1) {
            pthread_mutex_lock(&f->lock);
            pthread_cond_signal(&f->done);
            pthread_mutex_unlock(&f->lock);
        }
    }
}

static inline uint64_t splitmix64(uint64_t *x) {
    uint64_t z = (*x += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

void *fused_rollout_ids_create(
    int num_envs, int obs_dim, int act_dim, int zs_dim, int actor_w, int beta_head_mode,
    int frame_skip, int horizon, double dt, double forward_weight, double cost_weight,
    double reset_noise_scale, double gamma, double obs_eps, double obs_clip, double rew_eps, double rew_clip,
    const void **models, void **data, const double *init_qpos, const double *init_qvel, int nq, int nv,
    double *obs_means, double *obs_vars, double *obs_counts, float *obs_raw, float *cur_norm_obs,
    double *rew_returns, double *rew_means, double *rew_vars, double *rew_counts,
    float *ep_returns, int32_t *ep_lengths, int32_t *elapsed_steps, uint8_t *suppress,
    const float *act_low, const float *act_high, uint64_t seed, int n_threads,
    int heads, int index_w, float *cur_z, uint64_t z_seed, uint8_t *explore
) {
    /* Reject shapes the fixed-size stack scratch cannot hold (the caller raises on NULL). */
    if (num_envs < 1 || num_envs > FUSED_MAX_ENVS || zs_dim > FUSED_MAX_Z || actor_w > FUSED_MAX_W ||
        actor_w + zs_dim > FUSED_MAX_JOINT || act_dim > FUSED_MAX_D || heads < 2 || heads > FUSED_MAX_K ||
        index_w < 1 || index_w > FUSED_MAX_IW || 2 * act_dim * heads > FUSED_MAX_IROWS) {
        return NULL;
    }
    fused_rollout_t *f = (fused_rollout_t *)calloc(1, sizeof(fused_rollout_t));
    f->heads = heads; f->index_w = index_w; f->cur_z = cur_z;
    f->explore = explore; f->n_explore = num_envs;
    f->num_envs = num_envs; f->obs_dim = obs_dim; f->act_dim = act_dim;
    f->zs_dim = zs_dim; f->actor_w = actor_w; f->beta_head_mode = beta_head_mode;
    f->frame_skip = frame_skip; f->horizon = horizon;
    f->dt = dt; f->forward_weight = forward_weight; f->cost_weight = cost_weight;
    f->reset_noise_scale = reset_noise_scale;
    f->gamma = gamma; f->obs_eps = obs_eps; f->obs_clip = obs_clip;
    f->rew_eps = rew_eps; f->rew_clip = rew_clip;
    f->nq = nq; f->nv = nv;

    f->models = (const mjModel **)malloc((size_t)num_envs * sizeof(void *));
    f->data = (mjData **)malloc((size_t)num_envs * sizeof(void *));
    memcpy(f->models, models, (size_t)num_envs * sizeof(void *));
    memcpy(f->data, data, (size_t)num_envs * sizeof(void *));
    f->init_qpos = (const double *)malloc((size_t)nq * sizeof(double));
    f->init_qvel = (const double *)malloc((size_t)nv * sizeof(double));
    memcpy((void *)f->init_qpos, init_qpos, (size_t)nq * sizeof(double));
    memcpy((void *)f->init_qvel, init_qvel, (size_t)nv * sizeof(double));

    f->obs_means = obs_means; f->obs_vars = obs_vars; f->obs_counts = obs_counts;
    f->obs_raw = obs_raw; f->cur_norm_obs = cur_norm_obs;
    f->rew_returns = rew_returns; f->rew_means = rew_means; f->rew_vars = rew_vars; f->rew_counts = rew_counts;
    f->ep_returns = ep_returns; f->ep_lengths = ep_lengths; f->elapsed_steps = elapsed_steps; f->suppress = suppress;

    f->act_low = (float *)malloc((size_t)act_dim * sizeof(float));
    f->act_high = (float *)malloc((size_t)act_dim * sizeof(float));
    memcpy(f->act_low, act_low, (size_t)act_dim * sizeof(float));
    memcpy(f->act_high, act_high, (size_t)act_dim * sizeof(float));

    /* Allocate packed weights */
    f->zs1_w = (float *)aligned_alloc(64, (size_t)zs_dim * obs_dim * sizeof(float));
    f->zs1_b = (float *)aligned_alloc(64, (size_t)zs_dim * sizeof(float));
    f->zs2_w = (float *)aligned_alloc(64, (size_t)zs_dim * zs_dim * sizeof(float));
    f->zs2_b = (float *)aligned_alloc(64, (size_t)zs_dim * sizeof(float));
    f->zs3_w = (float *)aligned_alloc(64, (size_t)zs_dim * zs_dim * sizeof(float));
    f->zs3_b = (float *)aligned_alloc(64, (size_t)zs_dim * sizeof(float));
    f->st_w  = (float *)aligned_alloc(64, (size_t)actor_w * obs_dim * sizeof(float));
    f->st_b  = (float *)aligned_alloc(64, (size_t)actor_w * sizeof(float));
    f->tr_w  = (float *)aligned_alloc(64, (size_t)actor_w * (actor_w + zs_dim) * sizeof(float));
    f->tr_b  = (float *)aligned_alloc(64, (size_t)actor_w * sizeof(float));
    f->hd_w  = (float *)aligned_alloc(64, (size_t)(2 * act_dim) * actor_w * sizeof(float));
    f->hd_b  = (float *)aligned_alloc(64, (size_t)(2 * act_dim) * sizeof(float));
    const int idx_rows = 2 * act_dim * heads;
    const int zero_n = index_w > idx_rows ? index_w : idx_rows;
    f->ix_w = (float *)malloc((size_t)index_w * (actor_w + zs_dim) * sizeof(float));
    f->ix_b = (float *)malloc((size_t)index_w * sizeof(float));
    f->iz_w = (float *)malloc((size_t)index_w * heads * sizeof(float));
    f->io_w = (float *)malloc((size_t)idx_rows * index_w * sizeof(float));
    f->idx_zero_b = (float *)calloc((size_t)zero_n, sizeof(float));

    f->step_raw_next = (double *)malloc((size_t)num_envs * obs_dim * sizeof(double));
    f->step_raw_trans = (double *)malloc((size_t)num_envs * obs_dim * sizeof(double));
    f->step_trunc = (uint8_t *)malloc((size_t)num_envs);
    f->step_raw_rew = (double *)malloc((size_t)num_envs * sizeof(double));

    f->max_ep_logs = 256;
    f->log_step = (int32_t *)malloc(256 * sizeof(int32_t));
    f->log_env  = (int32_t *)malloc(256 * sizeof(int32_t));
    f->log_ret  = (float   *)malloc(256 * sizeof(float));
    f->log_len  = (int32_t *)malloc(256 * sizeof(int32_t));
    f->log_explore = (uint8_t *)malloc(256);

    f->act_rngs = (rng_t *)malloc((size_t)num_envs * sizeof(rng_t));
    f->env_rngs = (rng_t *)malloc((size_t)num_envs * sizeof(rng_t));
    uint64_t s1 = seed ^ 0xA5A5A5A5A5A5A5A5ULL;
    uint64_t s2 = seed ^ 0x5A5A5A5A5A5A5A5AULL;
    for (int e = 0; e < num_envs; ++e) {
        for (int k = 0; k < 4; ++k) {
            f->act_rngs[e].s[k] = splitmix64(&s1);
            f->env_rngs[e].s[k] = splitmix64(&s2);
        }
    }
    f->z_rngs = (rng_t *)malloc((size_t)num_envs * sizeof(rng_t));
    uint64_t s3 = z_seed ^ 0x3C3C3C3C3C3C3C3CULL;
    for (int e = 0; e < num_envs; ++e) {
        for (int k = 0; k < 4; ++k) f->z_rngs[e].s[k] = splitmix64(&s3);
        draw_index(f, e);
    }

    if (n_threads < 1) n_threads = 1;
    if (n_threads > num_envs) n_threads = num_envs;
    f->n_threads = n_threads;
    pthread_mutex_init(&f->lock, NULL);
    pthread_cond_init(&f->ready, NULL);
    pthread_cond_init(&f->done, NULL);
    atomic_init(&f->job_gen, 0);
    atomic_init(&f->active_workers, 0);
    atomic_init(&f->stop, 0);
    atomic_init(&f->bar_count[0], 0); atomic_init(&f->bar_sense[0], 0);
    atomic_init(&f->bar_count[1], 0); atomic_init(&f->bar_sense[1], 0);

    if (n_threads > 1) {
        f->threads = (pthread_t *)malloc((size_t)(n_threads - 1) * sizeof(pthread_t));
        for (int t = 1; t < n_threads; ++t) {
            w_arg_t *wa = (w_arg_t *)malloc(sizeof(w_arg_t));
            wa->f = f; wa->tid = t;
            pthread_create(&f->threads[t - 1], NULL, worker_main, wa);
        }
    }
    return f;
}

static void pack_weight(const float *src, float *dst, int O, int I) {
    if ((O & 15) == 0) {
        float *p = dst;
        for (int j = 0; j < O; j += 16) {
            for (int k = 0; k < I; ++k, p += 16) {
                for (int m = 0; m < 16; ++m) p[m] = src[(size_t)(j + m) * I + k];
            }
        }
    } else {
        memcpy(dst, src, (size_t)O * I * sizeof(float));
    }
}

void fused_rollout_ids_set_weights(
    void *handle,
    const float *zs1_w, const float *zs1_b, const float *zs2_w, const float *zs2_b,
    const float *zs3_w, const float *zs3_b, const float *st_w, const float *st_b,
    const float *tr_w, const float *tr_b, const float *hd_w, const float *hd_b,
    const float *ix_w, const float *ix_b, const float *iz_w, const float *io_w
) {
    fused_rollout_t *f = (fused_rollout_t *)handle;
    const int S = f->obs_dim, D = f->act_dim, Z = f->zs_dim, W = f->actor_w;
    pack_weight(zs1_w, f->zs1_w, Z, S); memcpy(f->zs1_b, zs1_b, (size_t)Z * sizeof(float));
    pack_weight(zs2_w, f->zs2_w, Z, Z); memcpy(f->zs2_b, zs2_b, (size_t)Z * sizeof(float));
    pack_weight(zs3_w, f->zs3_w, Z, Z); memcpy(f->zs3_b, zs3_b, (size_t)Z * sizeof(float));
    pack_weight(st_w,  f->st_w,  W, S); memcpy(f->st_b,  st_b,  (size_t)W * sizeof(float));
    pack_weight(tr_w,  f->tr_w,  W, W + Z); memcpy(f->tr_b, tr_b, (size_t)W * sizeof(float));
    pack_weight(hd_w,  f->hd_w,  2 * D, W); memcpy(f->hd_b, hd_b, (size_t)(2 * D) * sizeof(float));
    const int K = f->heads, IW = f->index_w;
    pack_weight(ix_w, f->ix_w, IW, W + Z); memcpy(f->ix_b, ix_b, (size_t)IW * sizeof(float));
    pack_weight(iz_w, f->iz_w, IW, K);
    pack_weight(io_w, f->io_w, 2 * D * K, IW);
}

int fused_rollout_ids_run(
    void *handle, int num_steps,
    float *out_rew, float *out_term, float *out_trunc, float *out_trans_obs,
    float *out_obs, float *out_native, float *out_alpha, float *out_beta,
    float *out_raw_obs, float *out_raw_next, float *out_raw_rew,
    int32_t *ep_step_out, int32_t *ep_env_out, float *ep_ret_out, int32_t *ep_len_out,
    float *out_z, int n_explore, uint8_t *out_explore, uint8_t *ep_explore_out
) {
    fused_rollout_t *f = (fused_rollout_t *)handle;
    f->num_steps = num_steps;
    f->out_rew = out_rew; f->out_term = out_term; f->out_trunc = out_trunc;
    f->out_trans_obs = out_trans_obs; f->out_obs = out_obs; f->out_native = out_native;
    f->out_alpha = out_alpha; f->out_beta = out_beta;
    f->out_raw_obs = out_raw_obs; f->out_raw_next = out_raw_next; f->out_raw_rew = out_raw_rew;
    f->out_z = out_z;
    f->n_explore = n_explore; f->out_explore = out_explore;
    f->num_ep_logs = 0;

    if (f->n_threads > 1) {
        atomic_store_explicit(&f->active_workers, f->n_threads - 1, memory_order_relaxed);
        pthread_mutex_lock(&f->lock);
        atomic_fetch_add_explicit(&f->job_gen, 1, memory_order_release);
        pthread_cond_broadcast(&f->ready);
        pthread_mutex_unlock(&f->lock);
        worker_run_rollout(f, 0);
        if (atomic_load_explicit(&f->active_workers, memory_order_acquire) > 0) {
            pthread_mutex_lock(&f->lock);
            while (atomic_load_explicit(&f->active_workers, memory_order_acquire) > 0) {
                pthread_cond_wait(&f->done, &f->lock);
            }
            pthread_mutex_unlock(&f->lock);
        }
    } else {
        worker_run_rollout(f, 0);
    }

    int n = f->num_ep_logs;
    if (n > 0) {
        memcpy(ep_step_out, f->log_step, (size_t)n * sizeof(int32_t));
        memcpy(ep_env_out,  f->log_env,  (size_t)n * sizeof(int32_t));
        memcpy(ep_ret_out,  f->log_ret,  (size_t)n * sizeof(float));
        memcpy(ep_len_out,  f->log_len,  (size_t)n * sizeof(int32_t));
        if (ep_explore_out) memcpy(ep_explore_out, f->log_explore, (size_t)n);
    }
    return n;
}

void fused_rollout_ids_destroy(void *handle) {
    fused_rollout_t *f = (fused_rollout_t *)handle;
    if (!f) return;
    if (f->n_threads > 1) {
        pthread_mutex_lock(&f->lock);
        atomic_store_explicit(&f->stop, 1, memory_order_release);
        pthread_cond_broadcast(&f->ready);
        pthread_mutex_unlock(&f->lock);
        for (int t = 0; t < f->n_threads - 1; ++t) pthread_join(f->threads[t], NULL);
        free(f->threads);
    }
    pthread_mutex_destroy(&f->lock);
    pthread_cond_destroy(&f->ready);
    pthread_cond_destroy(&f->done);
    free(f->models); free(f->data); free((void *)f->init_qpos); free((void *)f->init_qvel);
    free(f->act_low); free(f->act_high);
    free(f->zs1_w); free(f->zs1_b); free(f->zs2_w); free(f->zs2_b); free(f->zs3_w); free(f->zs3_b);
    free(f->st_w); free(f->st_b); free(f->tr_w); free(f->tr_b); free(f->hd_w); free(f->hd_b);
    free(f->step_raw_next); free(f->step_raw_trans); free(f->step_trunc); free(f->step_raw_rew);
    free(f->log_step); free(f->log_env); free(f->log_ret); free(f->log_len); free(f->log_explore);
    free(f->act_rngs); free(f->env_rngs); free(f->z_rngs);
    free(f->ix_w); free(f->ix_b); free(f->iz_w); free(f->io_w); free(f->idx_zero_b);
    free(f);
}

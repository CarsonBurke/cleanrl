/* Per-env cycle attribution of cleanrl_population_forward's pieces (meta_writer shape).
 * Build/run: benchmarks/meta_writer_fast/kernel_attribution.sh (same flags as host_graph). */
#define _POSIX_C_SOURCE 199309L
#include "../../cleanrl/shared/host_kernel.c"
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + 1e-9 * t.tv_nsec; }

int main(int argc, char **argv)
{
    const int n = argc > 1 ? atoi(argv[1]) : 64, in = 17, hidden = 43, width = 64, logits = 12, reps = 4000;
    const long stride = cleanrl_population_stride(in, hidden, width, logits);
    float *packed = aligned_alloc(64, sizeof(float) * stride * n);
    float *obs = aligned_alloc(64, sizeof(float) * in * n), *out = aligned_alloc(64, sizeof(float) * 16 * n);
    srand(1);
    for (long i = 0; i < stride * n; ++i) packed[i] = (rand() / (float)RAND_MAX - 0.5f) * 0.25f;
    for (int i = 0; i < in * n; ++i) obs[i] = rand() / (float)RAND_MAX - 0.5f;
    float gu[96] __attribute__((aligned(64))), s[48] __attribute__((aligned(64))), o[64] __attribute__((aligned(64)));
    for (int i = 0; i < 96; ++i) gu[i] = (i % 7) - 3.0f;
    for (int i = 0; i < 64; ++i) o[i] = i * 0.1f;
    volatile float sink = 0;
    double t0 = now();
    for (int r = 0; r < reps; ++r) cleanrl_population_forward(packed, obs, out, in, hidden, width, logits, 0, n);
    double full = (now() - t0) / reps / n * 1e9;
    t0 = now();
    for (int r = 0; r < reps; ++r)
        for (int e = 0; e < n; ++e) {
            const float *w = packed + (size_t)e * stride;
            pop_vsweep(gu, obs + e * in, w, in, 96);
            pop_vsweep(o, gu, w + in * 96, hidden, 64);
            pop_vsweep(gu, o, w + in * 96 + hidden * 64, width, 96);
            pop_vsweep(o, gu, w + in * 96 + hidden * 64 + width * 96, hidden, 64);
            pop_vsweep(out, o, w + in * 96 + 2 * hidden * 64 + width * 96, width, 16);
            sink += out[0] + gu[5];
        }
    double sweeps = (now() - t0) / reps / n * 1e9;
    t0 = now();
    for (int r = 0; r < reps * n; ++r) { situ_glu(s, gu, gu + 48, 48); situ_glu(s, gu, gu + 48, 48); sink += s[3]; gu[0] = s[1]; }
    double situ = (now() - t0) / reps / n * 1e9;
    t0 = now();
    for (int r = 0; r < reps * n; ++r) { justnorm(o, o, 1, 64); justnorm(o, o, 1, 64); justnorm(o, o, 1, 64); sink += o[2]; o[0] += 1e-3f; }
    double norms = (now() - t0) / reps / n * 1e9;
    printf("envs=%d ns/env: full %.0f | 5 sweeps %.0f | 2 situ_glu(48) %.0f | 3 justnorm(64) %.0f (sink %g)\n",
           n, full, sweeps, situ, norms, (double)sink);
    return 0;
}

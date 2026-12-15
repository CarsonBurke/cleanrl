// Independent counter substreams per decision, channel and rejection attempt.
// Each mirrored candidate sees the same innovations on a given trial.
using U64 = unsigned long long;
__device__ __forceinline__ float uniform_open(U64 &counter) {
    U64 x = (++counter) * 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return (float((x ^ (x >> 31)) >> 41) + .5f) * 0x1p-23f;
}
__device__ __forceinline__ float normal_draw(U64 &counter) {
    const float radius = sqrtf(-2.f*logf(uniform_open(counter)));
    return radius*cosf(6.28318530718f*uniform_open(counter));
}
// Marsaglia and Tsang rejection sampler for shape >= 1.
__device__ __forceinline__ float gamma_draw(float shape, U64 counter) {
    if (!isfinite(shape)) return shape;
    const float d = shape - 1.f/3.f, c = rsqrtf(9.f*d);
    for (;;) {
        const float z = normal_draw(counter), t = 1.f + c*z;
        if (t <= 0) continue;
        const float v = t*t*t, u = uniform_open(counter), zz = z*z;
        if (u < 1.f - .0331f*zz*zz || logf(u) < .5f*zz + d*(1.f-v+logf(v)))
            return d*v;
    }
}


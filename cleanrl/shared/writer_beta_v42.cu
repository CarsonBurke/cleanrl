extern "C" __global__ void beta_writer(int count, const float *x, const float *w,
        const float *encoder, const float *local, float *previous, float *delta,
        U64 *counter, float *shapes) {
    const int i = blockIdx.x, j = threadIdx.x;
    __shared__ float f[177], h[4], ab[12], context[32], head[128];
    __shared__ U64 base;
    if (j == 0) {
        base = counter[i];
        counter[i] += 1ULL << 24;
        f[23] = x[i*18+17];
        f[24] = 1.f;
    }
    if (j < 152) f[25+j] = w[i*152+j];
    if (j < 17) f[j] = x[i*18+j]*(j < 8 ? 1.f : .1f);
    if (j < 6) f[17+j] = previous[i*6+j];
    local += i*(128 + 152*32);
    if (j < 128) head[j] = local[j];
    __syncthreads();
    if (j < 32) {
        float z = 0;
#pragma unroll 16
        for (int k=0; k<177; ++k)
            z = fmaf(f[k], encoder[(i*177+k)*32+j], z);
        context[j] = z;
    } else if (j < 36) {
        const int col = j-32;
        float z = 0;
#pragma unroll
        for (int k=0; k<25; ++k)
            z = fmaf(f[k], f[25+4*k+col], z);
#if GAUSSIAN
        U64 stream = base + (U64(12+col)<<20);
        z = fmaf(f[125+col], normal_draw(stream), z);
#endif
        h[col] = tanhf(z);
    }
    __syncthreads();
    if (j < 12) {
        float z = 0;
#pragma unroll
        for (int k=0; k<4; ++k)
            z = fmaf(h[k], f[129+4*j+k], z);
        ab[j] = shapes[i*12+j] = 1.f + (z > 20.f ? z : log1pf(expf(z)));
    }
    __syncthreads();
    if (j < 6) {
        float a = ab[j], b = ab[6+j];
#if SAMPLE_BETA
        a = gamma_draw(a, base + (U64(j)<<20));
        b = gamma_draw(b, base + (U64(6+j)<<20));
#endif
        const float u = a/(a+b);
        previous[6*i+j] = 2.f*(u < 1e-6f ? 1e-6f : (u > 1.f-1e-6f ? 1.f-1e-6f : u))-1.f;
    }
    if (j >= 152) return;
    const int row = j/4, col = j%4;
    const bool motor = row >= 26;
    // The gain row has no visible random source. Only the resulting hidden
    // activation is visible. The output neurons are the Beta concentrations.
    const float src = motor ? h[col] : (row == 25 ? 0.f : f[row]);
    const float dst = motor ? ab[row-26] : h[col];
    float d = 0;
#pragma unroll
    for (int k=0; k<32; ++k) {
        float z = fmaf(head[k], f[25+j], context[k]);
        z = fmaf(head[32+k], src, z);
        z = fmaf(head[64+k], dst, z);
        if (motor) z += head[96+k];
        z = z < 0 ? 0 : z;
        d = fmaf(local[128+152*k+j], z*z, d);
    }
    delta[i*152+j] = d;
}

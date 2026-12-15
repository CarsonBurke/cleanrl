// One group per lifetime. Compute the 32 global preactivations once, then
// add the local features before squaring, with shared learned coefficients.
extern "C" __global__ void local_writer(int count, const float *x, const float *w,
        const float *encoder, const float *local, float *previous, float *delta) {
    const int i = blockIdx.x, j = threadIdx.x;
    __shared__ float f[149], h[4], a[6], context[32], head[160];
    if (j < 124) f[j+25] = w[i*124+j];
    if (j < 17) f[j] = x[i*18+j]*(j < 8 ? 1.f : .1f);
    if (j < 6) f[17+j] = previous[i*6+j];
    if (j == 0) {
        f[23] = x[i*18+17];
        f[24] = 1.f;
    }
#ifdef EDGE_READOUT
    local += i*(128 + 124*32);
#elif defined(EDGE_ID)
    local += i*(160 + 124*32);
#else
    local += i*160;
#endif
    head[j] = local[j];
#ifndef EDGE_READOUT
    if (j < 32) head[128+j] = local[128+j];
#endif
    __syncthreads();
    if (j < 32) {
        float z = 0;
#pragma unroll 16
        for (int k=0; k<149; ++k)
            z = fmaf(f[k], encoder[(i*149+k)*32+j], z);
        context[j] = z;
    } else if (j < 36) {
        float z = 0;
#pragma unroll
        for (int k=0; k<25; ++k)
            z = fmaf(f[k], f[25+4*k+j-32], z);
        h[j-32] = tanhf(z);
    }
    __syncthreads();
    if (j < 6) {
        float z = 0;
#pragma unroll
        for (int k=0; k<4; ++k)
            z = fmaf(h[k], f[125+4*j+k], z);
        previous[i*6+j] = a[j] = tanhf(z);
    }
    __syncthreads();
    if (j >= 124) return;
    const int row = j/4, col = j%4;
    const bool motor = row >= 25;
    const float src = motor ? h[col] : f[row];
    const float dst = motor ? a[row-25] : h[col];
    float d = 0;
#pragma unroll
    for (int k=0; k<32; ++k) {
#if defined(EDGE_READOUT) && !EDGE_READOUT
        float z = context[k];
#else
        float z = fmaf(head[k], f[25+j], context[k]);
        z = fmaf(head[32+k], src, z);
        z = fmaf(head[64+k], dst, z);
        if (motor) z += head[96+k];
#endif
#if defined(EDGE_ID) && EDGE_ID
        z += local[160 + 124*k + j];
#endif
        z = z < 0 ? 0 : z;
#ifdef EDGE_READOUT
        d = fmaf(local[128+124*k+j], z*z, d);
#else
        d = fmaf(head[128+k], z*z, d);
#endif
    }
    delta[i*124+j] = d;
}

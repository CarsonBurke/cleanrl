// One 128-thread group per lifetime. The actor and writer read the same
// pre-write state. Keep the serial FP32 FMA order of the four reference BMMs.
extern "C" __global__ void writer(int count, const float *x, const float *w,
    const float *encoder, const float *readout, const float *previous, float *delta) {
    const int i = blockIdx.x, j = threadIdx.x;
    __shared__ float features[149], activation[32];
    if (j < 124) features[25+j] = w[i*124+j];
    if (j < 17) features[j] = x[i*18+j] * (j < 8 ? 1.f : .1f);
    if (j < 6) features[17+j] = previous[i*6+j];
    if (j == 0) {
        features[23] = x[i*18+17];
        features[24] = 1.f;
    }
    __syncthreads();
    if (j < 32) {
        float z = 0;
#pragma unroll 16
        for (int k=0; k<149; ++k)
            z = fmaf(features[k], encoder[(i*149+k)*32+j], z);
        z = z < 0 ? 0 : z;
        activation[j] = z*z;
    }
    __syncthreads();
    if (j < 124) {
        float z = 0;
#pragma unroll
        for (int k=0; k<32; ++k)
            z = fmaf(activation[k], readout[(i*32+k)*124+j], z);
        delta[i*124+j] = z;
    }
}

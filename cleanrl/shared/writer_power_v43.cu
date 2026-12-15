// The V40 write is already projected to the birth radius. Draw one
// Power Spherical direction around that center, conditional on this step.
__device__ float block_sum(float value, float *buf) {
    const int j = threadIdx.x;
    buf[j] = value;
    __syncthreads();
    for (int stride=64; stride; stride/=2) {
        if (j < stride) buf[j] += buf[j+stride];
        __syncthreads();
    }
    const float result = buf[0];
    __syncthreads();
    return result;
}

extern "C" __global__ void power_write(int count, const float *x, float *w,
        const float *action, const float *head, const float *radius,
        const float *enabled, U64 *counter, float *spread) {
    const int i = blockIdx.x, j = threadIdx.x;
    if (!enabled[i] || !radius[i]) return;
    __shared__ float tmp[128], a, b;
    __shared__ U64 base;
    if (j == 0) {
        base = counter[i];
        counter[i] += 1ULL << 24;
    }
    head += i*149;
    const float weight = j < 124 ? w[i*124+j] : 0.f;
    float partial = j < 124 ? weight*head[25+j] : 0.f;
    if (j < 17) partial += head[j]*x[18*i+j]*(j < 8 ? 1.f : .1f);
    else if (j < 23) partial += head[j]*action[6*i+j-17];
    else if (j == 23) partial += head[j]*x[18*i+17];
    else if (j == 24) partial += head[j];
    const float log_odds = block_sum(partial, tmp) + LOG_ODDS;
    // E[cos] = kappa/(kappa+123). Beyond this exponent the angular
    // displacement is already below float precision.
    const float kappa = 123.f*expf(fminf(60.f, log_odds));
    U64 stream = base + (U64(j)<<16);
    if (j == 124) a = gamma_draw(61.5f+kappa, stream);
    if (j == 125) b = gamma_draw(61.5f, stream);
    if (j == 126) spread[i] += 246.f/(123.f+kappa);
    const float g = j < 124 ? normal_draw(stream) : 0.f;
    const float axis = weight/radius[i];
    const float dot = block_sum(g*axis, tmp);
    const float v = g-axis*dot;
    const float norm2 = block_sum(v*v, tmp);
    const float cosine = (a-b)/(a+b);
    const float sine = 2.f*sqrtf((a/(a+b))*(b/(a+b)));
    const float sample = axis*cosine + sine*v*rsqrtf(fmaxf(norm2, 1e-30f));
    const float length2 = block_sum(sample*sample, tmp);
    if (j < 124) w[i*124+j] = radius[i]*sample*rsqrtf(length2);
}

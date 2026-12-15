// One block per lifetime. Reward belongs to the preceding sampled actor.
// The concentration head and local query use the same birth rule as V45.
__device__ float sum256(float value, float *buf) {
    const int j = threadIdx.x;
    buf[j] = value;
    __syncthreads();
    for (int s=128; s; s/=2) {
        if (j < s) buf[j] += buf[j+s];
        __syncthreads();
    }
    float result = buf[0];
    __syncthreads();
    return result;
}

extern "C" __global__ void optimizer_write(int count, const float *x, float *weights,
        const float *rule, float *previous, const float *radius, const float *rates,
        float *delta, U64 *counter, float *spread, const float *position,
        float *trace, float *baseline, float *valid) {
    const int i = blockIdx.x, j = threadIdx.x, idx = i*160+j;
    __shared__ float f[25], w[160], r[160], h[4], z[4], out[8], buf[256], a, b, kappa, adv;
    __shared__ U64 base;
    const float R = radius[i];
    rates += 4*i;
    if (j < 160) r[j] = rule[idx];
    if (j < 17) f[j] = x[18*i+j]*(j < 8 ? 1.f : .1f);
    if (j < 6) f[17+j] = previous[6*i+j];
    if (j == 0) {
        f[23] = x[18*i+17];
        f[24] = 1.f;
        base = counter[i];
        counter[i] += 1ULL << 24;
        adv = valid[i]*(f[23]-baseline[i]);
        baseline[i] += rates[2]*adv;
        valid[i] = 1.f;
    }
    __syncthreads();
    if (j < 4) {
        float v=0;
#pragma unroll
        for (int k=0;k<25;k++) v = fmaf(f[k], r[4*k+j], v);
        z[j] = v;
    }
    // Center update on the tangent plane, retracted to the birth sphere.
    float old = j<160 ? weights[idx] : 0.f;
    float e = j<160 ? trace[idx] : 0.f;
    float proposed = old + R*rates[0]*adv*e;
    float len = sum256(proposed*proposed,buf);
    float axis = len>0 ? proposed*rsqrtf(len) : (R>0 ? old/R : 0.f);
    if (j==0) {
        float y=0;
#pragma unroll
        for (int k=0;k<4;k++) y=fmaf(tanhf(z[k]),r[156+k],y);
        out[7]=y;
        kappa=159.f*expf(fminf(60.f,5.2933048247f+y));
        spread[i]+=318.f/(159.f+kappa);
    }
    __syncthreads();
    U64 stream=base+(U64(j)<<16);
    if (j==160) a=gamma_draw(79.5f+kappa,stream);
    if (j==161) b=gamma_draw(79.5f,stream);
    float g=j<160 ? normal_draw(stream) : 0.f;
    float dot=sum256(g*axis,buf);
    float v=g-axis*dot;
    float norm2=sum256(v*v,buf);
    if (j<160) {
        float tangent=v*rsqrtf(fmaxf(norm2,1e-30f));
        float sample=axis*((a-b)/(a+b))+2.f*sqrtf((a/(a+b))*(b/(a+b)))*tangent;
        w[j]=R*sample;
        // For c=(a-b)/(a+b), (1-c)/(1+c)=b/a. Divide the PSD
        // location score by its analytical RMS to keep the rate angular.
        float score=kappa>0 ? tangent*sqrtf(((kappa+78.5f)/a)*(b/79.5f)) : 0.f;
        trace[idx]=rates[1]*e+score;
    }
    __syncthreads();
    if (j < 4) {
        float u=0;
#pragma unroll
        for (int k=0;k<25;k++) u=fmaf(f[k],w[4*k+j],u);
        h[j]=tanhf(u);
    }
    __syncthreads();
    if (j < 7) {
        float y=0;
#pragma unroll
        for (int k=0;k<4;k++) {
            int p = 128+4*j+k;
            y = fmaf(j<6 ? h[k] : tanhf(z[k]), j<6 ? w[p] : r[p], y);
        }
        out[j] = j<6 ? tanhf(y) : y;
        if (j<6) previous[6*i+j] = out[j];
    }
    __syncthreads();
    float next=0;
    if (j<160) {
        int row=j/4, col=j%4;
        float src = row<25 ? f[row] : (row<32 ? 0.f : h[col]);
        float dst = row<32 ? h[col] : out[row-32];
        float d=0;
#pragma unroll
        for (int k=0;k<4;k++) {
            float q=fmaf(w[j],r[100+k],z[k]);
            q=fmaf(src,r[104+k],q);
            q=fmaf(dst,r[108+k],q);
#pragma unroll
            for (int m=0;m<4;m++) q=fmaf(position[4*j+m],r[112+4*m+k],q);
            d=fmaf(tanhf(q),r[152+k],d);
        }
        delta[idx]=rates[3]*d;
        next=R*axis+rates[3]*d;
    }
    float n2=sum256(next*next,buf);
    if (j<160) weights[idx]=n2>0 ? R*next*rsqrtf(n2) : R*axis;
}

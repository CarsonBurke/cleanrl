#ifndef WRITE_SCALE
#define WRITE_SCALE 1.f
#endif
#ifndef LOG_ODDS
#define LOG_ODDS 5.2933048247f
#endif

// One lifetime per block. All 160 old weights remain visible until the
// synchronized projection. Rows 0:32 encode, rows 32:40 decode.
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

extern "C" __global__ void self_write(int count, const float *x, float *weights,
        const float *rule, float *previous, const float *radius, const float *enabled,
        float *delta, U64 *counter, float *spread, const float *position) {
    const int i = blockIdx.x, j = threadIdx.x;
    __shared__ float f[25], w[160], r[160], h[4], z[4], out[8], buf[256], a, b;
    __shared__ U64 base;
    if (j < 160) {
        w[j] = weights[i*160+j];
        r[j] = rule[i*160+j];
    }
    if (j < 17) f[j] = x[18*i+j]*(j < 8 ? 1.f : .1f);
    if (j < 6) f[17+j] = previous[6*i+j];
    if (j == 0) {
        f[23] = x[18*i+17];
        f[24] = 1.f;
        base = counter[i];
        counter[i] += 1ULL << 24;
    }
    __syncthreads();
    if (j < 4) {
        float u=0, v=0;
#pragma unroll
        for (int k=0;k<25;k++) {
            u = fmaf(f[k], w[4*k+j], u);
            v = fmaf(f[k], r[4*k+j], v);
        }
        h[j] = tanhf(u);
        z[j] = v;
    }
    __syncthreads();
    if (j < 8) {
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
    if (!enabled[i] || !radius[i]) return;
    float proposed=0;
    if (j<160) {
        int row=j/4, col=j%4;
        // Source and destination refer to the global pass. Local input
        // channels are zero on that pass. No recursive queries are needed.
        float src = row<25 ? f[row] : (row<32 ? 0.f : h[col]);
        float dst = row<32 ? h[col] : out[row-32];
        float d=0;
#pragma unroll
        for (int k=0;k<4;k++) {
            float v=fmaf(w[j],r[100+k],z[k]);
            v=fmaf(src,r[104+k],v);
            v=fmaf(dst,r[108+k],v);
#pragma unroll
            for (int m=0;m<4;m++) v=fmaf(position[4*j+m],r[112+4*m+k],v);
            float activation=tanhf(v);
#ifdef ODD_MOTORS
            // Reverse an actuator's sign in both the efference and output rows.
            // Keep only the part of the write that reverses sign with it.
            bool feedback=row>=17 && row<23;
            bool motor=row>=32 && row<38;
            if (feedback || motor) {
                float mirror=fmaf(-w[j],r[100+k],z[k]);
                mirror=fmaf(feedback ? -src : src,r[104+k],mirror);
                mirror=fmaf(motor ? -dst : dst,r[108+k],mirror);
#pragma unroll
                for (int m=0;m<4;m++) mirror=fmaf(position[4*j+m],r[112+4*m+k],mirror);
                activation=.5f*(activation-tanhf(mirror));
            }
#endif
            d=fmaf(activation,r[152+k],d);
        }
        d*=WRITE_SCALE;
        delta[160*i+j]=d;
        proposed=w[j]+d;
    }
    float length2=sum256(proposed*proposed,buf);
    float axis=length2>0 ? proposed*rsqrtf(length2) : (j<160 ? w[j]/radius[i] : 0.f);
    // Angular spread is itself controlled by writable row 39.
    float kappa=159.f*expf(fminf(60.f,LOG_ODDS+out[7]));
    U64 stream=base+(U64(j)<<16);
    if (j==160) a=gamma_draw(79.5f+kappa,stream);
    if (j==161) b=gamma_draw(79.5f,stream);
    if (j==162) spread[i]+=318.f/(159.f+kappa);
    float g=j<160 ? normal_draw(stream) : 0.f;
    float dot=sum256(axis*g,buf);
    float v=g-axis*dot;
    float norm2=sum256(v*v,buf);
    float sample=axis*((a-b)/(a+b))+2.f*sqrtf((a/(a+b))*(b/(a+b)))*v*rsqrtf(fmaxf(1e-30f,norm2));
    float n2=sum256(sample*sample,buf);
    if (j<160) weights[160*i+j]=radius[i]*sample*rsqrtf(n2);
}

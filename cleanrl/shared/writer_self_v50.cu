// One joint sphere, with an extra readout for a state-dependent step size.
// Layout preserves V46 rows 0:40, then alpha and optionally three clocks.
constexpr int D=164+12*CLOCKS;
__device__ float sum256(float value, float *buf) {
    const int j=threadIdx.x;
    buf[j]=value;
    __syncthreads();
    for (int s=128; s; s/=2) {
        if (j<s) buf[j]+=buf[j+s];
        __syncthreads();
    }
    float result=buf[0];
    __syncthreads();
    return result;
}

extern "C" __global__ void step_size(int count, const float *x, float *weights,
        float *previous, const float *radius, const float *enabled,
        float *delta, U64 *counter, float *spread, const float *position,
        float *timing, const float *mask, float *stats) {
    const int i=blockIdx.x, j=threadIdx.x;
    __shared__ float f[28], w[D], h[4], z[4], out[9], buf[256], a, b, alpha;
    __shared__ U64 base;
    if (j<D) w[j]=weights[i*D+j];
    if (j<17) f[j]=x[18*i+j]*(j<8 ? 1.f : .1f);
    if (j<6) f[17+j]=previous[6*i+j];
    if (j==0) {
        f[23]=x[18*i+17];
        f[24]=1.f;
#if CLOCKS
        float *t=timing+5*i;
        float age=fminf(t[0],t[1]);
        f[25]=mask[0]*(t[2]+age)/t[3];
        f[26]=mask[1]*age/t[1];
        f[27]=mask[2]*t[4];
        t[0]+=1.f;
#endif
        base=counter[i];
        counter[i]+=1ULL<<24;
    }
    __syncthreads();
    if (j<4) {
        float v=0;
#pragma unroll
        for (int k=0;k<25;k++) v=fmaf(f[k],w[4*k+j],v);
#if CLOCKS
#pragma unroll
        for (int k=0;k<3;k++) v=fmaf(f[25+k],w[164+4*k+j],v);
#endif
        h[j]=tanhf(v);
        z[j]=v;
    }
    __syncthreads();
    if (j<9) {
        float y=0;
#pragma unroll
        for (int k=0;k<4;k++) y=fmaf(h[k],w[128+4*j+k],y);
        out[j]=j<6 ? tanhf(y) : y;
        if (j<6) previous[6*i+j]=out[j];
        if (j==8) {
            // softplus^{-1}(0.001) gives the V46 scale at a zero logit.
            float l=y-6.9072552373f;
            float learned=l>20.f ? l : log1pf(expf(l));
            alpha=mask[3] ? learned : mask[4];
            stats[3*i]=alpha;
            stats[3*i+1]+=enabled[i]*alpha;
            stats[3*i+2]+=enabled[i]*alpha*alpha;
        }
    }
    __syncthreads();
    if (!enabled[i] || !radius[i]) return;
    float proposed=0;
    if (j<D) {
        int row=j/4, col=j%4;
        bool motor=row>=32 && row<41;
        float src=motor ? h[col] : (row<25 ? f[row] : (row>=41 ? f[row-16] : 0.f));
        float dst=motor ? out[row-32] : h[col];
        float d=0;
#pragma unroll
        for (int k=0;k<4;k++) {
            float v=fmaf(w[j],w[100+k],z[k]);
            v=fmaf(src,w[104+k],v);
            v=fmaf(dst,w[108+k],v);
#pragma unroll
            for (int m=0;m<4;m++) v=fmaf(position[4*j+m],w[112+4*m+k],v);
            d=fmaf(tanhf(v),w[152+k],d);
        }
        delta[D*i+j]=alpha*d;
        proposed=w[j]+alpha*d;
    }
    float length2=sum256(proposed*proposed,buf);
    float axis=length2>0 ? proposed*rsqrtf(length2) : (j<D ? w[j]/radius[i] : 0.f);
    float kappa=(D-1)*expf(fminf(60.f,9.9034375513f+out[7]));
    U64 stream=base+(U64(j)<<16);
    if (j==D) a=gamma_draw(.5f*(D-1)+kappa,stream);
    if (j==D+1) b=gamma_draw(.5f*(D-1),stream);
    if (j==D+2) spread[i]+=2.f*(D-1)/(D-1+kappa);
    float g=j<D ? normal_draw(stream) : 0.f;
    float v=g-axis*sum256(axis*g,buf);
    float norm2=sum256(v*v,buf);
    float sample=axis*((a-b)/(a+b))+2.f*sqrtf((a/(a+b))*(b/(a+b)))*v*rsqrtf(fmaxf(1e-30f,norm2));
    float n2=sum256(sample*sample,buf);
    if (j<D) weights[D*i+j]=radius[i]*sample*rsqrtf(n2);
}

// V54. When reward arrives, read the local activations and incoming change
// of the weights used for the rewarded action. All 176 weights remain writable.
constexpr int D=176;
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

extern "C" __global__ void credit_step(int count, const float *x, float *weights,
        float *previous, const float *radius, const float *enabled,
        float *delta, U64 *counter, float *spread, const float *position,
        float *history, float *incoming, const float *mask, float *stats) {
    const int i=blockIdx.x, j=threadIdx.x;
    __shared__ float f[25], w[D], h[4], z[4], out[9], buf[256], a, b, alpha;
    __shared__ U64 base;
    if (j<D) w[j]=weights[i*D+j];
    if (j<17) f[j]=x[18*i+j]*(j<8 ? 1.f : .1f);
    if (j<6) f[17+j]=previous[6*i+j];
    if (j==0) {
        f[23]=x[18*i+17];
        f[24]=1.f;

        base=counter[i];
        counter[i]+=1ULL<<24;
    }
    __syncthreads();
    if (j<4) {
        float v=0;
#pragma unroll
        for (int k=0;k<25;k++) v=fmaf(f[k],w[4*k+j],v);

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
    // Shared writer parameters participate in D queries. Pool their actual
    // inputs and outputs for the lagged trace only. Keep V53 current features.
    __shared__ float queries[15][D];
    float proposed=0;
    float *trace=history+i*3*D;
    int idx=i*D+j;
    if (j<D) {
        int row=j/4, col=j%4;
        bool motor=row>=32 && row<41;
        float src=motor ? h[col] : (row<25 ? f[row] : 0.f);
        float dst=motor ? out[row-32] : h[col];
        float lag_src=mask[0]*trace[j], lag_dst=mask[0]*trace[D+j];
        float lag_change=mask[0]*100.f*trace[2*D+j];
        queries[0][j]=w[j];
        queries[1][j]=src;
        queries[2][j]=dst;
        for (int m=0;m<4;m++) queries[3+m][j]=position[4*j+m];
        queries[7][j]=lag_src;
        queries[8][j]=lag_dst;
        queries[9][j]=lag_change;
        float d=0;
#pragma unroll
        for (int k=0;k<4;k++) {
            float v=fmaf(w[j],w[100+k],z[k]);
            v=fmaf(src,w[104+k],v);
            v=fmaf(dst,w[108+k],v);
#pragma unroll
            for (int m=0;m<4;m++) v=fmaf(position[4*j+m],w[112+4*m+k],v);
            v=fmaf(lag_src,w[164+k],v);
            v=fmaf(lag_dst,w[168+k],v);
            v=fmaf(lag_change,w[172+k],v);
            queries[10+k][j]=tanhf(v);
            d=fmaf(queries[10+k][j],w[152+k],d);
        }
        queries[14][j]=d;
        trace[j]=src;
        trace[D+j]=dst;
        trace[2*D+j]=incoming[idx];
        delta[D*i+j]=alpha*d;
        proposed=w[j]+alpha*d;
    }
    float length2=sum256(proposed*proposed,buf);
    // sum256 above synchronizes all query writes.
    if (j<15) {
        float total=0;
        for (int m=0;m<D;m++) total+=queries[j][m];
        queries[j][0]=total/D;
    }
    __syncthreads();
    if (j<D) {
        int row=j/4, col=j%4;
        if ((row>=25 && row<32) || row>=41) {
            trace[j]=queries[row>=41 ? row-34 : row-25][0];
            trace[D+j]=queries[10+col][0];
        } else if (row==38) {
            trace[j]=queries[10+col][0];
            trace[D+j]=queries[14][0];
        }
    }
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
    if (j<D) {
        volatile float next=radius[i]*sample*rsqrtf(n2);
        weights[idx]=next;
        incoming[idx]=next-w[j];
    }
}

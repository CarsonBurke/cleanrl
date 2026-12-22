// V55. Each weight stores a mean and a standard deviation. Decisions sample the
// acting weights; writes are deterministic functions of the means and experience.
// The draw is discarded except through the credit traces read when reward arrives.
constexpr int D=176, STATE=3;
constexpr float RHO_REF=-2.2521685f;    // softplus^{-1}(0.1)
constexpr float SIGMA_REF=.1f, RHO_STEP=.01f;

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
__device__ __forceinline__ float softplus(float x) {
    return x>20.f ? x : log1pf(expf(x));
}

// rates: trace decay, baseline rate, noise persistence (per lane, inherited).
// reward_state: weighted reward sum, its weight, a decision awaits reward.
// flags: learn sigma, show draws to writer, variance-scaled mean writes.
// stats: alpha, sum alpha, sum alpha^2, sum of mean acting variance.
extern "C" __global__ void gaussian_step(int count, const float *x, float *mean,
        float *rho, float *previous, const float *radius, const float *enabled,
        float *delta, U64 *counter, const float *position, const float *rates,
        float *draw, float *trace, float *reward_state, const float *flags,
        float *stats) {
    const int i=blockIdx.x, j=threadIdx.x;
    __shared__ float f[25], m[D], w[D], h[4], hm[4], z[4], out[9], buf[256], alpha, surprise, fresh;
    __shared__ U64 base;
    const float decay=rates[3*i], beta=rates[3*i+1], persist=rates[3*i+2];
    if (j<17) f[j]=x[18*i+j]*(j<8 ? 1.f : .1f);
    if (j<6) f[17+j]=previous[6*i+j];
    if (j==0) {
        const float r=x[18*i+17];
        float *s=reward_state+STATE*i;
        f[23]=r;
        f[24]=1.f;
        base=counter[i];
        counter[i]+=1ULL<<24;
        // The first call of an episode carries no reward for a prior decision.
        fresh=1.f-s[2];
        surprise=0.f;
        if (enabled[i] && s[2]) {
            if (s[1]>0) surprise=r-s[0]/s[1];
            s[0]+=beta*(r-s[0]);
            s[1]+=beta*(1.f-s[1]);
        }
        s[2]=1.f;
    }
    __syncthreads();
    const int idx=i*D+j, row=j/4, col=j%4;
    const bool acting=row<25 || (row>=32 && row<38);
    float sigma=0, eps=0;
    if (j<D) {
        m[j]=mean[idx];
        sigma=softplus(rho[idx]);
        if (acting) {
            U64 stream=base+(U64(j)<<16);
            const float xi=normal_draw(stream);
            // Redraw at every reset. Persistence only correlates within an episode.
            eps=fresh ? xi : persist*draw[idx]+sqrtf(1.f-persist*persist)*xi;
            draw[idx]=eps;
        }
        // A sigma of one equals the RMS mean weight.
        w[j]=fmaf(radius[i]*rsqrtf(float(D))*sigma,eps,m[j]);
    }
    __syncthreads();
    if (j<4) {
        float v=0, u=0;
#pragma unroll
        for (int k=0;k<25;k++) {
            v=fmaf(f[k],w[4*k+j],v);
            u=fmaf(f[k],m[4*k+j],u);
        }
        h[j]=tanhf(v);
        hm[j]=tanhf(u);
        z[j]=u;
    }
    __syncthreads();
    if (j<9) {
        float y=0;
#pragma unroll
        for (int k=0;k<4;k++) y=fmaf(j<6 ? h[k] : hm[k],w[128+4*j+k],y);
        out[j]=j<6 ? tanhf(y) : y;
        if (j<6) previous[6*i+j]=out[j];
        if (j==8) {
            alpha=softplus(y-6.9072552373f);
            stats[4*i]=alpha;
            stats[4*i+1]+=enabled[i]*alpha;
            stats[4*i+2]+=enabled[i]*alpha*alpha;
        }
    }
    float variance=sum256(acting && j<D ? sigma*sigma : 0.f,buf)/124.f;
    if (j==0) stats[4*i+3]+=enabled[i]*variance;
    if (!enabled[i] || !radius[i]) return;
    float proposed=0;
    if (j<D) {
        const bool motor=row>=32 && row<38, head=row>=38 && row<41;
        const float src=motor ? h[col] : head ? hm[col] : (row<25 ? f[row] : 0.f);
        const float dst=motor || head ? out[row-32] : (row<25 ? h[col] : hm[col]);
        float *first=trace+i*2*D+j, *second=first+D;
        const float credit=acting ? flags[1]*surprise : 0.f;
        const float credit_mean=credit*first[0], credit_spread=credit*second[0];
        float d=0, d_rho=0;
#pragma unroll
        for (int k=0;k<4;k++) {
            float v=fmaf(m[j],m[100+k],z[k]);
            v=fmaf(src,m[104+k],v);
            v=fmaf(dst,m[108+k],v);
#pragma unroll
            for (int q=0;q<4;q++) v=fmaf(position[4*j+q],m[112+4*q+k],v);
            v=fmaf(rho[idx]-RHO_REF,m[164+k],v);
            v=fmaf(credit_mean,m[168+k],v);
            v=fmaf(credit_spread,m[172+k],v);
            const float q=tanhf(v);
            d=fmaf(q,m[152+k],d);
            d_rho=fmaf(q,m[156+k],d_rho);
        }
        const float ratio=sigma/SIGMA_REF;
        const float step=alpha*(flags[2] ? ratio*ratio : 1.f)*d;
        // Reward for this decision arrives next call, so traces update after use.
        // Both have unit variance under independent draws.
        if (acting) {
            const float gain=sqrtf(1.f-decay*decay);
            first[0]=decay*first[0]+gain*eps;
            second[0]=decay*second[0]+gain*(eps*eps-1.f)*.70710678f;
        }
        delta[idx]=step;
        proposed=m[j]+step;
        rho[idx]+=flags[0]*RHO_STEP*d_rho;
    }
    const float length2=sum256(proposed*proposed,buf);
    if (j<D && length2>0) mean[idx]=radius[i]*proposed*rsqrtf(length2);
}

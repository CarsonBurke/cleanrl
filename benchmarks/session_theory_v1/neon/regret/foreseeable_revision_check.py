"""Item 203, exact sums over all courses. T turns; each: act noise z (3 values), then landing o (2 values).
Course law and real pays depend on the whole record. Reader F is ARBITRARY: random F_t(record), random F+_t with
E_z F+_t = F_t. Checks A_t - B_t = P_t D and sum_t E (A_t-B_t)(A_t-B_t)' <= Cov(D) as matrices."""
import numpy as np
rng=np.random.default_rng(1); T=4; Z,O=3,2
def Q(M,P): m=M.reshape(-1,M.shape[-1]); return (m*P.reshape(-1,1)).T@m
def run(kind):
    pz=np.array([.2,.5,.3]); shape=(Z,O)*T
    # joint law P over (z1,o1,...,zT,oT); landing law depends on all the past
    P=np.ones(shape)
    for t in range(T):
        P=P*pz.reshape((1,)*(2*t)+(Z,)+(1,)*(2*T-2*t-1))
        q=rng.random((Z,O)*t+(Z,)); lo=np.stack([q,1-q],-1); P=P*lo.reshape(lo.shape+(1,)*(2*T-2*t-2))
    def E(X,k):   # condition on first k axes; X has trailing coordinate axis
        W=P[...,None]; ax=tuple(range(k,2*T)); return (X*W).sum(ax,keepdims=True)/W.sum(ax,keepdims=True) if ax else X
    Y=np.zeros(shape+(T,))
    for u in range(T): Y[...,u]=np.broadcast_to(rng.normal(size=(Z,O)*(u+1)+(1,)*(2*T-2*u-2)),shape)
    F=[];Fp=[]
    for t in range(T):
        f=np.broadcast_to(rng.normal(size=(Z,O)*t+(1,)*(2*T-2*t)+(T,)),shape+(T,)).copy()
        g=np.broadcast_to(rng.normal(size=(Z,O)*t+(Z,)+(1,)*(2*T-2*t-1)+(T,)),shape+(T,)).copy()
        if kind=='true': f=np.broadcast_to(E(Y,2*t),shape+(T,)).copy(); g=np.broadcast_to(E(Y,2*t+1),shape+(T,)).copy()
        if kind=='shift': f=np.broadcast_to(E(Y,2*t),shape+(T,))+rng.normal(size=T); g=np.broadcast_to(E(Y,2*t+1),shape+(T,)).copy()
        for u in range(t): f[...,u]=Y[...,u]; g[...,u]=Y[...,u]
        F.append(f); Fp.append(f+g-E(g,2*t))
    F.append(Y)
    D=sum(np.broadcast_to(E(F[t+1],2*t+1),shape+(T,))-Fp[t] for t in range(T))
    S=np.zeros((T,T)); e=0
    for t in range(T):
        M=(E(Y,2*t+1)-E(Y,2*t))-(Fp[t]-F[t]); e=max(e,abs(np.broadcast_to(M,D.shape)-np.broadcast_to(E(D,2*t+1)-E(D,2*t),D.shape)).max())
        M=np.broadcast_to(M,D.shape); S+=Q(M,P)
    d=D-E(D,0); C=Q(d,P)
    return e,np.linalg.eigvalsh(C-S).min(),np.trace(S)/max(np.trace(C),1e-30),np.trace(S),np.trace(C)
for kind in ('random','true','shift'):
    r=[run(kind) for _ in range(12)]
    print(f"{kind:7s} identity error {max(x[0] for x in r):.1e} | least eigenvalue of Cov(D)-S {min(x[1] for x in r):+.2e} | act error {np.mean([x[3] for x in r]):.3g} of allowance {np.mean([x[4] for x in r]):.3g}")

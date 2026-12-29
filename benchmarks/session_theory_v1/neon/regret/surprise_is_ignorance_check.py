"""Item 205, exact sums. Hidden body theta (3 kinds), T turns of act luck z (fresh, 2 values) then landing o.
F = E[Y | record], G = E[Y | record, theta], Y = whole-life pay. Checks
 E|G0-F0|^2 + sum_acts E(dG-dF)^2 + sum_landings E dG^2 = sum_landings E dF^2, and a sure body (third term 0)."""
import numpy as np
rng=np.random.default_rng(1)
def run(sure,T=4,K=3):
    prior=rng.dirichlet(np.ones(K)); sh=(2,2)*T; P=np.stack([np.full(sh,p) for p in prior]); Y=np.zeros((K,)+sh)
    for t in range(T):
        pz=rng.random((2,2)*t); P=P*np.stack([pz,1-pz],-1).reshape((1,)+(2,2)*t+(2,)+(1,)*(2*T-2*t-1))     # luck law may read the record, not theta
        q=rng.random((K,)+(2,2)*t+(2,)); q=(q>.5).astype(float) if sure else q
        P=P*np.stack([q,1-q],-1).reshape((K,)+(2,2)*(t+1)+(1,)*(2*T-2*t-2))
        Y=Y+rng.normal(size=(2,2)*(t+1)+(1,)*(2*T-2*t-2))                       # pay is read off the record
    def E(k,told):
        ax=tuple(range(1+k,1+2*T))+(() if told else (0,)); W=P.sum(ax,keepdims=True)
        return np.broadcast_to((P*Y).sum(ax,keepdims=True)/np.where(W>0,W,1),P.shape)
    F=[E(k,0) for k in range(2*T+1)]; G=[E(k,1) for k in range(2*T+1)]; m=lambda X:(P*X*X).sum()
    act=sum(m((G[k+1]-G[k])-(F[k+1]-F[k])) for k in range(0,2*T,2)); lG=sum(m(G[k+1]-G[k]) for k in range(1,2*T,2)); lF=sum(m(F[k+1]-F[k]) for k in range(1,2*T,2))
    return m(G[0]-F[0]),act,lG,lF
for sure in (0,1):
    r=np.array([run(sure) for _ in range(40)]); print("sure body" if sure else "chancy body",f"worst error {abs(r[:,:3].sum(1)-r[:,3]).max():.1e} | mean start gap {r[:,0].mean():.3f}, act ignorance {r[:,1].mean():.3f}, told reader's surprise {r[:,2].mean():.3f}, public surprise {r[:,3].mean():.3f}")

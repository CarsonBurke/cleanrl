"""Item 218. D fresh fair bits a question, one fixed bit J says if a try is of use; fair tries. Summed (forecast-truth)^2
over M questions in units k^2/4 ('no effect known' = M/4 at a forecast of 1/2). One pass, a mark used once, same tape.
mixture: one reader a column, 198's weights (rate 1/2). wide head: exact Gaussian belief on all bits (width 1/sqrt D and 1).
gated: ONE linear net, weight of bit i = u_i^2 - v_i^2, plain gradient on the square, born at u=v=sqrt(b).
(No norm is kept, which is why it fails; see one_net_noisy_marks.py for the normalised net.)
flat: the same net without gates (one-pass gradient, normalised step). Step of gated: .5/ (largest input^2=1) fixed for all D."""
import numpy as np, sys, time
def run(D,M,seed):
    r=np.random.default_rng(seed); X=r.choice([-1.,1.],(M,D)); tr=r.random(M)<.5; t=X[:,0]/2
    out={k:0. for k in('mixture','wide 1/sqrtD','wide 1','gated','flat')}
    lw=np.zeros(D); P={'wide 1/sqrtD':np.eye(D)/D,'wide 1':np.eye(D)}; B={k:np.zeros(D) for k in P}; u=np.full(D,(1/(2*D))**.5); v=u.copy(); f=np.zeros(D)
    for i in range(M):
        x=X[i]; p=np.exp(lw-lw.max()); p/=p.sum(); w=u*u-v*v
        F={'mixture':(p@x)/2,'wide 1/sqrtD':B['wide 1/sqrtD']@x,'wide 1':B['wide 1']@x,'gated':w@x,'flat':f@x}
        for k in F: out[k]+=(F[k]-t[i])**2
        if tr[i]:
            lw-=.5*(x/2-t[i])**2*1.
            for k in P: Px=P[k]@x; g=Px/(1e-2+x@Px); B[k]=B[k]+g*(t[i]-B[k]@x); P[k]-=np.outer(g,Px)
            e=np.clip(w@x,-.5,.5)-t[i]; u*=np.exp(-.5*e*x) if EG else (1-.5*e*x); v*=np.exp(.5*e*x) if EG else (1+.5*e*x)
            f-=(f@x-t[i])*x/D
    return out
EG=False
if __name__=='__main__':
    D=int(sys.argv[1]); M=int(sys.argv[2]); t0=time.time(); R=[run(D,M,s) for s in range(1,int(sys.argv[3])+1)]
    print(f"D={D:4d} M={M}: "+' | '.join(f"{k} {np.mean([x[k] for x in R]):.1f}" for k in R[0])+f" | no knowledge {M/4:.0f} | ln D {np.log(D):.1f}  {time.time()-t0:.0f}s",flush=True)

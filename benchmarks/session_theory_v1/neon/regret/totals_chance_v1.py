"""334: acts now move what comes next, by chance.  x' = +-1 with mean c*a, pay x, acts given (fair, independent).  True worth of an act: c.
totals : least squares of cumulative pay on cumulative acts (333).    turns : pay + step in known h, regressed turn by turn.
own h  : turn by turn, with h learnt from the same rows (one-turn equation).   Share of lives whose estimate has the wrong sign / is off by >c/2."""
import numpy as np
r=np.random.default_rng(1); n,T=2000,30000
for c in (.1,.3):
    x=np.where(r.random((n,1))<.5,1,-1); a=np.where(r.random((n,T))<.5,1,-1); nx=np.where(r.random((n,T))<(1+c*a)/2,1,-1); X=np.concatenate([x,nx[:,:-1]],1)
    A=a.cumsum(1); P=X.cumsum(1)
    for t in (300,3000,T):
        s=slice(0,t); tot=(A[:,s]*P[:,s]).sum(1)/(A[:,s]**2).sum(1).astype(float); trn=(a[:,s]*nx[:,s]).mean(1)
        # h(x)=w x: x + w x' - w x - k a - m = 0 in mean against x, a and 1
        o=np.ones((n,t)); F=np.stack([X[:,s],a[:,s],o],1).astype(float); R=np.stack([(X-nx)[:,s],a[:,s],o],1).astype(float); w=np.linalg.solve(F@R.transpose(0,2,1),(F@X[:,s,None]))[:,1,0]
        print(f"c {c} turns {t}: "+" | ".join(f"{k} wrong sign {(e<0).mean():.3f} off {(abs(e-c)>c/2).mean():.3f}" for k,e in (("totals",tot),("turns",trn),("own h",w))),flush=True)

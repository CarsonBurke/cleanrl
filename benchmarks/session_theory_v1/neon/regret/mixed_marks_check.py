"""Item 214 (Astra). Two known groups G=+-1, d questions a batch, fair tries, chance p+G*delta of use. Marks seen one by
one, or only their number S at batch end. Summed squared error in the group gap over B batches, times d (units k^2/4)."""
import numpy as np
rng=np.random.default_rng(1); p,de,B,R=.4,.15,400,400; v=p*(1-p)
def run(d):
    G=np.r_[np.ones(d//2),-np.ones(d//2)]; X=rng.random((R,B,d))<.5; Y=X&(rng.random((R,B,d))<p+G*de)
    N=X.sum(2); L=X@G; S=Y.sum(2); b=np.arange(1,B)
    U=4*L*(S-p*N)/d; mix=np.clip(U.cumsum(1)[:,:-1]/b,-p,p)              # p known, only counts
    D=(X*1.).cumsum(1).sum(2)[:,:-1]; one=((Y-p*X)@G).cumsum(1)[:,:-1]/np.maximum(D,1)   # p known, single marks
    info=(((L*(S-p*N)/np.maximum(N,1)/v)**2).mean() if de==0 else None)
    return U.mean(),U.var(),2*v-2*de**2/d,d*((mix-de)**2).mean(0).sum(),d*((one-de)**2).mean(0).sum()
for d in (2,8,32):
    m,va,th,a,b=run(d); print(f"d={d:2d}: U mean {m:.3f} (true {de}) var {va:.3f} (told {th:.3f}) | summed error: counts only {a:6.1f}, single marks {b:5.1f} | dv ln B = {d*v*np.log(B):.1f}, v ln B = {v*np.log(B):.1f}")

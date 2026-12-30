"""Fresh exact row, minimise sum h_i/j_i + nu*bits, bits = sum .5 log2 j_i, j>=1. Start: best under the precision
price; then replace bits by its tangent at the current j and solve again. Astra's body h=(t^6,t^2), and random h.
Compared at the bits really used with the best split of the same bits (known by water-filling on logs)."""
import numpy as np
def best(h,R):   # min sum h/j, sum log2 j = 2R, j>=1
    lo,hi=1e-30,h.max()
    for _ in range(300):
        m=np.sqrt(lo*hi); j=np.maximum(1,h/m); lo,hi=(m,hi) if .5*np.log2(j).sum()>R else (lo,m)
    return (h/np.maximum(1,h/hi)).sum()
def bits(j): return .5*np.log2(j).sum()
def tangent(h,j,nu,n=500):
    for _ in range(n): j=np.maximum(1,np.sqrt(h*j/nu))   # h/j^2 = nu/j_old
    return j
rng=np.random.default_rng(1)
for name,hs in [(f"Astra t={t}",[np.array([t**6.,t**2.])]) for t in (2,4,8)]+[("random, 6 things",[np.exp(rng.normal(0,2,6)) *20 for _ in range(200)])]:
    a=[];b=[]
    for h in hs:
        T=np.sqrt(h[0]); 
        nu=1. if len(h)==2 else np.median(h)/9
        j0=np.maximum(1,np.sqrt(h/nu)); R=bits(j0); a.append((h/j0).sum()/best(h,R))
        lo,hi=1e-9,1e9
        for _ in range(100):
            m=np.sqrt(lo*hi); j=tangent(h,j0,m,60); lo,hi=(m,hi) if bits(j)>R else (lo,m)
        b.append((h/j).sum()/best(h,bits(j)))
    print(f"{name:18s} loss against the best at the same bits: precision price {np.median(a):.3f} (worst {max(a):.3f}); after re-taking the tangent {np.median(b):.3f} (worst {max(b):.3f})")

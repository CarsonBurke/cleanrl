"""Exact sums: codes stand for ways of going on, one write, one use.
pay(S)=sum_b max(0,max_{c in S} v[c,b]) above a default way. Compare, against the best K codes
(all sets tried): worst rest of single swaps, and growing one code at a time to K, 2K, 3K."""
import itertools, numpy as np
rng=np.random.default_rng(1); K=3; nC,nB,D=14,40,8
def pay(v,S): return np.maximum(0,v[list(S)].max(0)).sum()
rows=[]
for t in range(300):
    conc=rng.choice([.03,.3])
    b=rng.dirichlet(np.full(D,conc),nB)/nB
    a=(rng.random((nC+1,D))<rng.choice([.2,.4]))*rng.choice([.5,1.],(nC+1,D)); a[0]=rng.choice([0,.3])  # plans good in a few settings only
    p=a@b.T; k0=0; v=np.delete(p-p[k0],k0,0)
    sets=list(itertools.combinations(range(nC),K)); f={s:pay(v,s) for s in sets}; best=max(f.values())
    if best<1e-9: continue
    worst=1.
    for s in sets:
        if all(f[tuple(sorted((set(s)-{i})|{o}))]<=f[s]+1e-12 for i in s for o in range(nC) if o not in s): worst=min(worst,f[s]/best)
    S=[]; g=[]
    for n in range(3*K):
        S.append(max((c for c in range(nC) if c not in S),key=lambda c:pay(v,S+[c]))); g.append(pay(v,S)/best)
    rows.append([worst,g[K-1],g[2*K-1],g[3*K-1]])
r=np.array(rows)
print(len(r),"bodies; share of the best 3 codes' gain")
for n,c in zip(["swap rest (worst rest)","grow to K","grow to 2K","grow to 3K"],r.T): print(f"{n:24s} min {c.min():.3f} median {np.median(c):.3f}  below 1: {(c<1-1e-9).mean():.2f}")
print("floors: swap .5; grow", [round(1-(1-1/K)**n,3) for n in (K,2*K,3*K)])

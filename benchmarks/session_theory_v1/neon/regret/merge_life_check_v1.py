"""Exact sums. Start with a code for every history (nothing dropped), merge the cheapest pair of codes
held at the same moment, one at a time, with worths and beliefs of the life as lived now, down to K per
moment. Hidden thing fixed; a sight each step; acts re-chosen by each code's belief after every merge.
Checks the end, with K and with spare codes, against the best K codes (all partitions)."""
import itertools, numpy as np
rng=np.random.default_rng(1)
def parts(n,K):
    def rec(i,a,m):
        if i==n: yield tuple(a); return
        for j in range(min(m+1,K)): yield from rec(i+1,a+[j],max(m,j+1))
    return list(rec(0,[],0))
def run(body,maps):
    """maps[t][(k,y)] -> code. Pay each step: best act on the code's belief."""
    p0,O,R=body; T=len(R); m={0:p0}; J=0; ms=[]
    for t in range(T):
        n={}
        for k,w in m.items():
            for y in range(O.shape[2]):
                j=maps[t].get((k,y)); 
                if j is None: j=(k,y)
                n[j]=n.get(j,0)+w*O[t][:,y]
        m=n; ms.append(m); J+=sum((R[t]@w).max() for w in m.values())
    return J,ms
def merge_path(body,K):
    T=len(body[2]); maps=[{} for _ in range(T)]; J,ms=run(body,maps); J0=J; tot=0
    while True:
        cand=[]
        for t in range(T):
            ks=list(ms[t])
            if len(ks)<=K: continue
            for i,j in itertools.combinations(ks,2):
                mp=[dict(x) for x in maps]
                prev=[0] if t==0 else list(ms[t-1])
                for k in prev:
                    for y in range(body[1].shape[2]):
                        c=maps[t].get((k,y),(k,y))
                        if c==j: mp[t][(k,y)]=i
                cand.append((J-run(body,mp)[0],t,mp))
        if not cand: return J0,J,tot
        c=min(cand,key=lambda x:x[0]); maps=c[2]; J2,ms=run(body,maps); tot+=J-J2; J=J2
def best(body,K):
    p0,O,R=body; T=len(R); Y=O.shape[2]; b=-1
    P1=parts(Y,K); P2=parts(K*Y,K)
    for a in P1:
        for rest in itertools.product(P2,repeat=T-1):
            mp=[{(0,y):a[y] for y in range(Y)}]+[{(k,y):q[k*Y+y] for k in range(K) for y in range(Y)} for q in rest]
            b=max(b,run(body,mp)[0])
    return b
out=[]; names=("mixed","pay mostly at the end","pay only at the end")
for i in range(600):
    D,Y,K,T=4,2,2,3; c=rng.choice([.3,1.])
    p0=rng.dirichlet(np.ones(D)); O=rng.dirichlet(np.full(Y,c),(T,D)); R=rng.random((T,3,D))**2
    kind=i%3; R[:-1]*=(1,.1,0)[kind]
    body=(p0,O,R); none=sum((R[t]@p0).max() for t in range(T)); B=best(body,K)-none
    if B>1e-3: out.append([kind]+[(merge_path(body,k)[1]-none)/B for k in (2,3,4)])
o=np.array(out)
print("share of the best 2-code memory's gain after cheapest-first merging down to 2, 3, 4 codes a moment")
for k in range(3):
    x=o[o[:,0]==k,1:]
    print(f"{names[k]:22s} n={len(x):3d}  min "+" ".join(f"{v:.3f}" for v in x.min(0))+"  5% "+" ".join(f"{v:.3f}" for v in np.quantile(x,.05,axis=0))+"  below .9: "+" ".join(f"{v:.3f}" for v in (x<.9).mean(0)))

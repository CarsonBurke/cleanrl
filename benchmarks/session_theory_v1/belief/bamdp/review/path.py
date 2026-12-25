"""Exact (grid) loss of the level rule of path_ratio against the best agent, d=1, m=1, noise 1, T=1..2, few behaviours."""
import numpy as np, sys, math
seed,runs=int(sys.argv[1]),int(sys.argv[2]); rng=np.random.default_rng(seed)
gh,gw=np.polynomial.hermite_e.hermegauss(40); gw=gw/gw.sum()
G=np.linspace(-7,7,561); step=G[1]-G[0]
def interp(V,x): return np.interp(x,G,V)
def run(T,A,N,x2,cost,t0):
    # belief N(s,1/tau), tau=t0+k; info[a]=sum_h x2[a,h]
    info=x2.sum(1); L=math.ceil(math.log2(N)); o=[lambda B,h: max(B,key=lambda a:(x2[a,h],-a))]
    Wg=np.linspace(-9,9,1441)
    cache={}
    def cb(tau):
        if tau not in cache:
            u=G[:,None]+gh[None,:]/math.sqrt(tau); cache[tau]=np.stack([(np.interp(u,Wg,c)*gw).sum(1) for c in cost])
        return cache[tau]
    def push(V,tau,di):
        if di==0: return V
        sd=math.sqrt(1/tau-1/(tau+di)); return (interp(V,G[:,None]+sd*gh[None,:])*gw).sum(1)
    from functools import lru_cache
    @lru_cache(None)
    def opt(n,k):
        if n==0: return np.zeros_like(G)
        c=cb(t0+k); return np.min([c[a]+push(opt(n-1,k+info[a]),t0+k,info[a]) for a in range(A)],0)
    pw=np.array([2.0**-i for i in range(L+1)]); pw/=pw.sum()
    @lru_cache(None)
    def rule(n,k):
        if n==0: return np.zeros_like(G)
        c=cb(t0+k); low=c.min(0); out=np.zeros_like(G); per={}
        for i in range(L+1):
            S=c<=2.0**i*low*(1+1e-12)
            key=(S*(1<<np.arange(A))[:,None]).sum(0)
            for q in np.unique(key):
                B=[a for a in range(A) if q>>a&1]; e=tuple(o[0](B,h) for h in range(T))
                if e not in per: di=sum(info[a] for a in e); per[e]=sum(c[a] for a in e)+push(rule(n-1,k+di),t0+k,di)
                out+=pw[i]*np.where(key==q,per[e],0)
        return out
    mid=len(G)//2; r,b=rule(N,0)[mid],opt(N,0)[mid]; be=opt(N*T,0)[mid]
    f=4*T*(L+1); return r/b, r/be, f
worst={}
for i in range(runs):
    T=int(rng.integers(1,3)); A=int(rng.integers(3,7)); N=int(rng.choice([1,2,4,8,16])); t0=1
    x2=rng.choice([0,0,1,1,4,16],size=(A,T)); Wg=np.linspace(-9,9,1441); kind=rng.integers(3)
    if kind==0: r=np.stack([rng.normal()*Wg*math.sqrt(2)+rng.normal() for _ in range(A)]); cost=r.max(0)-r
    elif kind==1: cost=np.stack([np.where(np.abs(Wg-rng.normal()*1.2)<10**(-1.5*rng.random()),0,1.)+10**(-3*rng.random()-1) for _ in range(A)]); cost[0]=10**(-3*rng.random()); 
    else: cost=np.stack([10**(-3*rng.random())*np.exp(rng.normal()*Wg) for _ in range(A)])
    x2=x2.astype(int); a,b,f=run(T,A,N,x2,cost,t0); key=(T,N)
    w=worst.setdefault(key,[0,0,f,0]); w[0]=max(w[0],a); w[1]=max(w[1],b); w[3]+=1
for k in sorted(worst): print("T %d N %d"%k,"worst ratio to N episodes %.3f, to N*T episodes %.3f, factor %d, instances %d"%tuple(worst[k]))

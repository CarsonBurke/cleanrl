"""367, tight memory: as trace_price_v1.py argument w, but 9 places must fit in 3 cells (all 3025 ways).  Policy stays per place; critic and trace read the cells.
Choice by: price (exact slope error), forecast (within-cell spread of pay to come under that memory's own fit), trace (within-cell spread of credit).
Guess before running: at W=5 forecast-only keeps the weather, slope error at least 3x the best; about equal at W=0.
Usage: trace_price_v2.py W"""
import sys, numpy as np
W=float(sys.argv[1]); g=np.random.default_rng(1); S,A,B=9,2,100
def parts(n,k):
    out=[]
    def go(p,m):
        if len(p)==n:
            if m==k: out.append(p)
            return
        for c in range(min(m+1,k)): go(p+[c],max(m,c+1))
    go([],0); return np.array(out)
C=parts(S,3); F=np.eye(3)[C]; n=len(C); wth=np.tile(np.arange(3),3); mov=np.repeat(np.arange(3),3); R={k:[] for k in("price","forecast","trace","average")}; keep={k:[] for k in R}
def same(c,l): return np.mean([c[i]!=c[j] for i in range(S) for j in range(i) if l[i]!=l[j]])     # share of differing pairs kept apart
for b in range(B):
    c=g.dirichlet(np.full(3,.4),size=(3,A)); e=g.dirichlet(np.full(3,.4),size=3); P=np.einsum('cad,we->cwade',c,e).reshape(S,A,S); r=g.normal(size=(S,A))+W*np.tile(g.normal(size=3),3)[:,None]
    p1=1/(1+np.exp(-g.normal(size=S))); pi=np.stack([1-p1,p1],1); psi=np.stack([-p1,1-p1],1); Pp=np.einsum('sa,sat->st',pi,P)
    d=np.linalg.lstsq(np.vstack([Pp.T-np.eye(S),np.ones(S)]),np.r_[np.zeros(S),1],rcond=None)[0]; rb=(pi*r).sum(1); rho=d@rb
    src=np.einsum('s,sa,sa,sat->ts',d,pi,psi,P)/d[:,None]; back=(d[:,None]*Pp).T/d[:,None]; z=np.linalg.lstsq(np.vstack([np.eye(S)-back,d]),np.vstack([src,np.zeros(S)]),rcond=None)[0]
    M=np.einsum('nsi,s,nsj->nij',F,d,F-np.einsum('st,ntj->nsj',Pp,F)); q=np.einsum('nsi,s->ni',F,d*(rb-rho)); h=np.einsum('nsi,ni->ns',F,np.einsum('nij,nj->ni',np.linalg.pinv(M,rcond=1e-10),q))
    x=rb-rho+h@Pp.T-h; h0=np.linalg.lstsq(np.vstack([np.eye(S)-Pp,d]),np.r_[rb-rho,0],rcond=None)[0]; true=d*(pi*psi*(r-rho+P@h0)).sum(1)
    dc=np.einsum('nsi,s->ni',F,d); cen=lambda v: v-np.einsum('nsi,ni...->ns...',F,np.einsum('nsi,s,ns...->ni...',F,d,v)/dc.reshape(n,3,*[1]*(v.ndim-2)))
    zc=cen(np.broadcast_to(z,(n,S,S))); xc=cen(x); err=np.linalg.norm(np.einsum('s,nsk,ns->nk',d,zc,xc),axis=1)/np.linalg.norm(true)
    got=np.einsum('s,sa,sa,nsa->ns',d,pi,psi,r-rho+np.einsum('sat,nt->nsa',P,h)-h[:,:,None]); assert abs(np.linalg.norm(true-got,axis=1)/np.linalg.norm(true)-err).max()<1e-5,abs(np.linalg.norm(true-got,axis=1)/np.linalg.norm(true)-err).max()
    for k,sc in(("price",err),("forecast",(d*xc**2).sum(1)),("trace",(d[:,None]*zc**2).sum((1,2)))): i=sc.argmin(); R[k].append(err[i]); keep[k].append((same(C[i],mov),same(C[i],wth)))
    R["average"].append(err.mean())
print(f"weather pay {W}: 9 places in 3 cells, {B} bodies")
for k,v in R.items(): print(f"{k:9s} slope error / slope: median {np.median(v):.3f}  mean {np.mean(v):.3f}"+(f"  kept apart: moved part {np.mean(keep[k],0)[0]:.2f} weather {np.mean(keep[k],0)[1]:.2f}" if keep[k] else ""))
print("done",flush=True)

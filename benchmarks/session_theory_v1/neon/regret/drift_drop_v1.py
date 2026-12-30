"""341: a world that changes.  Kept mean + small certainty (339's drop) with the uncertainty of every direction raised by d each row.
th moves by N(0, d I) a row.  full: exact filter, all numbers.  harm x: r slots with d told, times x (0 = never forgets).  step: best fixed delta step eta x/(1+eta|x|^2) in hindsight.
some: only the paid directions move (M/p times as fast), the filter still thinks all move alike.
Guess before running: r=3 with d told within 1.5x of full and under every fixed step; 4x wrong d costs under 1.3x; x=0 worst of all; 'some' costs more but stays under the best step.
Usage: drift_drop_v1.py d r some(0/1)"""
import sys, numpy as np
d,r,some=float(sys.argv[1]),int(sys.argv[2]),int(sys.argv[3]); M,n,T,p=20,200,3000,3; g=np.random.default_rng(1); I=np.eye(M); K=M-r
th=g.normal(size=(n,M)); O=np.linalg.qr(g.normal(size=(n,M,M)))[0]; U=O[:,:,:p]; W=U@U.transpose(0,2,1)/p; Lx=O.copy(); Lx[:,:,p:p+5]*=3; Lx[:,:,:p]+=O[:,:,p:2*p]
xs=(0,.25,1,4); et=(.01,.03,.1,.2,.3,1,3); ks=["full"]+[f"harm{x}" for x in xs]+[f"step{e}" for e in et]
m={k:np.zeros((n,M)) for k in ks}; B={x:np.zeros((n,r,M)) for x in xs}; a={x:np.ones(n) for x in xs}; C=np.tile(I,(n,1,1)); L={k:np.zeros(n) for k in ks}
sc=lambda k,e: L[k].__iadd__(np.einsum('ni,nij,nj->n',e,W,e)/2)
for t in range(1,T+1):
    for k in ks: sc(k,th-m[k])
    x=np.einsum('nij,nj->ni',Lx,g.normal(size=(n,M))); y=(x*th).sum(1)+g.normal(size=n); miss={k:(y-(x*m[k]).sum(1))[:,None] for k in ks}
    c=np.einsum('nij,nj->ni',C,x); q=c/(1+(c*x).sum(1))[:,None]; m["full"]+=q*miss["full"]; C-=q[:,:,None]*c[:,None]; C+=d*I
    for e in et: m[f"step{e}"]+=e*x/(1+e*(x*x).sum(1))[:,None]*miss[f"step{e}"]
    for u in xs:
        N=np.concatenate([B[u],x[:,None]],1); A=a[u][:,None,None]*I+N.transpose(0,2,1)@N; m[f"harm{u}"]+=np.linalg.solve(A,x[:,:,None])[...,0]*miss[f"harm{u}"]
        w,V=np.linalg.eigh(N@N.transpose(0,2,1)); w=np.maximum(w,0); R=V.transpose(0,2,1)@N; s=w[:,0]; D=a[u]*s/(K*a[u]+(K-1)*s); lam=a[u][:,None]+w[:,1:]      # kept levels, unchanged
        an=a[u]+D; dd=u*d; a[u]=an/(1+dd*an); lam=lam/(1+dd*lam); B[u]=R[:,1:]*np.sqrt(np.maximum(lam-a[u][:,None],0)/np.maximum(w[:,1:],1e-12))[:,:,None]
    z=g.normal(size=(n,M))*d**.5; th=th+(np.einsum('nij,nj->ni',U,z[:,:p])*(M/p)**.5 if some else z)
print(f"d {d}, slots {r}, only paid move {some}:",{k:f"{v.mean():.0f}±{v.std()/n**.5:.0f}" for k,v in L.items()},flush=True)

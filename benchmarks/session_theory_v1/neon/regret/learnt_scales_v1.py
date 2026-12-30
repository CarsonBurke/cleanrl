"""343: rate of change d and luck s2 learnt from the memory's own misses (Astra's one-pass balance, FeedbackScales.lean), inside the kept mean + 339's drop + 341's change.
told: true d and s2.  learnt: both from S,J,U below.  prior: s2=1, d=1e-3 whatever the truth.  steps: fixed delta steps.  Floor on learnt s2 (1% of S/U) is mine, for the first rows only.
Guess before running: learnt within 5% of told when all directions move, a bit worse at d=0, and better than told when only paid directions move (the loud misses are there); it beats the best step in all but that last body.
Usage: learnt_scales_v1.py d r some(0/1) luck_sd"""
import sys, numpy as np
d,r,some,sd=float(sys.argv[1]),int(sys.argv[2]),int(sys.argv[3]),float(sys.argv[4]); M,n,T,p=20,200,3000,3; g=np.random.default_rng(1); I=np.eye(M); K=M-r
th=g.normal(size=(n,M)); O=np.linalg.qr(g.normal(size=(n,M,M)))[0]; U=O[:,:,:p]; W=U@U.transpose(0,2,1)/p; Lx=O.copy(); Lx[:,:,p:p+5]*=3; Lx[:,:,:p]+=O[:,:,p:2*p]
hs=("told","learnt","prior"); et=(.01,.03,.1,.3,3); ks=list(hs)+[f"step{e}" for e in et]
m={k:np.zeros((n,M)) for k in ks}; B={k:np.zeros((n,r,M)) for k in hs}; a={k:np.ones(n) for k in hs}; L={k:np.zeros(n) for k in ks}
c=np.zeros((n,M)); v=np.zeros((n,M)); S=np.zeros(n); J=np.zeros(n); V=np.zeros(n); dl=np.zeros(n); sl=np.ones(n); dot=lambda p,q:(p*q).sum(1)
for t in range(1,T+1):
    for k in ks: e=th-m[k]; L[k]+=np.einsum('ni,nij,nj->n',e,W,e)/2
    x=np.einsum('nij,nj->ni',Lx,g.normal(size=(n,M))); y=dot(x,th)+sd*g.normal(size=n); miss={k:y-dot(x,m[k]) for k in ks}
    q=1/np.sqrt(dot(x,x)); z=x*q[:,None]; de=q*miss["learnt"]-dot(z,c); zv=dot(z,v); S+=de**2; J+=de*zv; V+=q*q
    sl=np.clip(-J/V,.01*S/V,S/(2*V)); dl=np.maximum(S-2*sl*V,0)/(M*t); v+=z*(de-zv)[:,None]; old=m["learnt"]
    for e in et: k=f"step{e}"; m[k]=m[k]+(e/(1+e*dot(x,x))*miss[k])[:,None]*x
    for k,s2,dd in (("told",np.full(n,sd**2),np.full(n,d)),("learnt",sl,dl),("prior",np.ones(n),np.full(n,1e-3))):
        N=np.concatenate([B[k],x[:,None]/np.sqrt(s2)[:,None,None]],1); A=a[k][:,None,None]*I+N.transpose(0,2,1)@N; m[k]=m[k]+np.linalg.solve(A,x[:,:,None])[...,0]*(miss[k]/s2)[:,None]
        w,Q=np.linalg.eigh(N@N.transpose(0,2,1)); w=np.maximum(w,0); R=Q.transpose(0,2,1)@N; s=w[:,0]; lam=a[k][:,None]+w[:,1:]; an=a[k]+a[k]*s/(K*a[k]+(K-1)*s)
        a[k]=an/(1+dd*an); lam=lam/(1+dd[:,None]*lam); B[k]=R[:,1:]*np.sqrt(np.maximum(lam-a[k][:,None],0)/np.maximum(w[:,1:],1e-12))[:,:,None]
    c+=z*de[:,None]-(m["learnt"]-old)
    th=th+(np.einsum('nij,nj->ni',U,g.normal(size=(n,p)))*(d*M/p)**.5 if some else g.normal(size=(n,M))*d**.5)
b=min((k for k in ks if k[:4]=="step"),key=lambda k:L[k].mean()); f=lambda k:f"{L[k].mean():.0f}±{L[k].std()/n**.5:.0f}"
print(f"d {d}, slots {r}, only paid {some}, luck {sd}:",{k:f(k) for k in hs},"best",b,f(b),"| learnt d median %.2g (10%% %.2g, 90%% %.2g), s2 %.2g"%(*np.quantile(dl,[.5,.1,.9]),np.median(sl)),flush=True)

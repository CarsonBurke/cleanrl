"""Few-slot memories on a one-world bandit: which lossy KDA writes keep learning? CPU, vectorised over worlds.
exact: full P. diag: keep only diag P after each write. slots r: P = p0 (I - U C U'), keep the r largest C, forget the least-learned direction."""
import numpy as np, sys, time
rng=np.random.default_rng(1); d,A,N,M=32,200,4000,48
def feats(tail):
    B=np.linalg.qr(rng.normal(size=(d,d)))[0]; sc=np.r_[np.ones(6),np.full(d-6,tail)]; X=rng.normal(size=(M,A,d))*sc; X/=np.linalg.norm(X,axis=-1,keepdims=True); return X@B
def run(X,w,kind,r=None,p0=25.,v=1.,seed=0,bonus=True):
    g=np.random.default_rng(seed); P=np.tile(p0*np.eye(d),(M,1,1)); S=np.zeros((M,d)); reg=np.zeros(M); top=(X@w[:,:,None])[...,0].max(1); cur=[]; vol=np.zeros(M)
    for n in range(N):
        PX=X@P; s=(PX*X).sum(-1); t=np.sqrt(N/(v+p0)); mean=(X@S[:,:,None])[...,0]
        q=mean+np.sqrt(np.maximum(s,0)*2*np.log(1+n)) if bonus else mean
        a=q.argmax(1); i=np.arange(M); x=X[i,a]; px=PX[i,a]; sp=v+s[i,a]; pay=(x*w).sum(-1); e=pay+g.normal(size=M)-mean[i,a]
        reg+=top-pay; S+=px*(e/sp)[:,None]; P-=px[:,:,None]*px[:,None,:]/sp[:,None,None]
        if kind=="diag": P=P*np.eye(d)
        if kind in("slots","trunc"):
            if n>=r:
                l,U=np.linalg.eigh(P)  # ascending: smallest variance = most learned
                l2=l.copy(); l2[:,r:]=p0; vol+=np.log(l2/np.maximum(l,1e-12)).sum(1); P=(U*l2[:,None,:])@U.transpose(0,2,1)
        if n+1 in(500,1000,2000,4000): cur.append(reg.mean())
    return cur,reg.std()/M**.5,vol.mean()
for tail in(0.05,0.3,1.0):
    X=feats(tail); w=rng.normal(size=(M,d))*3/np.sqrt(d)*np.sqrt(d/6)
    print(f"tail {tail}: loss after 500 1000 2000 4000 episodes (±se)")
    for k,r in(("exact",None),("diag",None),("slots",4),("slots",8),("slots",16)):
        t0=time.time(); c,se,vol=run(X,w,k,r); print(f"  {k}{r or '':<3} "+" ".join(f"{z:8.1f}" for z in c)+f" ±{se:.1f}  volume returned {vol:.0f}  ({time.time()-t0:.0f}s)",flush=True)

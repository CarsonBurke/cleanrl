"""331 left the early loss of a life with the actor, not the critic.  Which part?  Same tables and luck.
 taken : plain actor-critic, only the act taken is credited (331).      all : Q learnt on lived rows, every act at s credited by its worth now held.
 pool  : as all, but the current actor's worth is solved from running sums over all lived rows (327's pooled fit; k = ridge, in rows).
 poolmean: pool, with the k ridge rows ending in an average situation and not at worth 0 (Neon's repair of a fault in pool).
 seenJT: as allT, but the true worth is given only for acts already tried J times or more at that situation; others get no push.
 takenT/allT : the same two with the current actor's true worth given.  Steps on th are the same kind; best (eta,k) per method in hindsight."""
import sys, numpy as np
m,g,n,S,A,T=sys.argv[1],.9,100,6,3,2000; true=m[-1]=="T"
et=np.array([.03,.1,.3,1.,3.,10.]); ks=np.array([0.]) if true else np.array([.03,.1,.2,.4,.7] if m[:4]!="pool" else [.03,.3,1.]); E,K=np.meshgrid(et,ks,indexing="ij"); E,K=E.ravel(),K.ravel(); C=len(E)
r=np.random.default_rng(1); P=r.dirichlet(np.ones(S)*.3,(n,S,A)); R=r.normal(size=(n,S,A)); cum=P.cumsum(3); rng=np.random.default_rng(2)
N,L=np.arange(n)[:,None],np.arange(C)[None]; th=np.zeros((n,C,S,A)); Q=np.zeros((n,C,S,A)); V=np.zeros((n,C,S)); s=np.zeros((n,C),int); tot=np.zeros((n,C))
J=int(m[4:-1]) if m[:4]=='seen' else 0; X=S*A; H=np.zeros((n,C,X,S)); c=np.zeros((n,C,X)); Y=np.zeros((n,C,X))
def pol(x): p=np.exp(x-x.max(-1,keepdims=True)); return p/p.sum(-1,keepdims=True)
for t in range(1,T+1):
    if true:
        p=pol(th); V=np.linalg.solve(np.eye(S)-g*np.einsum('ncsa,nsaz->ncsz',p,P),(p*R[:,None]).sum(3)[...,None])[...,0]; Q=R[:,None]+g*np.einsum('nsaz,ncz->ncsa',P,V)
    if m in("pool","poolmean") and t>1:
        B=((H+(K[None,:,None,None]/S if m=='poolmean' else 0))[:,:,:,:,None]*pol(th)[:,:,None]).reshape(n,C,X,X)*-g; B[:,:,np.arange(X),np.arange(X)]+=c+K[None,:,None]; Q=np.linalg.solve(B,Y[...,None])[...,0].reshape(n,C,S,A)
    p=pol(th[N,L,s]); U=rng.random((n,1)); W=rng.random((n,1))
    a=np.minimum((p.cumsum(2)<U[:,:,None]).sum(2),A-1); s2=np.minimum((cum[N,s,a]<W[:,:,None]).sum(2),S-1); y=R[N,s,a]; tot+=y
    if m[:3]=="all" or m[:4]=="pool" or J:
        if J: c[N,L,s*A+a]+=1
        if m[:4]=="pool": i=s*A+a; H[N,L,i,s2]+=1; c[N,L,i]+=1; Y[N,L,i]+=y
        elif not true: Q[N,L,s,a]+=K*(y+g*(pol(th[N,L,s2])*Q[N,L,s2]).sum(2)-Q[N,L,s,a])
        q=Q[N,L,s]
        if J: w=c.reshape(n,C,S,A)[N,L,s]>=J; q=np.where(w,q,(p*q*w).sum(2,keepdims=True)/np.maximum((p*w).sum(2,keepdims=True),1e-12))
        th[N,L,s]+=E[None,:,None]*(q-(p*q).sum(2,keepdims=True))
    else:
        d=y+g*V[N,L,s2]-V[N,L,s]; sc=-p; sc[N,L,a]+=1
        if not true: V[N,L,s]+=K*d
        th[N,L,s]+=(E*d)[:,:,None]*sc
    s=s2
    if t in (100,500,T):
        z=tot/t; q=z.mean(0); i=q.argmax(); np.save(f"/var/tmp/oab/lead/el_{m}_{t}.npy",z[:,i]); print(f"{m} turns {t}: eta {E[i]:g} k {K[i]:g} pay {q[i]:.3f}",flush=True)

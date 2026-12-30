"""331 asked for pay: does an actor taught by its own lived misses earn more in one life when its critic moves with each actor write?
Same tables as moving_weights_critic_v1.  Actor: th += eta * miss * score, each turn.  plain / told (G learnt on the same rows) / true (V of the
current actor given exactly: the most any critic of this kind could give).  Pay = mean lived pay a turn, best (eta,k) of a grid per method, hindsight."""
import sys, numpy as np
m,g,n,S,A,T=sys.argv[1],.9,100,6,3,12000
et=np.array([.01,.03,.1,.3,1.]); ks=np.array([.03,.1,.2,.4]) if m!="true" else np.array([0.]); E,K=np.meshgrid(et,ks,indexing="ij"); E,K=E.ravel(),K.ravel(); C=len(E)
r=np.random.default_rng(1); P=r.dirichlet(np.ones(S)*.3,(n,S,A)); R=r.normal(size=(n,S,A)); cum=P.cumsum(3); rng=np.random.default_rng(2)
N,L=np.arange(n)[:,None],np.arange(C)[None]; th=np.zeros((n,C,S,A)); V=np.zeros((n,C,S)); G=np.zeros((n,C,S,S,A)); s=np.zeros((n,C),int); pay={}; tot=np.zeros((n,C)); I=np.eye(S)
Q=np.zeros((n,S,A))
for _ in range(400): Q=R+g*np.einsum('nsaz,nz->nsa',P,Q.max(2))
pi=Q.argmax(2); PP=np.take_along_axis(P,pi[:,:,None,None],2)[:,:,0]; mu=np.ones((n,S))/S
for _ in range(3000): mu=.5*mu+.5*np.einsum('ns,nsz->nz',mu,PP)
opt=(mu*np.take_along_axis(R,pi[:,:,None],2)[:,:,0]).sum(1)
for t in range(1,T+1):
    if m=="true" and t%5==1:
        p=np.exp(th-th.max(3,keepdims=True)); p/=p.sum(3,keepdims=True); V=np.linalg.solve(I-g*np.einsum('ncsa,nsaz->ncsz',p,P),(p*R[:,None]).sum(3)[...,None])[...,0]
    x=th[N,L,s]; p=np.exp(x-x.max(2,keepdims=True)); p/=p.sum(2,keepdims=True); U=rng.random((n,1)); W=rng.random((n,1))    # same luck for every setting
    a=np.minimum((p.cumsum(2)<U[:,:,None]).sum(2),A-1); s2=np.minimum((cum[N,s,a]<W[:,:,None]).sum(2),S-1); y=R[N,s,a]; tot+=y
    d=y+g*V[N,L,s2]-V[N,L,s]; sc=-p; sc[N,L,a]+=1
    if m!="true":
        if m=="told": Gs=G[N,L,s]; Gn=g*G[N,L,s2]-Gs; Gn[N,L,s]+=d[:,:,None]*sc; G[N,L,s]=Gs+K[None,:,None,None]*Gn
        V[N,L,s]+=K*d
        if m=="told": V+=(E*d)[:,:,None]*(np.moveaxis(G,3,2)[N,L,s]@sc[:,:,:,None])[...,0]
    th[N,L,s]+=(E*d)[:,:,None]*sc; s=s2
    if t in (500,2000,T):
        z=tot/t; z=np.where(np.isfinite(z),z,-9); q=z.mean(0); i=q.argmax(); print(f"{m:5s} turns {t}: best eta {E[i]:g} k {K[i]:g} pay {q[i]:.4f} (paired se of a life {z[:,i].std()/n**.5:.3f}; best fixed rule {opt.mean():.4f}) | per eta "+" ".join(f"{e:g}:{q[E==e].max():.3f}" for e in et),flush=True); np.save(f"/var/tmp/oab/lead/pay_{m}_{t}.npy",z[:,i])

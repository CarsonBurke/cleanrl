"""v1 plus: worths refitted to how the agent now lives before a code is added. Routes r[t,k,y] by time.
One round = add a random code, worths of the life as lived now, re-choose with beliefs from the new life."""
import numpy as np
rng=np.random.default_rng(1); D,Y,A,T=4,3,3,8
def alphas(act,r,P,R,O):
    K=len(act); al=np.zeros((T+1,K,D))
    for t in range(T-1,-1,-1):
        for k in range(K):
            a=act[k]; al[t,k]=R[a]+P[a]@sum(O[a][:,y]*al[t+1,r[t,k,y]] for y in range(Y))
    return al
def rechoose(act,r,al,m0,P,R,O):
    K=len(act); r=r.copy(); m=np.zeros((K,D)); k0=int((al[0]@m0).argmax()); m[k0]=m0; J=0
    for t in range(T):
        n=np.zeros((K,D))
        for k in range(K):
            a=act[k]; J+=m[k]@R[a]; w=m[k]@P[a]
            for y in range(Y):
                b=w*O[a][:,y]; s=al[t+1]@b
                if s.max()>s[r[t,k,y]]+1e-13: r[t,k,y]=int(s.argmax())
                n[r[t,k,y]]+=b
        m=n
    return J,r
res={"worths of the life lived now":[], "worths from before re-choosing":[]}
for i in range(300):
    c=rng.choice([.1,1.])
    P=[(np.eye(D) if i%2 else rng.dirichlet(np.full(D,c),D)) for _ in range(A)]
    O=[rng.dirichlet(np.full(Y,c),D) for _ in range(A)]; R=rng.random((A,D)); m0=rng.dirichlet(np.ones(D))
    act0=rng.integers(0,A,3); base0=np.broadcast_to(rng.integers(0,3,(3,Y)),(T,3,Y)).copy()
    adds=[(rng.integers(0,A),rng.integers(0,3+n+1,Y)) for n in range(5)]
    for name in res:
        act=act0; r=base0; rb=base0
        J,r2=rechoose(act,r,alphas(act,r,P,R,O),m0,P,R,O); d=[]
        for a,nx in adds:
            act=np.r_[act,a]; new=np.broadcast_to(nx,(T,1,Y))
            r2=np.concatenate([r2,new],1); rb=np.concatenate([rb,new],1)
            al=alphas(act,r2 if name.startswith("worths of") else rb,P,R,O)
            J2,r2=rechoose(act,r2,al,m0,P,R,O); d.append(J2-J); J=J2
        res[name].append(d)
for k,x in res.items():
    x=np.array(x); print(f"{k:32s} change per added code: min {x.min():+.4f} loses {(x<-1e-10).mean():.3f} gains {(x>1e-10).mean():.3f} total after 5: mean {x.sum(1).mean():+.4f}")

"""Exact sums over a life. Codes are ways of going on (act, next code after each sight) with worth
alpha[t,k,w] of following them to the end. Re-choosing the code at every write by the best
<belief, alpha> : does it ever pay less than following? Beliefs of (code, sight) either from the way it
lives now, or stale (from the way it lived before re-choosing)."""
import numpy as np
rng=np.random.default_rng(1); D,Y,A,T=4,3,3,8
def alphas(K,act,nx,P,R,O):
    al=np.zeros((T+1,K,D))
    for t in range(T-1,-1,-1):
        for k in range(K):
            a=act[k]; al[t,k]=R[a]+P[a]@sum(O[a][:,y]*al[t+1,nx[k,y]] for y in range(Y))
    return al
def live(K,act,nx,P,R,O,al,m0,choose,B=None):
    # m[k,w] mass; the write at each step from (k,y); choose None = follow
    m=np.zeros((K,D)); k0=int((al[0]@m0).argmax()) if choose else 0; m[k0]=m0; J=0; seen=np.zeros((T,K,Y,D))
    for t in range(T):
        n=np.zeros((K,D))
        for k in range(K):
            a=act[k]; J+=m[k]@R[a]; w=m[k]@P[a]
            for y in range(Y):
                b=w*O[a][:,y]; seen[t,k,y]=b
                q=b if B is None else B[t,k,y]
                j=nx[k,y] if (not choose or q.sum()<1e-15) else int((al[t+1]@q).argmax())
                n[j]+=b
        m=n
    return J,seen
d={"now":[], "stale":[]}; grow=[]
for i in range(600):
    c=rng.choice([.1,1.])
    P=[(np.eye(D) if i%2 else rng.dirichlet(np.full(D,c),D)) for _ in range(A)]
    O=[rng.dirichlet(np.full(Y,c),D) for _ in range(A)]; R=rng.random((A,D)); m0=rng.dirichlet(np.ones(D))
    K=4; act=rng.integers(0,A,K); nx=rng.integers(0,K,(K,Y)); al=alphas(K,act,nx,P,R,O)
    J0,seen=live(K,act,nx,P,R,O,al,m0,False)
    J1,s1=live(K,act,nx,P,R,O,al,m0,True); J2,_=live(K,act,nx,P,R,O,al,m0,True,s1*0+seen)
    first=(al[0]@m0).max()
    d["now"].append(J1-first); d["stale"].append(J2-first)
    act2=np.r_[act,rng.integers(0,A)]; nx2=np.r_[nx,rng.integers(0,K+1,(1,Y))]; a2=alphas(K+1,act2,nx2,P,R,O)
    grow.append([live(K+1,act2,nx2,P,R,O,a2,m0,True)[0]-J1, ])
for k,x in d.items(): x=np.array(x); print(f"{k:6s} re-choosing minus best single way: min {x.min():+.4f} median {np.median(x):+.4f} loses {(x<-1e-12).mean():.3f}")
g=np.array(grow)[:,0]; print(f"adding a code then re-choosing, against re-choosing without it: min {g.min():+.4f} median {np.median(g):+.4f} loses {(g<-1e-12).mean():.3f} gains {(g>1e-12).mean():.3f}")

import numpy as np
src=open(__file__.replace('sim2.py','sim.py')).read().split("for name in ('sign'")[0]; exec(src)
def run(P,L,F,S,N,H=None,beta=1.,freeze=0):
    R=len(S);w=np.arange(R);n=np.zeros((R,K),int);rec=np.ones((R,K));tie=rng.random((R,K))*1e-6;tN=np.zeros(R);d=np.zeros(R)
    tot=np.zeros(R)      # practices so far (all skills)
    for t in range(H or N):
        pr=np.minimum(P[S,n],rec);i=(pr+tie).argmin(1);live=pr[w,i]>=rec[w,i]-.003
        fr=tot<freeze     # nothing moves for anybody before `freeze` practices in all
        now=np.where(fr,0,np.minimum(D,n[w,i]+1));l=np.where(live,rec[w,i],np.where(fr,1.,L[S[w,i],now]))
        g=~live;n[w[g],i[g]]=now[g];rec[w[g],i[g]]=np.minimum(rec[w[g],i[g]],l[g]);tot+=g
        if t<N:tN+=l-F
        d+=beta**t*(l-F)
    return tN,d
def greedy2(L,S,N):      # least best loss so far, ties to the least practised
    out=[]
    for s in S:
        n=np.zeros(K,int);r=np.ones(K);tie=rng.random(K)*1e-3;tot=0
        for t in range(N):
            if r.min()<=1e-9: tot+=0;break
            i=(r+1e-5*(n+tie)).argmin();n[i]=min(D,n[i]+1);l=L[s[i],n[i]];tot+=l;r[i]=min(r[i],l)
        out.append(tot)
    return np.array(out)
def believed(name,c):
    """the same courses, c times faster than they are"""
    T,q,p=world(name);k=np.minimum(D-1,np.round(np.arange(1,D+1)*c).astype(int)-1);return T[:,np.maximum(k,0)],q
def misprices(T,TB,qB,N,s=.05):
    """prices at (true tape, k) of an agent that believes in TB with noise s when it weighs what it has seen"""
    b=N/(N+1);X=np.linspace(0,1,101);C=cells(TB);n=len(T);nb=len(TB)
    LB=np.concatenate([np.ones((nb,1)),1-TB],1);LT=np.concatenate([np.ones((n,1)),1-T],1);rec=np.minimum.accumulate(LT,1)
    P=rec.copy();CT=cells(T);done={}
    for e in range(n):
        for k in range(0,D):
            key=(k,CT[e,k])
            if key in done:P[e,k]=done[key];continue
            z=-((TB[:,:k]-T[e,:k])**2).sum(1)/(2*s*s);w=qB*np.exp(z-z.max());w/=w.sum()
            on=w>1e-7;o=np.flatnonzero(on);wo=w[on];r0=rec[e,k]
            best=np.minimum(r0,np.minimum.accumulate(LB[o,k+1:],1));W=np.minimum(0,(best[:,-1,None]-X)/(1-b))
            grp=C[o]
            for j in range(D-1,k,-1):
                a=LB[o,j+1,None]-X+b*W;u,inv=np.unique(grp[:,j],return_inverse=True);den=np.bincount(inv,wo)
                m=np.zeros((len(u),len(X)));np.add.at(m,inv,wo[:,None]*a);m/=den[:,None]
                W=np.minimum(np.minimum(0,(best[:,j-k-1,None]-X)/(1-b)),m[inv])
            v=np.minimum(np.minimum(0,(r0-X)/(1-b)),(wo[:,None]*(LB[o,k+1,None]-X+b*W)).sum(0))
            ok=v>=-1e-9;p=r0 if ok.all() else min(r0,X[ok.argmin()-1]);done[key]=P[e,k]=p
    return P
import sys
name=sys.argv[1];T,q,pay=world(name)
for N in (500,1000):
    P,best,L=prices(T,q,N);fl=L.min(1);b=N/(N+1)
    S=rng.choice(len(q),(2000,K),p=q);F=fl[S].min(1);tN,d=run(P,L,F,S,N,8*N,b)
    low=d.mean()/(1+b**N*(N+1)/N);q1=(1+1/N)**(N-1)
    print(name,N,f'own prior: rule {tN.mean():.0f}, best agent >= {low:.0f}, so rule within {tN.mean()/low:.2f}; bound >= {(1+q1)*low:.0f}; all there is to lose {N*(1-F.mean()):.0f}; none pays in {(~pay[S].any(1)).mean():.2f}',flush=True)
    S=draw(q,pay,1);R1=len(S);z=np.zeros(R1)
    print('   one pays: rule',f(run(P,L,z,S,N)[0]),'least best loss, ties by turn',f(greedy2(L,S,N)),'frozen for 60 practices: rule',f(run(P,L,z,S,N,freeze=60)[0]),'even',f(np.minimum(N,60+greedy(L,S,N,True))),flush=True)
    for c in (1,1.5,2,3,.67):
        TB,qB=believed(name,c);PM=misprices(T,TB,qB,N);print(f'   courses thought {c}x as fast:',f(run(PM,L,z,S,N)[0]),flush=True)

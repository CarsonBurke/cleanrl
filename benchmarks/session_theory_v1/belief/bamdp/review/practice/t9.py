"""1. lifting skills, random, longer. 2. hill climb for restart. 3. rollout against campaigns, library completed the same way"""
import random,copy
from solve import *
from t8 import *
r=random.Random(9); W=0
for it in range(1500):
    K,T,N=r.randint(2,3),r.randint(2,4),r.randint(3,9); w=[Fr(r.randint(1,5)) for _ in range(T)]
    good=[[r.random()<.5 for _ in range(T)] for _ in range(K)]; M=[r.randint(0,4) for _ in range(K)]
    s=[[r.randint(0,2) for _ in range(K)] for _ in range(K)]; b=[Fr(r.choice([1,1,2,3,7])) for _ in range(K)]
    def step(x,i):
        u,seen,m=x; u2=tuple(min(M[j],u[j]+s[i][j]) for j in range(K))
        l=Fr(0) if u[i]>=M[i] and seen[i]==1 else b[i]
        if u[i]<M[i]: return l,[(Fr(1),(u2,seen,m))]
        t=sum(w[a] for a in m); out=[]
        for v in (True,False):
            k=tuple(a for a in m if good[i][a]==v)
            if k: out.append((sum(w[a] for a in k)/t,(u2,seen[:i]+(int(v),)+seen[i+1:],k)))
        return l,out
    S=Solver(((0,)*K,(-1,)*K,tuple(range(T))),K,step); opt=S.bayes(S.start,N)
    for eager in (True,False):
        g=S.greedy(S.start,N,eager); assert opt<=g<=4*opt
        if opt>0: W=max(W,g/opt)
print('lifting 1500: worst rule/opt',float(W),flush=True)
def score(z):
    P,e,N=z; s=withreset(**P,e=e); opt=s.bayes(s.start,N); g=max(s.greedy(s.start,N,True),s.greedy(s.start,N,False)); assert g<=4*(opt+e)
    return g/(opt+e) if opt+e>0 else Fr(0)
def mutate(z,r):
    P,e,N=copy.deepcopy(z); I=P['I']; W=len(P['c'][0]); T=len(P['prior']); u=r.random(); i,x=r.randrange(I),r.randrange(W)
    if u<.35: P['c'][i][x]=max(Fr(0),r.choice([P['c'][i][x]*r.choice([Fr(1,2),Fr(3,4),Fr(5,4),2]),Fr(r.choice([0,1,3,10]))])).limit_denominator(16)
    elif u<.6: P['q'][i][x][r.randrange(T)]=dist(r,2)
    elif u<.8: P['move'][i][x][r.randrange(2)]=r.randrange(W)
    elif u<.9: P['prior'][r.randrange(T)]=r.randint(1,9)
    elif u<.96: e=(e*r.choice([Fr(1,2),2])).limit_denominator(16)
    else: N=max(2,min(7,N+r.choice([-1,1])))
    return P,e,N
best=Fr(0)
for k in range(8):
    z=max((rnd(r) for _ in range(30)),key=score); v=score(z)
    for _ in range(350):
        y=mutate(z,r); t=score(y)
        if t>=v: z,v=y,t
    print('climb restart',k,float(v),'e',z[1],'N',z[2],flush=True); best=max(best,v)
print('climb best',float(best))
# rollout: gambles good w.p. 1/2, seen at first practice; loss 1 at first and while bad, 0 once good. safe: 3/10 per episode.
# whole-life library {stay with gamble i, safe}; campaigns: their replays with any budget = stay i until known bad, or safe.
h=Fr(1,2); s3=Fr(3,10)
def rollout(k,n):
    """k fresh gambles left, current state unrelated"""
    if n==0: return Fr(0)
    if k and 1+h*(n-1)<s3*n: return 1+h*rollout(k-1,n-1)
    return s3+rollout(k,n-1)
def camp(k,n):
    if n==0: return Fr(0)
    if k and n>1 and 2<s3*n: return 1+h*camp(k-1,n-1)
    return s3+camp(k,n-1)
for k in (2,5,10):
    for n in (20,100): print('gambles',k,'N',n,'rollout',float(rollout(k,n)),'campaigns',float(camp(k,n)))

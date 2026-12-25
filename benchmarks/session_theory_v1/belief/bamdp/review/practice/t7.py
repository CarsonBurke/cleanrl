"""Linked.campaign_four on random problems: loss known from the history, practice of the others lowers it (drift 1) or raises it at most l-fold; and the wreck"""
import random
from solve import *
r=random.Random(3)
def prob(K,M,D,l):
    w=[Fr(r.choice([1,2,3,5])) for _ in range(M)]; s=sum(w); w=[a/s for a in w]
    y=[[[r.randrange(2) for _ in range(M)] for _ in range(D)]+[[0]*M] for _ in range(K)]
    base={}
    def own(i,k,m): 
        key=(i,k,tuple(y[i][j][m[0]] for j in range(k)))
        if key not in base: base[key]=(Fr(r.choice([0,1,1,2,4,8])),[r.choice([Fr(1,4),Fr(1,2),Fr(1)]) for _ in range(K)],[r.choice([1,l]) for _ in range(K)])
        return base[key]
    def step(s,i):
        c,m=s;k=c[i];b,h,u=own(i,k,m); f=b
        for j in range(K):
            if j!=i and c[j]>0: f*=h[j]**c[j]
        if l>1:
            if any(c[j]>0 and u[j]>1 for j in range(K) if j!=i): f=min(f*l,8*l)
        tot=sum(w[o] for o in m); c2=c[:i]+(min(k+1,D),)+c[i+1:]; g={}
        for o in m: g.setdefault(y[i][k][o],[]).append(o)
        return f,[(sum(w[o] for o in v)/tot,(c2,tuple(v))) for v in g.values()]
    return Solver(((0,)*K,tuple(range(M))),K,step)
# raised at most l: h<=1 lowers further with more practice, factor l enters once -> drift l
for l in (1,2,5):
    W=0
    for it in range(1200):
        K,M,D,N=r.randint(2,4),r.randint(3,7),r.randint(1,2),r.randint(2,8)
        s=prob(K,M,D,l); b=s.bayes(s.start,N); g=s.greedy(s.start,N,True)
        assert b<=g<=4*l*b
        if b>0: W=max(W,g/b)
    print('drift',l,'worst rule/bayes',float(W),flush=True)
for V in (1,3):
  for N in (2,5,10,40,160):
    def step(s,i,V=V):
        if s=='bad': return Fr(V),[(Fr(1),'bad')]
        if s=='ok': return Fr(0),[(Fr(1),'ok')]
        if s=='safe': return Fr(0),([(Fr(1,2),'safe'),(Fr(1,2),'bad')] if i==0 else [(Fr(1),'safe')])
        return (Fr(1),[(Fr(1,2),'ok'),(Fr(1,2),'bad')]) if i==0 else (Fr(3),[(Fr(1),'safe')])
    s=Solver('new',2,step); print('wreck V',V,'N',N,'bayes',float(s.bayes('new',N)),'price rule',float(s.greedy('new',N)))

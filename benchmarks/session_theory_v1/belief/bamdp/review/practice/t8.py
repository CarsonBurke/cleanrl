"""BamdpPracticeLinked: restart (reset button, fee e), never_back, against exact optima. State: (weights, integer posterior)."""
import random,sys
from math import gcd
from solve import *
def norm(v):
    g=0
    for a in v: g=gcd(g,a)
    return tuple(a//g for a in v)
def learner(prior,x0,I,c,q,move):
    """c[i][x], q[i][x][th] = integer weights over outcomes summing to 4, move[i][x][o]"""
    def step(s,i):
        x,p=s; t=sum(p); out=[]
        for o in range(len(q[i][x][0])):
            v=tuple(a*q[i][x][th][o] for th,a in enumerate(p)); m=sum(v)
            if m: out.append((Fr(m,4*t),(move[i][x][o],norm(v))))
        return c[i][x],out
    return Solver((x0,norm(prior)),I,step)
def withreset(prior,x0,I,c,q,move,e):
    c2=[c[i] for i in range(I)]+[[c[i][x0]+e]*len(c[i]) for i in range(I)]
    q2=[q[i] for i in range(I)]+[[q[i][x0]]*len(c[i]) for i in range(I)]
    m2=[move[i] for i in range(I)]+[[move[i][x0]]*len(c[i]) for i in range(I)]
    return learner(prior,x0,2*I,c2,q2,m2)
def count(s,x,n,eager,ls):
    """the same agent as s.greedy, but adding ls(i)"""
    M={}
    def start(x,n):
        if n==0: return 0
        if (x,n) in M: return M[x,n]
        A=s.price(x,n,eager)[1]
        def go(x,n,root=False):
            if n==0: return 0
            a=A['root'] if root else A[x,n]
            if a is None: return start(x,n)
            return ls(a)+sum(p*go(z,n-1) for p,z in s.step(x,a)[1])
        r=go(x,n,True); M[x,n]=r; return r
    return start(x,n)
def dist(r,O):
    v=[0]*O
    for _ in range(4): v[r.randrange(O)]+=1
    if r.random()<.5: v=[0]*O; v[r.randrange(O)]=4
    return v
def rnd(r):
    T,W,I,O=r.randint(1,3),r.randint(2,4),r.randint(2,3),2
    return dict(prior=[r.randint(1,4) for _ in range(T)],x0=0,I=I,c=[[Fr(r.choice([0,0,1,1,2,5,20])) for _ in range(W)] for _ in range(I)],
      q=[[[dist(r,O) for _ in range(T)] for _ in range(W)] for _ in range(I)],move=[[[r.randrange(W) for _ in range(O)] for _ in range(W)] for _ in range(I)]),Fr(r.choice([0,1,1,2,5]),r.choice([1,2,4])),r.randint(2,6)
def up(r):
    T,W,I,O=r.randint(1,3),r.randint(2,4),r.randint(2,3),3
    c=[];q=[];mv=[]
    for i in range(I):
        base=[dist(r,O) for _ in range(T)]; thr=[0]+[r.randrange(W+1) for _ in range(O-1)]
        g0=r.randint(0,1); gain=[g0]+[g0+r.randint(0,2) for _ in range(O-1)]
        qi=[];mi=[]
        for x in range(W):
            row=[]
            for th in range(T):
                v=[0]*O
                for o in range(O): v[o if x>=thr[o] else 0]+=base[th][o]
                row.append(v)
            qi.append(row); mi.append([min(W-1,x+gain[o]) for o in range(O)])
        q.append(qi);mv.append(mi); c.append([Fr(r.choice([0,1,1,2,5,20])) for _ in range(W)])
        if r.random()<.6: c[-1].sort(reverse=True)
    l=Fr(1);d=Fr(0)
    for ci in c:
        for a in range(W):
            for b in range(a,W):
                if ci[a]>0: l=max(l,ci[b]/ci[a])
                else: d=max(d,ci[b])
    return dict(prior=[r.randint(1,4) for _ in range(T)],x0=0,I=I,c=c,q=q,move=mv),l,d,r.randint(2,6)
if __name__=='__main__':
    seed=int(sys.argv[1]); r=random.Random(seed); n=int(sys.argv[2])
    a=b=mc=0; wide=0
    for it in range(n):
        P,e,N=rnd(r); s=withreset(**P,e=e); opt=s.bayes(s.start,N)
        for eager in (True,False):
            g=s.greedy(s.start,N,eager); assert opt<=g<=4*(opt+e),(P,e,N)
            if opt+e>0: a=max(a,g/(opt+e))
            if opt>0: b=max(b,g/opt)
        if e>0 and it%5==0: mc=max(mc,count(s,s.start,N,True,lambda i:int(i>=P['I'])))
    print('restart',n,'worst rule/(opt+e)',float(a),'worst rule/opt',float(b),'most resets by the rule (mean)',float(mc),flush=True)
    m={1:0,2:0}; w=0
    for it in range(n):
        P,l,d,N=up(r); s=learner(**P); opt=s.bayes(s.start,N)
        for eager in (True,False):
            g=s.greedy(s.start,N,eager); assert opt<=g<=4*(l*opt+N*d),(P,l,d,N)
            if opt>0:
                if l==1 and d==0: m[1]=max(m[1],g/opt)
                else: m[2]=max(m[2],g/opt)
            if l*opt+N*d>0: w=max(w,g/(l*opt+N*d))
    print('never_back',n,'worst rule/opt with l=1,d=0:',float(m[1]),' other l,d:',float(m[2]),' worst rule/(l opt+N d):',float(w),flush=True)

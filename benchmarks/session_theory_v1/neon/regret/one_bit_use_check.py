"""Item 240. Every one-bit program on Astra's body (D=2, rho=1), by exact search over T questions. Bit b, fresh signs X1,X2: R=f(b,X);
query J fair, Y=X_J if J is the useful one else a fair coin; act a=+-1 from (R,J) gets aY; next bit g(R,J,Y). Clock allowed.
State of the search: (P(b=1|A),P(b=1|B)); value by recursion over reachable states. Claim: least loss T/6+(1-4^-T)/9 against told pay 1/2."""
import itertools
from fractions import Fraction as F
from functools import lru_cache
X=list(itertools.product((-1,1),repeat=2)); fs=list(itertools.product((0,1),repeat=8)); gs=list(itertools.product((0,1),repeat=8))
def step(p,f):
    out=[]
    for g in(0,1):
        q={}
        for b in(0,1):
            pb=p[g] if b else 1-p[g]
            if pb==0: continue
            for i,x in enumerate(X):
                R=f[4*b+i]
                for J in(0,1):
                    for Y in(-1,1):
                        w=(F(1) if x[J]==Y else F(0)) if J==g else F(1,2)
                        if w: k=(R,J,Y); q[k]=q.get(k,0)+pb*w/8
        out.append(q)
    return out
keys=[(R,J,Y) for R in(0,1) for J in(0,1) for Y in(-1,1)]
@lru_cache(None)
def V(p,T):
    if T==0: return F(0)
    seen={}
    for f in fs:
        qa,qb=step(p,f); t=tuple((qa.get(k,F(0)),qb.get(k,F(0))) for k in keys); 
        if t in seen: continue
        pay=sum(abs(sum((t[i+1][g]-t[i][g]) for g in(0,1)))/2 for i in(0,2,4,6)); seen[t]=pay
    if T==1: return max(seen.values())
    best=F(0)
    for t,pay in seen.items():
        nx={tuple(sum(t[i][g] for i in range(8) if m[i]) for g in(0,1)) for m in gs}
        if pay+F(T-1,2)<=best: continue
        for n in nx:
            n=min(n,(1-n[0],1-n[1])); n=min(n,(n[1],n[0])); best=max(best,pay+V(n,T-1))
    return best
for T in(1,2): print(T,'least loss',F(T,2)-V((F(0),F(0)),T),'claim',F(T,6)+(1-F(1,4**T))/9,flush=True)

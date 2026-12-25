"""Exact expected loss of belief-only rules on small worlds. State = what is still unknown; it never moves by itself."""
import itertools, functools, json, sys
import numpy as np
NMAX=1<<14
KS=range(0,15)            # horizon scales 2^k
W_eq=np.ones(len(KS))/len(KS)
W_pr=np.array([1/((k+1)*(k+2)) for k in KS])

def solve(start, acts):
    """acts(s) -> list of (cost, next state). Deterministic moves (a dig always shows a fair bit, so the belief's shape moves surely)."""
    order=[];seen=set()
    def dfs(s):
        seen.add(s)
        for c,t in acts(s):
            if t not in seen: dfs(t)
        order.append(s)
    sys.setrecursionlimit(10**6); dfs(start)       # successors first (self loops allowed)
    # finite horizon Bayes optimum V[s][n], discounted value and its first action per scale, first action per finite horizon 2^k
    V={s:np.zeros(NMAX+1) for s in order}
    first={}
    for n in range(1,NMAX+1):
        for s in order:
            V[s][n]=min(c+V[t][n-1] for c,t in acts(s))
    for s in order:
        first[s]=[int(np.argmin([c+V[t][2**k-1] for c,t in acts(s)])) for k in KS]
    D={}; dfirst={}
    for k in KS:
        g=1-2.0**-k
        for s in order:
            best=None
            for i,(c,t) in enumerate(acts(s)):
                v=c/(1-g) if t==s else c+g*D[k,t]
                if best is None or v<best[0]-1e-15: best=(v,i)
            D[k,s]=best[0]; dfirst.setdefault(s,[]).append(best[1])
    return order,V,first,dfirst

def play(order,acts,p):
    U={s:np.zeros(NMAX+1) for s in order}
    for s in order:
        A=acts(s); stay=sum(q for q,(c,t) in zip(p[s],A) if t==s)
        inc=sum(q*c for q,(c,t) in zip(p[s],A))+sum(q*U[t] for q,(c,t) in zip(p[s],A) if t!=s)
        u=0.0; out=U[s]; inc=np.broadcast_to(inc,(NMAX+1,))
        for n in range(1,NMAX+1):
            u=inc[n-1]+stay*u; out[n]=u
    return U

def shares(first,acts,w):
    p={}
    for s,f in first.items():
        A=acts(s); m=np.zeros(len(A))
        for k,i in enumerate(f): m[i]+=w[k]
        l=np.array([c for c,_ in A])
        free=[i for i in range(len(A)) if m[i]>0 and l[i]==0]
        if free: q=np.zeros(len(A)); q[free[0]]=1
        else: q=np.where(m>0,m/np.where(l>0,l,1),0); q/=q.sum()
        p[s]=q
    return p
def lots(first,acts,w):
    p={}
    for s,f in first.items():
        q=np.zeros(len(acts(s)))
        for k,i in enumerate(f): q[i]+=w[k]
        p[s]=q/q.sum()
    return p
def report(name,start,acts,extra=None):
    order,V,first,dfirst=solve(start,acts)
    heavy=np.array([2.0**-k for k in KS])       # P(n >= x) ~ 1/x
    slow=np.array([1/(k+1)**2 for k in KS])     # P(n >= x) ~ 1/log x
    R={}
    for nm,p in [('lots 1/x',lots(first,acts,heavy)),('lots 1/log',lots(first,acts,slow)),('shares equal',shares(dfirst,acts,W_eq)),('shares proved',shares(dfirst,acts,W_pr))]+([('targets',extra)] if extra else []):
        U=play(order,acts,p)[start]; v=V[start][1:]; r=np.where(v>0,U[1:]/np.where(v>0,v,1),1)
        i=int(np.argmax(r)); R[nm]=(round(float(r[i]),3),i+1)
    print(name,json.dumps(R),flush=True)

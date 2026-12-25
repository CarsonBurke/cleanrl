"""Independent rested arms. Each arm: finite mixture of courses, pay p[c][k], symbol o[c][k], constant after k>=D (no news after D).
Exact Bayes loss over N episodes against level c(w)=best pay of any visit in the world, versus the index rule at b=N/(N+1), Thompson-free.
Also: discounted check that the index rule attains the discounted optimum."""
import sys,random,math,itertools
from functools import lru_cache
def solve(arms,N,b,mode,D):
    # arms: list of (probs, pays, syms); loss reference handled by constant: E level
    K=len(arms)
    def mass(i,S): return sum(arms[i][0][c] for c in S)
    def pay(i,S,k): k=min(k,D); return sum(arms[i][0][c]*arms[i][1][c][k] for c in S)/mass(i,S)
    def nxt(i,S,k):
        if k>=D: return [(1.,S)]
        d={}
        for c in S: d.setdefault(arms[i][2][c][k],[]).append(c)
        m=mass(i,S); return [(mass(i,v)/m,tuple(v)) for v in d.values()]
    @lru_cache(None)
    def w(i,S,k,l):  # stopping value max(0, ...) for pay minus l
        if k>=D: return max(0.,(pay(i,S,k)-l)/(1-b))
        return max(0.,pay(i,S,k)-l+b*sum(q*w(i,T,k+1,l) for q,T in nxt(i,S,k)))
    @lru_cache(None)
    def g(i,S,k):
        # exact by Dinkelbach: l <- best ratio of stretch chosen at l
        l=pay(i,S,k)
        for _ in range(60):
            n,d=stretch(i,S,k,l,True); r=n/d
            if r<=l+1e-13: break
            l=r
        return l
    def stretch(i,S,k,l,first=False):
        if k>=D:
            return (pay(i,S,k)/(1-b),1/(1-b)) if first or pay(i,S,k)>l else (0.,0.)
        if not first and w(i,S,k,l)<=0: return (0.,0.)
        n,d=pay(i,S,k),1.
        for q,T in nxt(i,S,k):
            a,e=stretch(i,T,k+1,l); n+=b*q*a; d+=b*q*e
        return n,d
    def step(x,i):
        S,k=x[i]; k2=min(k+1,D)
        return [(q,x[:i]+((T,k2),)+x[i+1:]) for q,T in nxt(i,S,k)]
    x0=tuple((tuple(range(len(a[0]))),0) for a in arms)
    @lru_cache(None)
    def V(x,n): return 0. if n==0 else max(pay(i,*x[i])+sum(q*V(y,n-1) for q,y in step(x,i)) for i in range(K))
    @lru_cache(None)
    def I(x,n):
        if n==0: return 0.
        i=max(range(K),key=lambda j:round(g(j,*x[j]),11)); return pay(i,*x[i])+sum(q*I(y,n-1) for q,y in step(x,i))
    @lru_cache(None)
    def Vd(x,n,): return 0. if n==0 else max(pay(i,*x[i])+b*sum(q*Vd(y,n-1) for q,y in step(x,i)) for i in range(K))
    @lru_cache(None)
    def Id(x,n):
        if n==0: return 0.
        i=max(range(K),key=lambda j:round(g(j,*x[j]),11)); return pay(i,*x[i])+b*sum(q*Id(y,n-1) for q,y in step(x,i))
    if mode=="disc": return Vd(x0,150),Id(x0,150)
    lev=0.
    for cs in itertools.product(*[range(len(a[0])) for a in arms]):
        p=math.prod(arms[i][0][c] for i,c in enumerate(cs)); lev+=p*max(max(arms[i][1][c]) for i,c in enumerate(cs))
    return N*lev-V(x0,N),N*lev-I(x0,N)
def rnd(R,D,mono):
    m=R.choice([1,2,2,3]); pr=[R.random()**2+.01 for _ in range(m)]; s=sum(pr); pr=[a/s for a in pr]
    P=[]
    for _ in range(m):
        v=[R.choice([0,R.random(),1]) for _ in range(D+1)]; P.append(sorted(v) if mono else v)
    return pr,P,[[R.choice([0,1]) for _ in range(D)] for _ in range(m)]
def mutate(R,arms,D,mono):
    A=[(list(a[0]),[list(p) for p in a[1]],[list(o) for o in a[2]]) for a in arms]; i=R.randrange(len(A))
    if R.random()<.15: A[i]=rnd(R,D,mono); return A
    a=A[i]; c=R.randrange(len(a[0])); u=R.random()
    if u<.3: a[0][c]*=math.exp(R.gauss(0,1)); s=sum(a[0]); a=(list(q/s for q in a[0]),a[1],a[2])
    elif u<.8:
        k=R.randrange(D+1); v=min(1,max(0,a[1][c][k]+R.gauss(0,.2)*R.random())); a[1][c][k]=v
        if mono: a[1][c][:]=[min(z,v) if q<k else max(z,v) if q>k else v for q,z in enumerate(a[1][c])]
    else: k=R.randrange(D); a[2][c][k]^=1
    A[i]=a; return A
if __name__=="__main__":
    mono=sys.argv[1]=="mono"; seed=int(sys.argv[2]); T=float(sys.argv[3]); R=random.Random(seed); import time; t0=time.time()
    worst=0
    for _ in range(60):
        D=3; arms=[rnd(R,D,mono) for _ in range(3)]; v,i=solve(arms,0,.8,"disc",D); worst=max(worst,v-i)
    print("discounted: largest Bayes minus index value over 60 random worlds",worst,flush=True)
    best=(0,)
    while time.time()-t0<T:
        D=R.choice([2,3,4,6]); N=R.choice([2,3,4,6,8,10]); K=R.choice([2,3]); arms=[rnd(R,D,mono) for _ in range(K)]; cur=0
        for _ in range(250):
            B=mutate(R,arms,D,mono); v,i=solve(B,N,N/(N+1),"N",D); r=i/v if v>1e-7 else (1 if i<1e-7 else 1e9)
            if r>=cur: cur,arms=r,B
            if time.time()-t0>T: break
        if cur>best[0]: best=(cur,N,arms); print(round(cur,4),N,D,K,flush=True)
    print(best)

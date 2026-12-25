"""Exact finite ladder with the theorem's own pay table (top - price seen), prior after places<t ruled out: rule of belief_only_ratio vs best agent, horizons up to Q lam^M.
Own code from the Lean definitions; high precision floats."""
import sys
from mpmath import mp, mpf, matrix
mp.prec=int(sys.argv[4]) if len(sys.argv)>4 else 2000
L,M,lam=map(int,sys.argv[1:4])
acts=[None]+[(h,j) for h in range(L) for j in range(M) if j*4**h<M]
def price(a,i):
    if a is None: return 1 if i<M else 0
    h,j=a
    if i>=M: return 2**h
    if i<j*4**h: return 2**(L+1)*lam**(i+1)
    if i<(j+1)*4**h: return 0
    return 2**h+1
up=lambda a: 0 if a is None else (a[1]+1)*4**a[0]
odds=lambda i: mpf(1)/mpf(lam)**(i+1) if i<M else mpf(1)
toll={(t,a):sum(odds(i)*price(a,i) for i in range(t,M+1)) for t in range(M+1) for a in acts}
nxt=lambda t,a: min(M,max(t,up(a)))
# when a dig shows a treasure at i the best act for that world loses 0, so rule and best agent lose nothing afterwards: only the 'nothing found' branch is followed.
def disc(k):
    r=mpf(2)**-k; F=[0]*(M+1); A=[0]*(M+1)
    for t in range(M,-1,-1):
        b=None
        for a in acts:
            n=nxt(t,a); v=toll[t,a]/r if n==t else toll[t,a]+(1-r)*F[n]
            if b is None or v<b: b=v;A[t]=a
        F[t]=b
    return A
import math
MODE=sys.argv[5] if len(sys.argv)>5 else 'proved'
def wt(k):
    if MODE=='equal': return mpf(1)/(KM+1)
    if MODE=='block':
        j=(k+1).bit_length()-1
        if k==KM: return mpf(2**(j+1)-1-k)/(2**j*(j+1)*(j+2))+mpf(1)/(j+2)
        return mpf(1)/(2**j*(j+1)*(j+2))
    return mpf(1)/((k+1)*(k+2)) if k<KM else mpf(1)/(k+1)
KM=int(M*math.log2(lam))+int(math.log2(lam))+6
sh=[{} for _ in range(M+1)]
for k in range(KM+1):
    A=disc(k); w=wt(k)
    for t in range(M+1): sh[t][A[t]]=sh[t].get(A[t],0)+w
q=[]
for t in range(M+1):
    z=[a for a in sh[t] if toll[t,a]==0]
    if z: q.append({z[0]:mpf(1)}); continue
    d={a:w/toll[t,a] for a,w in sh[t].items()}; s=sum(d.values()); q.append({a:x/s for a,x in d.items()})
# expected loss over 2^m episodes: S_{2n}=S_n+P^n S_n
def dbl(q):
    P=matrix(M+1,M+1); S=matrix(M+1,1)
    for t in range(M+1):
        for a,p in q[t].items(): P[t,nxt(t,a)]+=p; S[t]+=p*toll[t,a]
    yield 0,S
    m=0
    while True:
        S=S+P*S; P=P*P; m+=1; yield m,S
def bestV(m):   # digs first, then idle: exact up to the few episodes spent digging (over-counts idling, so the ratio is understated)
    N=mpf(2)**m; V=[0]*(M+1)
    for t in range(M,-1,-1):
        V[t]=min([N*toll[t,None]]+[toll[t,a]+V[nxt(t,a)] for a in acts if nxt(t,a)>t])
    return V
mx=(0,);rb=(0,)
for m,S in dbl(q):
    if m>KM-6: break
    V=bestV(m)
    for t in range(M):
        r=S[t]/V[t]; mx=max(mx,(float(r),m,t)); rb=max(rb,(float(r/(6*(m+1)*(m+2))),m,t))
print(f"L {L} M {M} lam {lam}: {MODE} shares, worst ratio {mx[0]:.4f} at N=2^{mx[1]} from place {mx[2]}; worst ratio/bound {rb[0]:.5f} at N=2^{rb[1]}")

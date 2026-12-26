"""coins against coins_must, as stated."""
import math
def tell(n,I,u,C): return min(n+1,(math.log(C)+u)/I)
def nats(q,p): return q*math.log(q/p)+(1-q)*math.log((1-q)/(1-p))
def upper(K,n,N,a,I,u,G):
    T=lambda C:tell(n,I,u,C); lim=max(1,a*(N+1)*(K+1)/(1-a))
    one=(K+1)*T(N)*math.exp((n+1)/N)
    return (K-G)*T(lim)+G*(n+1+math.exp((n+1)/N)*(n+1)+one+a), G*one
def lower(K,n,N,a,I):
    lo,hi=1e-12,a*N
    for _ in range(200):
        R=(lo+hi)/2
        need=(1-a)*K*min(n/2,(math.log(a*N/(2*R))/2-math.exp(-1))/I)
        lo,hi=(R,hi) if need>R else (lo,R)
    return lo
a=.5
def bias(I):   # symmetric coin 1/2+d (dud) , 1/2-d (good) with nats = I
    lo,hi=0,.4999999
    for _ in range(100):
        d=(lo+hi)/2
        if nats(.5+d,.5-d)<I: lo=d
        else: hi=d
    return lo
for N in(500,1000,10**5,10**8,10**12):
  for n in(19,49,10**4):
    if n>N: continue
    for I in(.01,.1,1,3):
        d=bias(I); u=math.log((.5+d)/(.5-d)); out=[]
        for K in(1,10,34,100,1000):
            U1,o=upper(K,n,N,a,I,u,1); U0,_=upper(K,n,N,a,I,u,0); R=lower(K,n,N,a,I); Uh,_=upper(K,n,N,a,I,u,max(1,K//2))
            m=max(U0,U1); out.append(f"K{K}: {m:.0f}/{R:.1f}={m/R:.0f} (lo-part {o/m:.2f}; vs aN {min(m,a*N)/R:.1f}; half good {Uh/R:.0f})")
        print(f"N {N:g} n {n} I {I}: "+" | ".join(out))

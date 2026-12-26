"""What small_steps, step, few and spread guarantee, in numbers. K = 1."""
from math import *
# old small_steps: gain >= k*Delta/M - k*(1+2N)K * sum((1+k)^t-1); K=1, Delta = f*N*K (f<=2)
def tail(k,N): return expm1(N*log1p(k))/k - N   # sum_{t<N}((1+k)^t-1)
def old_max(N,M,f):
    # largest k with f*N/M > (1+2N)*tail(k,N)
    lo,hi=1e-300,1.0
    g=lambda k: f*N/M-(1+2*N)*(tail(k,N) if N*k>1e-4 else k*N*(N-1)/2)
    for _ in range(3000):
        mid=sqrt(lo*hi)
        if g(mid)>0: lo=mid
        else: hi=mid
        if hi/lo<1+1e-9: break
    kbest=max((k*g(k),k) for k in [lo*i/200 for i in range(1,200)])
    return lo,kbest[1],kbest[0]/(f*N)
print("old: largest kappa with positive guarantee, best kappa, share of Delta guaranteed; new share at kappa=.01,.1")
for N in (20,500,1000,500000):
    for M in (1,2,10,100):
        for f in (2,.1):
            a,b,c=old_max(N,M,f); print(N,M,f,"%.2e %.2e %.2e | new k/(M+k): %.2e %.2e"%(a,b,c,.01/(M+.01),.1/(M+.1)))
print("old guarantee at kappa in units of N K, Delta=2NK, M=1")
for N in (500,1000,500000):
    for k in (1e-6,1e-5,1e-4,1e-3,1e-2):
        t=(expm1(min(700,N*log1p(k)))/k-N) if N*k>1e-4 else k*N*(N-1)/2
        print(N,k,"%.3g"%((k*2*N-k*(1+2*N)*t)/N))
print("remainders in units of the spread S / of N K: n, kappa: new sqrt, old small_steps term, old step term with D=S")
def rem(n,k):
    x=n*log1p(k*k); return sqrt(max(0,expm1(x)-n*k*k)) if n*k*k>1e-5 else n*k*k/sqrt(2)
for n in (1,20,500,1000,500000):
    for k in (1e-4,1e-3,3e-3,1e-2,.03):
        o=lambda c:c*((expm1(min(700,n*log1p(k)))/k-n) if n*k>1e-4 else k*n*(n-1)/2)*k
        print(n,k,"new %.3g  old/NK %.3g  old D=S %.3g"%(rem(n,k),o((1+2*n)/n),o(1)))
print("best kappa for n acts, if the first order gain is a*kappa*sqrt(n)*S (a = alignment): c=kappa sqrt n; positive while a*c > sqrt(e^{c^2}-1-c^2)")
for a in (1,.3,.1,.03,.01):
    f=lambda c:a*c-sqrt(max(0,expm1(c*c)-c*c))
    lo,hi=1e-3,3
    for _ in range(100):
        m=(lo+hi)/2
        if f(m)>0: lo=m
        else: hi=m
    b=max((f(lo*i/500),lo*i/500) for i in range(1,500)); print(a,"c max %.3f best %.3f gain/S %.4f"%(lo,b[1],b[0]),["%.1e"%(lo/sqrt(n)) for n in (500,1000,500000)])
print("tightness: coins, pay (sum a)^2-N; exact second-order gain vs bound")
for N in (2,10,100,1000):
    for c in (.1,.5,1):
        k=c/sqrt(N)
        # E[prod(1+k a)( W^2-N)] exact = k^2 N(N-1); spread sqrt(2N(N-1))
        print(N,c,"%.4f"%(k*k*N*(N-1)/(sqrt(2*N*(N-1))*sqrt((1+k*k)**N-1-N*k*k))))

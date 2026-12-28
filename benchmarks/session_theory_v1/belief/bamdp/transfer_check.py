# (1) Two-sign ties, greedy, sharp body: does the value read off OTHER ties' lives equal the value of knowing at the stranded one? (2) Gaussian tie: value of a read = integral of (U_mm/2 - U_P).
import numpy as np
r=np.random.default_rng(1); d=.7; L=6; N=4_000_000; S=np.where(r.random(N)<(1+d)/2,1,-1); lo=np.full(N,np.log((1+d)/(1-d))); step=np.log((1+d)/(1-d)); kept=np.ones(N,bool); pay=np.zeros(N)
for t in range(L):
    m=d*np.tanh(lo/2); u=np.where(abs(m)<1e-9,0,m); Z=np.where(r.random(N)<(1+d*S)/2,1,-1); seen=r.random(N)<abs(u)
    if t>=2: pay+=np.where(kept,2*u*Z-u*u,0)
    else: kept&=~seen
    lo+=np.where(seen,Z*step,0)
from functools import lru_cache
@lru_cache(None)
def U(n,k):   # k net reveals from neutral, greedy value
    if n==0: return 0.
    m=d*np.tanh(k*step/2); g=abs(m); a=(1+m)/2; return m*m+(1-g)*U(n-1,k)+g*(a*U(n-1,k+1)+(1-a)*U(n-1,k-1))
x=pay[kept]; print("ties seen blank twice %.4f (formula %.4f); their later pay %.4f +- %.4f; value needed at the stranded tie %.4f; bound n d^4 %.4f"%(kept.mean(),(1-d*d)**2,x.mean(),x.std()/len(x)**.5,U(L-2,1),(L-2)*d**4))
v=.5; gh=np.linspace(-9,9,6001); w=np.exp(-gh*gh/2); w=w/w.sum()  # a grid: 40 Gauss nodes miss the rational dip near m = 0
D=lambda m,P:P*P*m*m/(v+P*m*m); U2=lambda m,P:2*m*m+D(m,P); e=0
for _ in range(100):
    m,P,u=r.normal()*.8,r.uniform(.2,2),r.uniform(.1,1.5); s1=P*P*u*u/(v+P*u*u); left=(w*U2(m+np.sqrt(s1)*gh,P-s1)).sum()-U2(m,P); q,qw=np.polynomial.legendre.leggauss(30); ss=(q+1)/2*s1; h=1e-3
    f=lambda s:(w*(lambda M:(U2(M+h,P-s)-2*U2(M,P-s)+U2(M-h,P-s))/h/h/2-(U2(M,P-s+h)-U2(M,P-s-h))/2/h)(m+np.sqrt(s)*gh)).sum(); e=max(e,abs(left-(qw*[f(s) for s in ss]).sum()*s1/2))
print("Gaussian identity err %.1e"%e)

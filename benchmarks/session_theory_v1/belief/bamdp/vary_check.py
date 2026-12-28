"""HOW_MUCH_TO_VARY.md: shortfall sums against the lower bounds, by exact filtering of simulated lives."""
import numpy as np
def life(c,w,s,T,p0,n=4000,seed=1,burst=False):
    r=np.random.default_rng(seed);z=np.sqrt(p0)*r.standard_normal(n);m=np.zeros(n);p=np.full(n,p0);loss=np.zeros(n);book=np.zeros(n)
    for t in range(T):
        x=np.full(n,np.sqrt(max(s*T**.5-s*s/p0,0)) if t==0 else 0.) if burst else np.sqrt(c*p)*r.standard_normal(n)
        loss+=(m+x-z)**2;book+=p+x*x
        y=x*(z-m)+s*r.standard_normal(n);g=p*x/(p*x*x+s*s);m=m+g*y;p=p*s*s/(p*x*x+s*s)
        z=z+np.sqrt(w)*r.standard_normal(n);p=p+w
    return loss.mean(),book.mean()
s=1.
w=1e-6;T=20000;p0=(2*w*s*s)**(1/3);lb=(T-1)*1.5*p0-s*s/p0
print("moving target, sums over the bound's main term; proved floor",round(lb/(T*1.5*p0),3))
for c in(.125,.25,.5,1,2,4):
    l,b=life(c,w,s,T,p0,1000);print(" c",c,"simulated %.3f filter %.3f small-step formula %.3f"%(l/(T*1.5*p0),b/(T*1.5*p0),(1+c)/c**(1/3)/(1.5*2**(1/3))))
T=20000;p0=1.
print("settled target, sums over 2 s sqrt T")
for c in(.25,.5,1,2,4):
    l,b=life(c,0,s,T,p0,1000);print(" c",c,"simulated %.3f filter %.3f formula %.3f"%(l/(2*T**.5),b/(2*T**.5),(1+c)/(2*c)**.5))
l,b=life(0,0,s,T,p0,1000,burst=True);print(" one early burst: simulated %.3f filter %.3f"%(l/(2*T**.5),b/(2*T**.5)))
r=np.random.default_rng(0);worst=9
for _ in range(2000):
    d=r.integers(1,5);A=r.standard_normal((d,d));W=A@A.T*10**r.uniform(-4,0);P=np.eye(d)*r.uniform(.1,3);P0=P;s2=10**r.uniform(-1,1);tot=0;T=30;k=10**r.uniform(-2,1)
    for t in range(T):
        x=np.linalg.cholesky(P)@r.standard_normal(d)*k*(r.random()<.7);tot+=np.trace(P)+x@x;P=P-np.outer(P@x,P@x)/(s2+x@P@x)+W
    worst=min(worst,tot-((T-1)*1.5*np.cbrt(2*s2*np.linalg.eigvalsh(W)).sum()-s2*np.trace(np.linalg.inv(P0))))
print("matrix bound, least (sum - bound) over 2000 random lives: %.4f"%worst)

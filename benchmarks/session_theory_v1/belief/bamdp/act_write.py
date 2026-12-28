import numpy as np
g=np.random.default_rng(1);P=lambda v:np.clip(v,-1,1)
def case(d,diag=False):
    Q=np.eye(d) if diag else np.linalg.qr(g.normal(size=(d,d)))[0];ev=g.uniform(.05,2,d);H=Q@np.diag(ev)@Q.T;K=ev.max()
    c=g.normal(size=d)*g.choice([.5,3,10]);q=lambda a:H@(c-a);f=lambda a:-(a-c)@H@(a-c)/2
    a=P(c)
    for _ in range(4000):
        b=P(a+q(a)/K)
        if abs(b-a).max()<1e-15:break
        a=b
    return H,K,q,f,a
N=15000
for name,dm,diag,extra in(("coupled, margin exactly n/K",6,0,0),("coupled, larger margin",6,0,1),("uncoupled acts, larger margin",6,1,1),("scalar, larger margin",2,1,1)):
    w=9.;bad=0;rel=9.
    for _ in range(N):
        d=int(g.integers(1,dm));H,K,q,f,s=case(d,diag);n=q(s);n=np.where(abs(s)==1,n,0)
        vs=s+n/K*(1+extra*g.exponential(2,size=d))
        v=g.normal(size=d)*g.choice([.5,2,20]);a=P(v);m=f(s)-f(a);D=P(a+q(a)/K)-a
        x=((v-vs)**2).sum()-((v+D-vs)**2).sum()-m/K
        w=min(w,x);bad+=x<-1e-9
        if m>1e-9:rel=min(rel,(x+m/K)/(m/K))
    print(f"{name}: min slack {w:.2e}, violations {bad}/{N}, least drop/(m/K) {rel:.3f}")
# Astra's counterexample, and slope noise at faces: J alternates 1,1/2; Q=1.5a-a^2/2 on [-1,1]
for sd in(0,.3):
    for nm in("raw","act"):
        z=0.;L=0;half=0;e=np.random.default_rng(5)
        for t in range(20000):
            J=1. if t%2==0 else .5;v=J*z;a=float(P(v));q=1.5-a;L+=.5-(1.5*a-a*a/2-.5) ;qh=q+sd*e.normal()
            z+=J*((a+qh-v) if nm=="raw" else float(P(a+qh))-a)
            if t==9999:half=L
        print("noise",sd,nm,"write: loss first half %.2f, second half %.2f"%(half,L-half),"z",round(z,3))

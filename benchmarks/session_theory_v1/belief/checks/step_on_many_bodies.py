"""Is slope over bend a good step? Exact critics on many small chains of known law.

K only: bend from the first critic. Two critics: the exact second derivative of mean pay.
Share of the best gain on the same line. "act strength" is how sharply acts move landings.
The bend is exact and the step still overshoots once later terms matter.
"""
import numpy as np
rng=np.random.default_rng(2); m=6
def ch(T0,T1,a,k):
    z=T0+k*a[:,None]*T1; z=np.exp(z-z.max(1,keepdims=True)); return z/z.sum(1,keepdims=True)
def pois(P,f):
    mu=np.linalg.lstsq(np.r_[P.T-np.eye(m),np.ones((1,m))],np.r_[np.zeros(m),1.],rcond=None)[0]
    g=mu@f; V=np.linalg.lstsq(np.eye(m)-P,f-g,rcond=None)[0]; return mu,g,V
for k in (.5,1.5,4.):
  for kind in ("d=u/K","d=random up"):
    a1=[];a2=[];up=0;err=[]; worse1=worse2=0; n=400
    for _ in range(n):
        T0,T1=rng.normal(size=(2,m,m)); r0,r1=rng.normal(size=(2,m)); r2=1+rng.random(m); p=rng.normal(size=m)*.5
        R=lambda a:r0+r1*a-r2*a*a/2
        G=lambda w: pois(ch(T0,T1,w,k),R(w))[1]
        P=ch(T0,T1,p,k); mu,g,V=pois(P,R(p))
        h=1e-4
        dP=(ch(T0,T1,p+h,k)-ch(T0,T1,p-h,k))/(2*h); h2=1e-3
        ddP=(ch(T0,T1,p+h2,k)-2*P+ch(T0,T1,p-h2,k))/h2**2
        u=r1-r2*p+dP@V; K=r2-ddP@V
        if kind=="d=u/K": d=u/np.maximum(K,.3)
        else:
            d=rng.normal(size=m); d*=np.sign(mu@(u*d))
        b=u*d; W=pois(P,b)[2]; w=dP@W
        s=mu@b; naive=mu@(-K*d*d); bend=mu@(-K*d*d+2*d*w)
        H=1e-3; tb=(G(p+H*d)-2*g+G(p-H*d))/H**2; err.append(abs(bend-tb)/(abs(tb)+1e-2))
        grid=np.linspace(0,3,121); c=np.array([G(p+t*d) for t in grid])-g; best=c.max()
        if best<1e-6: continue
        f=lambda q: (G(p+min(-s/q,3)*d)-g)/best if q<0 else (G(p+3*d)-g)/best
        a1.append(f(naive)); a2.append(f(bend)); up+=bend>=0
    a1,a2=np.array(a1),np.array(a2)
    print(f"act strength {k} {kind:12s} bend err med {np.median(err):.1e} | share of best gain, median [10%]: K only {np.median(a1):.2f} [{np.quantile(a1,.1):.2f}]  two critics {np.median(a2):.2f} [{np.quantile(a2,.1):.2f}] | loses: {np.mean(a1<0):.2f} {np.mean(a2<0):.2f} | bend up {up/len(a1):.2f}")

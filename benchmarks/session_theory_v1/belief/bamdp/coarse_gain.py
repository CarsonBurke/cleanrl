"""Check: pay lost by writing with a coarse prior covariance l P <= Pt <= u P, against (u-l)^2/(4ul) x the unavoidable Bayes cost. Exact sums, no sampling of outcomes."""
import numpy as np
g=np.random.default_rng(0);worst={}
def rt(M):w,U=np.linalg.eigh(M);return U*np.sqrt(w.clip(0))@U.T
for _ in range(20000):
    d,n,k=g.integers(1,7),g.integers(1,9),g.integers(1,4);X=g.normal(size=(d,d));P=X@X.T+.01*np.eye(d);l,u=[(.5,2.),(.1,10.),(.3,1.)][g.integers(3)]
    U=np.linalg.qr(g.normal(size=(d,d)))[0];e=np.where(g.random(d)<.7,g.choice([l,u],d),g.uniform(l,u,d));R=rt(P);Q=R@(U*e@U.T)@R
    A=g.normal(size=(n,d))*np.exp(g.normal(size=(n,1)));N=np.diag(np.exp(g.normal(size=n)));B=g.normal(size=(k,d));gain=lambda C:C@A.T@np.linalg.inv(A@C@A.T+N)
    S=A@P@A.T+N;G=gain(P);D=B@(gain(Q)-G);lost=.5*np.trace(D@S@D.T);bayes=.5*np.trace(B@(P-G@A@P)@B.T);r=lost/bayes/((u-l)**2/(4*u*l));worst[l,u]=max(worst.get((l,u),0),r)
print('largest (lost / bound) by (l,u); must not pass 1:',{k:round(float(v),4) for k,v in worst.items()})

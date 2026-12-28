"""Astra's scale-free writer for one bounded act: a=clip(J.w/lam). Vote with row B=[J,-a], label q (slope read at a); no vote if a is on a face and q points out.
(w,lam)=argmin sum (B x - q)^2, lam>=0. No rate, no bend."""
import numpy as np
P=lambda v:float(np.clip(v,-1,1))
class Fit:
    def __init__(s,d):s.G=np.zeros((d+1,d+1));s.h=np.zeros(d+1);s.x=np.zeros(d+1);s.lev=0.
    def act(s,J):
        v=J@s.x[:-1];l=s.x[-1];return P(v/l) if l>1e-12 else float(np.sign(v)) if abs(v)>1e-12 else 0.
    def vote(s,J,a,q):
        if abs(a)>=1 and q*a>0:return
        B=np.append(J,-a);s.G+=np.outer(B,B);s.h+=q*B
        Gi=np.linalg.pinv(s.G,rcond=1e-11,hermitian=True);s.lev+=q*q*(B@Gi@B);s.x=Gi@s.h
        if s.x[-1]<0:s.x=np.append(np.linalg.pinv(s.G[:-1,:-1],rcond=1e-11,hermitian=True)@s.h[:-1],0.)
def run(rows,T,sd=0,scale=1.,seed=0):
    e=np.random.default_rng(seed);f=Fit(len(np.atleast_1d(rows[0][0])));L=[];A=[]
    for t in range(T):
        J,c=rows[t%len(rows)];J=np.atleast_1d(J).astype(float);a=f.act(J);A.append(a);b=P(c)
        L.append(((a-c)**2-(b-c)**2)/2);f.vote(J,a,scale*(c-a+sd*e.normal()))
    return np.array(L),np.array(A)
cases={"wants 1.5 and 0, one shared act":[(1,1.5),(1,0.)],"wants +-1/2":[(1,.5),(1,-.5)],"strengths 1, 1/2, both want 1.5":[(1,1.5),(.5,1.5)]}
for n,r in cases.items():
    zz=np.linspace(-6,6,24001);best=np.mean([((np.clip(j*zz,-1,1)-c)**2-(P(c)-c)**2)/2 for j,c in r],0).min()
    for sd in(0,.3,1.):
        L,_=run(r,4000,sd);print(f"{n} | noise {sd} | best shared {best:.5f} | second half {L[2000:].mean():.5f} | total above best {L.sum()-4000*best:.2f}")
A1=run(cases["wants 1.5 and 0, one shared act"],300,.3,1.)[1];A2=run(cases["wants 1.5 and 0, one shared act"],300,.3,1e4)[1];print("acts unchanged when all pay is scaled by 1e4:",abs(A1-A2).max())
g=np.random.default_rng(1);w=9.;worst=0
for k in range(150):                                     # bound: regret <= sum leverage q^2 /(2 kappa), kappa=1, against u feasible at every visit
    d=int(g.integers(1,5));u=g.normal(size=d);f=Fit(d);R=0;T=200
    for t in range(T):
        J=g.normal(size=d);J*=min(1,1/abs(J@u));c=g.normal()*1.5;a=f.act(J);b=J@u;R+=((a-c)**2-(b-c)**2)/2;f.vote(J,a,c-a)
    w=min(w,f.lev/2-R);worst=max(worst,R)
print("random features and wants: least (bound - regret) %.3f, largest regret %.2f in 200 turns"%(w,worst))
def rot(T):
    f=[Fit(2),Fit(2)];L=0;o=[]
    for t in range(T):
        th=np.log(t+1);c,s=np.cos(th),np.sin(th)
        for i,J in enumerate((np.array([c,-s]),np.array([s,c]))):
            a=f[i].act(J);L+=(1-a)*(2-(1+a)/2);f[i].vote(J,a,2-a)
        if t+1 in(100,1000,10000):o.append(round(L,2))
    return o
print("rotation, loss at 1e2,1e3,1e4 (needs different weights as it turns)",rot(10000))

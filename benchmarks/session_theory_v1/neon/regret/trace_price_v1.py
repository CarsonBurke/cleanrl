"""367: which distinctions must a memory keep, when what counts is how one's own acts change average pay?
z(s) = expected credit trace on arriving at s (summed scores of own past acts; centred), x = pay - rho + h(next) - h(here) under the merged memory's own fitted h: per act where it meets the score, its mean at s where it meets z.
Claim: the pay slope is E[(z+score) x] for ANY h, so merging places changes the learnt slope by exactly  sum over cells of  sum_s d(s) (z(s) - mean z) x(s),  for a pair  uv/(u+v) (z1-z2)(x1-x2).
Bodies: random (default), or argument w: place = (part the acts move, 3) x (weather no act moves, 3), pay = random by place and act + W x weather pay.
Guess for w before running: the price merges weather for nearly nothing; forecast alone keeps weather and merges what the acts move, error at least 10x, more with W.
Exact sums on random bodies (7 places, 2 acts, softmax policy, all 21 pair merges).  Compared: which merge is best by the price, by forecast difference alone, by trace difference alone.
Guess before running: identity to 1e-10; the forecast-only choice has at least twice the slope error of the best merge in the median body."""
import sys, numpy as np
from itertools import combinations
g=np.random.default_rng(1); W=float(sys.argv[1]) if len(sys.argv)>1 else None; S,A,B=(7 if W is None else 9),2,400; worst=0.; R={k:[] for k in("price","forecast","trace","random")}
for b in range(B):
    P=g.dirichlet(np.full(S,.4),size=(S,A)); r=g.normal(size=(S,A)); th=g.normal(size=S); p1=1/(1+np.exp(-th)); pi=np.stack([1-p1,p1],1); psi=np.stack([-p1,1-p1],1)   # score wrt th[s]
    if W is not None:
        c=g.dirichlet(np.full(3,.4),size=(3,A)); e=g.dirichlet(np.full(3,.4),size=3); P=np.einsum('cad,we->cwade',c,e).reshape(9,A,9); r=r+W*np.tile(g.normal(size=3),3)[:,None]
    Pp=np.einsum('sa,sat->st',pi,P); d=np.linalg.lstsq(np.vstack([Pp.T-np.eye(S),np.ones(S)]),np.r_[np.zeros(S),1],rcond=None)[0]; rb=(pi*r).sum(1); rho=d@rb
    def fit(cell):                                                       # settled average-pay fit with one number per cell
        k=cell.max()+1; F=np.eye(k)[cell]; M=F.T@(d[:,None]*(F-Pp@F)); return F@np.linalg.lstsq(M,F.T@(d*(rb-rho)),rcond=None)[0]
    def slope(h): q=r-rho+P@h-h[:,None]; return d*(pi*psi*q).sum(1), (pi*q).sum(1)
    true,_=slope(fit(np.arange(S)))
    src=np.einsum('s,sa,sa,sat->ts',d,pi,psi,P)/d[:,None]                # E[score of the act just taken | arrive at t], per parameter
    back=(d[:,None]*Pp).T/d[:,None]; z=np.linalg.lstsq(np.vstack([np.eye(S)-back,d]),np.vstack([src,np.zeros(S)]),rcond=None)[0]
    E=[];fo=[];tr=[]
    for i,j in combinations(range(S),2):
        c=np.arange(S); c[j]=i; c=np.unique(c,return_inverse=True)[1]; got,x=slope(fit(c)); w=d[i]*d[j]/(d[i]+d[j]); price=w*(z[i]-z[j])*(x[i]-x[j])
        worst=max(worst,abs(true-got-price).max()); E.append(np.linalg.norm(price)); fo.append(w*(x[i]-x[j])**2); tr.append(w*((z[i]-z[j])**2).sum())
    E=np.array(E); n=np.linalg.norm(true); R["price"].append(E.min()/n); R["forecast"].append(E[np.argmin(fo)]/n); R["trace"].append(E[np.argmin(tr)]/n); R["random"].append(E.mean()/n)
print(f"identity worst gap {worst:.1e} over {B*21} merges")
for k,v in R.items(): print(f"{k:9s} slope error / slope: median {np.median(v):.4f}  mean {np.mean(v):.4f}  worst tenth {np.quantile(v,.9):.4f}")
print("done",flush=True)

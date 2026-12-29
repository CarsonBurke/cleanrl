"""Item 198: is 1/(4d-2) the largest safe rate of the delayed pool? Exact sums, no cancellation.
1. Two constant readers (1-e with mass 1-p, 1 with mass p), pay 0: worst excess over bill, less 1.
2. Two equal readers trading places in blocks of m: excess a turn over e^2 against its formula.
Both should stay <= 0 at 1x (up to the block term) and turn positive just above it."""
import numpy as np
from math import log1p
# exact per-row excess, no cancellation: pool = 1-e+e*w ; excess row = 2(1-e)e w + e^2 w^2
def r(d,eta,e,p):
    D=2*e-e*e; T=int(45/(eta*D))+d
    n=np.maximum(np.arange(T)-d+1,0); q=p*np.exp(-eta*D*n); w=q/(1-p+q)
    return np.sort(2*(1-e)*e*w+e*e*w*w).sum()/(-log1p(-p)/eta)
es=np.geomspace(1e-4,.9,60)
for d in (1,2,4,8,20):
    print(d,*[f"{f}x:"+f"{max((r(d,f/(4*d-2),e,p)-1,round(e,4),p) for e in es for p in (1e-9,1e-5,1e-3,.03,.3))}" for f in (.9,1,1.01,1.1)])

def ex(d,eta,m,e,P=40):
    s=np.tile(np.r_[np.ones(m),-np.ones(m)],P); R=np.r_[0,s.cumsum()]
    idx=np.maximum(np.arange(1,len(s)+1)-d,0); b=1-e/2
    q=-e*s/2*np.tanh(eta*b*e*R[idx]); x=2*b*q+q*q-e*e/4   # excess over a reader's period-mean loss
    return x[2*m:].mean()/e**2
for d in (1,2,10):
    for f in (.95,1,1.05,1.2):
        eta=f/(4*d-2); m=400*d
        print(d,f, [f"{ex(d,eta,m,e):+.5f}" for e in (1e-3,1e-4,1e-5)], f"formula {eta*(d-.5-d*(d-1)/m)-.25:+.5f}")

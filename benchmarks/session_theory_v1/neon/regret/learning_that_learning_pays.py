"""Item 210. M questions in one life. At each a fair luck X_i says whether it is tried; a try shows whether it is any use
(chance p, the same for all questions, unknown at birth) and useful ones pay k later in all. So X_i acts only by what it
teaches. True effect on the total: (X_i - 1/2) k p. Reader starts from an even belief on p in [0,1] and learns p from
its own earlier tries. Exact expected squared error of all M effects against a reader told p, vs saying 'no effect'."""
import numpy as np
from math import comb,log
def err(p,m):                      # E (phat - p)^2 after m fair chances to try; tries ~ Bin(m,1/2)
    j=np.arange(m+1); lw=np.array([log(comb(m,i)) for i in j])-m*log(2); w=np.exp(lw)
    return (w*((j*p*(1-p)+(1-2*p)**2)/(j+2)**2)).sum()
print(" p     M   learnt  no-effect  ratio   (units k^2/4)")
for p in (.05,.3,.7):
    c=np.cumsum([err(p,m) for m in range(1000)])
    for M in (10,100,1000): print(f"{p:.2f} {M:5d} {c[M-1]:7.3f} {M*p*p:9.2f} {M*p*p/c[M-1]:7.1f}   2p(1-p)ln M = {2*p*(1-p)*log(M):.2f}")

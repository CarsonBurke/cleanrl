# Astra's partial sharing: one shared slope R, pairs Y=RX+Z. (a) smooth pay exp(-(Y-a)^2/2): total loss against knowing R, R~N(0,1).
# (b) R=+-1/sqrt(N), guess the sign of Y. Averages over the law of X (chi-square sums) by plain sampling of the named law.
import numpy as np
from scipy.stats import norm
r=np.random.default_rng(1)
S=np.zeros(4000); tot=0; out={}
for n in range(1,10001):
    X=r.standard_normal(4000); tot+=(1/np.sqrt(2)-1/np.sqrt(2+X*X/(1+S))).mean(); S+=X*X; out[n]=tot
ns=(10,100,1000,10000); print('(a) loss',*['N=%d %.3f'%(n,out[n]) for n in ns],'| added per factor 10: %.3f, predicted %.3f'%(out[10000]-out[1000],np.log(10)/4/np.sqrt(2)))
for N in ns:
    S=np.zeros(4000); t=0
    for n in range(N): t+=norm.cdf(-np.sqrt(S/N)).mean(); S+=r.standard_normal(4000)**2
    l=2/np.pi*np.arctan(1/np.sqrt(N))*t; print('(b) N',N,'loss %.3f  loss/sqrt(N) %.3f'%(l,l/np.sqrt(N)))

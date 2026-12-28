import numpy as np
from scipy.stats import norm
xg,wg=np.polynomial.legendre.leggauss(400);s=.1
for m in(.8,.9,.95,1.):
    A=np.r_[-1,xg,1];p=np.r_[norm.cdf((-1-m)/s),wg*norm.pdf((xg-m)/s)/s,norm.sf((1-m)/s)];b=A-(p*A).sum();v=(p*b*b).sum();sc=v**.5;y=b/sc
    o=[1/sc]
    for k in(3,4):
        Z=np.stack([y**i for i in range(k)]);d=np.array([0,1/sc,0,3/sc])[:k];o.append((d@np.linalg.solve((Z*p)@Z.T,d))**.5)
    print(m,*['%.3f'%(q*s) for q in o])

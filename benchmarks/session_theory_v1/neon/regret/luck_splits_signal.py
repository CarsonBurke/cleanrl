"""Item 246. Pay at delays G=b+a z+h(z^2-1)+e, z the known act luck. Claim (h=0): .5 E[(z^2-1)GG']=E[aa'], whatever b and e.
With curvature the extra is E[bh'+hb']+4E[hh']; taking a forecast of b off first removes the first part.
Second part: turns for 2 SE of the square of an effect of 4 (Neon's size) from the spreads of 242: sd of .5(z^2-1)G^2 = 1.22 RMS^2."""
import numpy as np
g=np.random.default_rng(1); n=4*10**6; H=2; u=np.array([1,1])/2**.5; v=np.array([1,-1])/2**.5
for name,A,E in(('effect lasts',u,v),('effect undone',v,u)):
    a=g.standard_normal((n,1))*A; e=g.standard_normal((n,1))*E; z=g.standard_normal((n,1)); b=np.array([1.,.5]); h=.3*A
    for k,G in(('straight',b+a*z+e),('curved',b+a*z+e+h*(z*z-1)),('curved, b off',a*z+e+h*(z*z-1))):
        K=.5*np.einsum('ni,nj->ij',(z*z-1)*G,G)/n; print(f"{name:14s} {k:14s} K read",np.round(K,3).tolist(),' true',np.round(np.outer(A,A),2).tolist())
for k,r in((10,14.2),(30,39.2),(100,114.0),('episode',622.4)): print('delay',k,'turns for 2 SE of the square',int((2*1.2247*r*r/16)**2))
z=g.standard_normal(n); print('sd factor',(.5*(z*z-1)*g.standard_normal(n)**2).std())

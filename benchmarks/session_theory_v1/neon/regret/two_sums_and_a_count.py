"""Item 259, last part (Astra): hidden theta, places x even on (0,1), row pays z(theta-x)_+ + noise. Two running sums and a count v the full record.
n * squared miss at the next place; the full record's posterior mean on a grid. Mean over 4000 bodies."""
import numpy as np
g=np.random.default_rng(1); R=4000; T=3000; th=g.uniform(size=R); W=np.zeros(R); H=np.zeros(R); grid=(np.arange(400)+.5)/400; ll=np.zeros((R,400)); xs=(np.arange(400)+.5)/400
P=np.maximum(grid[:,None]-xs[None],0); tr=np.maximum(th[:,None]-xs[None],0); miss=lambda t:((np.maximum(t[:,None]-xs[None],0)-tr)**2).mean(1); tot=np.zeros(3); p=np.full(R,.5)
for n in range(1,T+1):
    x=g.uniform(size=R); u=np.maximum(th-x,0)+g.standard_normal(R)          # u = z*pay, z a fair sign
    H+=p*p/2+(x<p)*(u-p+x); W+=x**(-1/3)*u; p=np.clip(10*W/(9*n),0,1)**.6; t=np.sqrt(np.clip(2*H/n,0,1)); f=np.maximum(grid[None]-x[:,None],0); ll+=u[:,None]*f-f*f/2
    if n in(10,30,100,300,1000,3000):
        q=np.exp(ll-ll.max(1,keepdims=True)); q/=q.sum(1,keepdims=True); v=[miss(p).mean(),miss(t).mean(),(((q@P)-tr)**2).mean()]; print('n',n,'n x miss: one sum %.2f  two sums %.2f  full record %.2f'%tuple(n*np.array(v)))

"""Item 259, last part (Astra's one-weight case): hidden theta in (0,1), row j pays z_j (theta-x_j)_+ + noise. The exact answers need n numbers of state.
How many matter? Eigenvalues of Cov(phi | rows): share of the answers' remaining response held by the best r numbers, middle over 200 bodies."""
import numpy as np
g=np.random.default_rng(1); th=(np.arange(20000)+.5)/20000
for n in(10,30,100,300,1000):
    x=np.sort((np.arange(n)+.5)/n); F=np.maximum(th[:,None]-x[None],0); q=.5*(F*F).sum(1); s=[]
    for _ in range(40 if n>100 else 200):
        t=g.uniform(); u=np.maximum(t-x,0)+g.standard_normal(n); l=F@u-q; p=np.exp(l-l.max()); p/=p.sum(); A=(F-(p@F))*np.sqrt(p)[:,None]; e=np.linalg.eigvalsh(A.T@A)[::-1]; c=1-np.cumsum(e**2)/np.sum(e**2); s.append([c[0],c[1],c[2],c[4],(e>1e-3*e[0]).sum()])
    print('n',n,'share lost with 1,2,3,5 numbers',['%.1e'%v for v in np.median(s,0)[:4]],'worst',['%.1e'%v for v in np.max(s,0)[:4]],'sizes over 1/1000 of the top',np.median(s,0)[4])

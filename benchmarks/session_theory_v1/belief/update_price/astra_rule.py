# Astra's one-weight-vector rule in its own model (closed-form Gaussian writes): twice expected loss against floor k(2 sqrt N -1), with greedy for contrast.
import numpy as np
def run(d,N,B,rule,seed=0):
    g=np.random.default_rng(seed);th=g.normal(size=(B,d));m=np.zeros((B,d));P=np.tile(np.eye(d),(B,1,1));L=np.zeros(B);k=d-1;tau=k/N**.5
    for t in range(N):
        r=np.trace(P,axis1=1,axis2=2);u=m.copy()
        if rule:
            _,V=np.linalg.eigh(P);v=V[:,:,-1];sg=np.sign((v*m).sum(1));sg[sg==0]=1;e=((m**2).sum(1)+r)**.5*np.sqrt(np.maximum(r-tau,0));u=m+(np.sqrt(e)*sg)[:,None]*v
        L+=((u-th)**2).sum(1);Pu=np.einsum('bij,bj->bi',P,u);s=1+(u*Pu).sum(1);y=(u*th).sum(1)+g.normal(size=B);m=m+Pu*((y-(u*m).sum(1))/s)[:,None];P=P-Pu[:,:,None]*Pu[:,None,:]/s[:,None,None]
    return L.mean(),L.std()/B**.5
import sys
d=int(sys.argv[1])
for N in(100,1000,10000):
    B=2000 if N<10000 else 400;a,b=run(d,N,B,1),run(d,N,B,0);k=d-1;print('d %d N %5d | floor %.0f, 2k sqrt N %.0f | rule %.0f +- %.0f (%.2f of 2k sqrt N) | always the mean %.0f +- %.0f'%(d,N,k*(2*N**.5-1),2*k*N**.5,*a,a[0]/(2*k*N**.5),*b),flush=True)

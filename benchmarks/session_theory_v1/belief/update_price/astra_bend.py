# Extension of Astra's rule to pay y = th'Hu - u'Hu/2 + sqrt(v) noise, H known. In x = H^(1/2)u/v^(1/4) it is the same model with prior H^(1/2)P0H^(1/2)/sqrt(v). Rule: stop looking where h p <= sqrt(v/N). Twice loss against sum over directions of [2 sqrt(vN) - v/(h p0)] if h p0 > sqrt(v/N), else N h p0.
import numpy as np
def run(h,p0,v,N,B,rule,seed=0):
    g=np.random.default_rng(seed);d=len(h);lam=h*p0/v**.5;th=g.normal(size=(B,d))*lam**.5;m=np.zeros((B,d));P=np.tile(np.diag(lam),(B,1,1));L=np.zeros(B);tau=N**-.5
    for t in range(N):
        u=m.copy()
        if rule:
            l,V=np.linalg.eigh(P);v_=V[:,:,-1];sg=np.sign((v_*m).sum(1));sg[sg==0]=1;x=np.maximum(l-tau,0).sum(1)*(np.linalg.norm(m,axis=1)>=0);x=np.where(l[:,-2]>tau,x,0) if t>0 else x;r=l.sum(1);e=((m**2).sum(1)+r)**.5*np.sqrt(x);u=m+(np.sqrt(e)*sg)[:,None]*v_
        L+=((u-th)**2).sum(1);Pu=np.einsum('bij,bj->bi',P,u);s=1+(u*Pu).sum(1);y=(u*th).sum(1)+g.normal(size=B);m=m+Pu*((y-(u*m).sum(1))/s)[:,None];P=P-Pu[:,:,None]*Pu[:,None,:]/s[:,None,None]
    return v**.5*L.mean(),v**.5*L.std()/B**.5
g=np.random.default_rng(3)
for name,h,p0,v in [('even',np.ones(6),np.ones(6),1.),('bend over 100x, doubt to match',np.logspace(-1,1,6),np.logspace(1,-1,6),1.),('bend over 100x, same doubt',np.logspace(-1,1,6),np.ones(6),1.),('some directions not worth it',np.ones(6),np.array([1,1,1,.003,.003,.003]),1.),('noisier readings',np.ones(6),4*np.ones(6),4.)]:
    N=4000;q=h*p0;c=(v/N)**.5;each=np.where(q>c,2*(v*N)**.5-v/q,N*q);a,b=run(h,p0,v,N,300,1),run(h,p0,v,N,300,0);print('%-34s all directions %.0f, less the dearest %.0f | rule %.0f +- %.0f | always the mean %.0f'%(name,each.sum(),each.sum()-each.max(),*a,b[0]),flush=True)

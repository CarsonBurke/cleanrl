# 200 separate lives. Options as in v1 (b): mu ~ N(-.7,.6), theta ~ N(mu,1), safe pay 0, one try shows theta.
# Learn the worth per row left on options lasting n_s rows, greedy, lived pay only, starting at zero. Then, with no more learning,
# act on options lasting n_l rows. argv: degree, n_s, share-of-good (shift of the prior mean of mu)
import numpy as np, sys
from scipy.stats import norm
deg=int(sys.argv[1]); ns=int(sys.argv[2]); m0=float(sys.argv[3]); L=200; r=np.random.default_rng(1)
f=lambda m:m*norm.cdf(m)+norm.pdf(m); g=np.linspace(m0-4*.6,m0+4*.6,1201); pg=norm.pdf((g-m0)/.6); pg/=pg.sum()
X=np.vander(g,deg+1,increasing=True)
def loss(w,n):
    h=g+(n-1)*f(g); go=(g[None]+(n-1)*(w@X.T))>0; return ((np.maximum(h,0)-np.where(go,h,0))*pg).sum(1)
A=np.tile(np.eye(deg+1)*1e-6,(L,1,1)); b=np.zeros((L,deg+1)); c=np.zeros(L,int); w=np.zeros((L,deg+1))
best=lambda n:(np.maximum(g+(n-1)*f(g),0)*pg).sum()
for i in range(1,10001):
    mu=m0+.6*r.standard_normal(L); th=mu+r.standard_normal(L); x=mu[:,None]**np.arange(deg+1)
    go=mu+(ns-1)*(w*x).sum(1)>0; j=np.where(go)[0]
    A[j]+=x[j,:,None]*x[j,None,:]; b[j]+=x[j]*np.maximum(th[j],0)[:,None]; c[j]+=1
    k=j[c[j]>deg]
    if len(k): w[k]=np.linalg.solve(A[k],b[k][...,None])[...,0]
    if i in(100,1000,10000):
        print(f'deg {deg} learnt on n={ns} prior mean {m0} after {i}: '+'; '.join('n=%d loss/best median %.3f, worst %.3f (no lesson %.3f)'%(n,np.median(q:=loss(w,n))/best(n),q.max()/best(n),loss(np.zeros((1,deg+1)),n)[0]/best(n)) for n in(ns,30,300)),flush=True)

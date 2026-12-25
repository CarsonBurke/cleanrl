"""K equal known investments (lose 1 for M practices, then nothing), N episodes. Loss/optimum of rules that look at rough estimates true price * noise, noise in [1/rho,rho].
fresh: new independent log-uniform noise each episode and skill. fixed: one draw per skill for the whole life. count: one draw per (skill, own count). worst: estimates of `hopping`.
finish: fresh noise, but looks only when a stretch is over. stay: fresh noise, leaves the current skill only if another looks better by rho^2."""
import numpy as np,sys
rng=np.random.default_rng(0)
def run(K,M,N,rho,mode,R=400):
    b=N/(N+1); out=np.zeros(R); L=np.log(rho)
    c=np.zeros((R,K),int); cur=np.full(R,-1); loss=np.zeros(R); fx=np.exp(rng.uniform(-L,L,(R,K))); tab=np.exp(rng.uniform(-L,L,(R,K,M+1)))
    r=np.arange(R)
    for t in range(N):
        p=1-b**(np.maximum(M-c,0)).astype(float)
        if mode=='worst': e=p*rho; l=c.argmin(1); e[r,l]=p[r,l]/rho; 
        elif mode=='fixed': e=p*fx
        elif mode=='count': e=p*np.take_along_axis(tab,np.minimum(c,M)[:,:,None],2)[:,:,0]
        else: e=p*np.exp(rng.uniform(-L,L,(R,K)))
        a=e.argmin(1)
        if mode=='worst': a=np.where(e[r,l]<=e.min(1)+1e-15,l,a)
        if mode in('finish','stay') and t>0:
            if mode=='finish': a=cur
            else: a=np.where(e.min(1)*rho**2<e[r,cur]*(1-1e-12),a,cur)
        loss+=c[r,a]<M; c[r,a]+=1; cur=a
    return loss.mean()/min(M,N)
for K in (4,16):
  for M,N in ((20,200),(20,1000),(100,1000),(100,10000)):
    for rho in (1.02,1.1,1.5):
      print(K,M,N,rho,{m:round(float(run(K,M,N,rho,m,200)),2) for m in('worst','fresh','count','fixed','finish','stay')},flush=True)

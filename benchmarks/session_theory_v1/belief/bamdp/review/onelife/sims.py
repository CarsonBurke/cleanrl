"""1. one good want among K, its pay seen with noise, or a little of it from the first act on. Rule: practise a want until its log odds fall below -c, then the next; c tuned. Gives what can be got, not the best.
2. linear_stuck with drawn wants instead of the mean slope; 3. with a slope for z and z^2."""
import numpy as np
rng=np.random.default_rng(0)
def share(K,N,tau,sig,eps,c,L=3000):
    good=rng.integers(0,K,L); cnt=np.zeros((L,K),int); lo=np.zeros((L,K)); cur=np.zeros(L,int); new=np.ones(L,int); I=np.arange(L); tot=0.
    for t in range(N):
        cnt[I,cur]+=1; mean=np.where(cnt[I,cur]>=tau,1.,eps); y=mean*(cur==good)+sig*rng.standard_normal(L)
        tot+=(mean*(cur==good)).mean()
        lo[I,cur]+=np.clip(mean*(y-mean/2)/max(sig,1e-3)**2,-50,50)
        drop=lo[I,cur]<-c
        nxt=np.where(new<K,np.minimum(new,K-1),lo.argmax(1)); new=np.where(drop&(new<K),new+1,new); cur=np.where(drop,nxt,cur)
    return tot/N
Ks=[2,3,4,6,8,11,15,20,25,30,40,50,70,100,150,250,400]
def half(N,tau,sig,eps):
    prev=None
    for K in Ks:
        s=max(share(K,N,tau,sig,eps,c) for c in(.25,.5,1,2,3))
        if s<.5: return K if prev is None else prev[0]+(K-prev[0])*(prev[1]-.5)/(prev[1]-s)
        prev=(K,s)
    return float('inf')
print("P = 1/K at which the rule gets half, times m",flush=True)
for N,tau in((500,10),(750,5),(750,15)):
    for sig in(0,.5,1,2,3): print("N %d tau %d noise %.1f early 0: P m = %.2f"%(N,tau,sig,N/tau/half(N,tau,sig,0)),flush=True)
for sig in(0,.3,1):
    for eps in(.02,.1,.3): k=half(500,10,sig,eps); print("N 500 tau 10 noise %.1f early %.2f: P m = %.3f"%(sig,eps,50/k),flush=True)
z=np.array([-1.,1,2]); w=np.array([4.,4,1]); pay=np.array([0.,-1,1])
print("linear_stuck, drawn wants: share of lives with chance of the good want > 1/2 after T trials, mean pay per trial")
for base in(0,1):
  for lr in(.01,.03,.1,.3,1,3):
    out=[]
    for T in(50,2000):
        th=np.zeros(4000); b=np.zeros(4000); tot=0
        for t in range(T):
            l=th[:,None]*z+np.log(w); p=np.exp(l-l.max(1,keepdims=True)); p/=p.sum(1,keepdims=True)
            a=(rng.random(4000)[:,None]>p.cumsum(1)).sum(1).clip(0,2); r=pay[a]; tot+=r.mean()
            th+=lr*(r-base*b)*(z[a]-p@z); b+=(r-b)/(t+1)
        out.append("T %d: %.2f %.2f"%(T,(p[:,2]>.5).mean(),tot/T))
    print("baseline",base,"step",lr,*out)
def flow(F,th):
    for i in range(400000):
        l=F@th+np.log(w); p=np.exp(l-l.max()); p/=p.sum(); th=th+.05*F.T@(p*(pay-p@pay))
    return p,p@pay
print("mean slope, z only:",flow(z[:,None],np.zeros(1)),"z and z^2:",flow(np.c_[z,z**2],np.zeros(2)),"start .2:",flow(z[:,None],np.array([.2]))[1],"start .3:",flow(z[:,None],np.array([.3]))[1])

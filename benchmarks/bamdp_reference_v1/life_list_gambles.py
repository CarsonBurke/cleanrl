"""ten gambles pay 1 or 0, safe .7 known. claim capped at n times 1, ties to the want followed last; and claim without width."""
import numpy as np
def run(q,N,v,beta,cap):
    d=len(q); P=np.ones(d); mu=np.r_[np.full(d-1,.5),.7]; tot=0; last=0; k=np.zeros(d,int)
    for t in range(N):
        u=mu+beta*np.sqrt(P)
        if cap: u=np.minimum(u,1.)
        i=last if u[last]>=u.max()-1e-2 else int(np.argmax(u)); k[i]+=1; tot+=q[i]; mu[i]+=P[i]/(v+P[i])*(q[i]-mu[i]); P[i]*=v/(v+P[i]); last=i
    return tot,k
rng=np.random.default_rng(0)
Q=[np.r_[(rng.random(10)<.5)*1.,.7] for _ in range(1000)]
turn=np.mean([(np.argmax(q[:10])*1. if q[:10].any() else 7.) for q in Q])
print('try in turn, stop at the first good one:',turn)
for N in (100,1000):
    for beta,cap in ((0,0),(np.sqrt(2.5),0),(np.sqrt(2.5),1)):
        r=[(q.max()*N-run(q,N,.01,beta,cap)[0]) for q in Q]; print(N,'beta %.2f cap %d loss %.2f'%(beta,cap,np.mean(r)))

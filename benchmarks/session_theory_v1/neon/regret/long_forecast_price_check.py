"""Item 212. Try to break |U_L - F_L|/L <= new + A + 4 sqrt(D), and U <= A + 6D + sqrt((2+8A)D + 32D^2).
Finite z; P true row law on z' (pay is a function of the row), Q any other row law, F any forecasts in [0,h].
States >= K0 are 'new': no Q there, stop on entry. Exact expectations; X_j depends on pay so far, so |E_Q dX| does not."""
import numpy as np
rng=np.random.default_rng(1); W1=W2=0; hist=[]
def h2(P,Q): return 1-np.sqrt(P*Q).sum(-1)
def trial(kind):
    K=rng.integers(2,5); new=rng.integers(0,2); L=int(rng.choice([1,3,10,100,1000])); S=K+new
    P=rng.dirichlet(np.ones(S)*rng.choice([.1,1]),K); r=(rng.random((K,S))>.5)*1. if rng.random()<.5 else rng.random((K,S))
    if kind=='sticky': e=rng.random((K,S))/L*3; P=e.copy(); P[np.arange(K),np.arange(K)]+=1; P/=P.sum(1,keepdims=True)
    Q=P*np.exp(rng.normal(size=P.shape)*rng.choice([.01,.1,1])); Q/=Q.sum(1,keepdims=True)
    if kind=='sticky' and rng.random()<.5: c=np.exp(rng.normal(size=K)*1.); O=Q.copy(); O[np.arange(K),np.arange(K)]=0; O*=c[:,None]; O[np.arange(K),np.arange(K)]=np.maximum(1-O.sum(1),0); Q=O/O.sum(1,keepdims=True)
    F=np.zeros((L+1,S))
    fit=rng.random()<.7
    for h in range(1,L+1):
        F[h,:K]=np.clip((Q*(r+F[h-1])).sum(1)+(0 if fit else rng.normal()*rng.choice([.01,.3])),0,h); F[h,K:]=rng.random()*h
    U=np.zeros((L+1,S)); newpay=rng.random()
    for h in range(1,L+1): U[h,:K]=(P*(r+U[h-1])).sum(1); U[h,K:]=newpay*h
    p=np.zeros(S); p[0]=1; A=D=NEW=0; H=h2(P,Q)
    for j in range(L):
        h=L-j; miss=abs((Q*(r+F[h-1])).sum(1)-F[h,:K])/L; A+=p[:K]@miss; D+=p[:K]@H; q=p[:K]@P; NEW+=q[K:].sum()*(L-j-1)/L; p=np.r_[q[:K],np.zeros(new)]
    e=abs(U[L,0]-F[L,0])/L; return e,NEW+A+4*np.sqrt(D),NEW+A+6*D+np.sqrt((2+8*A)*D+32*D*D),D,L
for kind in ('random','sticky'):
    R=np.array([trial(kind) for _ in range(6000)]); ok=R[:,0]>1e-9
    print(f"{kind}: broken {(R[:,0]>np.minimum(R[:,1],R[:,2])+1e-9).sum()} of {len(R)} | tightest error/allowance {(R[ok,0]/np.minimum(1,np.minimum(R[ok,1],R[ok,2]))).max():.2f}"," by L:",{int(l):round(float((R[ok&(R[:,4]==l),0]/np.minimum(1,np.minimum(R[ok&(R[:,4]==l),1],R[ok&(R[:,4]==l),2]))).max()),2) for l in (1,10,100,1000)})
# sampling: two sticky places, flip chance 1/T; learnt from n lived turns, asked for the next L = c*n
for n in (100,1000,10000):
    out=[]
    for c in (.1,1,10):
        L=int(c*n); a=np.array([5/n,5/n]); err=[]
        for _ in range(400):
            z=0; cnt=np.zeros((2,2)); t=0
            while t<n:
                g=min(rng.geometric(a[z]),n-t+1); 
                if t+g>n: cnt[z,0]+=n-t; break
                cnt[z,0]+=g-1; cnt[z,1]+=1; t+=g; z=1-z
            b=cnt[:,1]/np.maximum(cnt.sum(1),1)
            def mean(f,z):  # mean share of next L turns at place 0
                s=f.sum(); pi=f[1]/s if s>0 else float(z==0); w=(1-(1-s)**L)/(L*s) if s>0 else 1.; return pi+((z==0)-pi)*w
            err.append(abs(mean(a,z)-mean(b,z)))
        out.append(round(float(np.mean(err)),3))
    print(f"about 5 flips in n={n} turns: mean error a turn when asked for .1n, n, 10n turns ahead:",out)

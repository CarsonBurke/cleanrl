"""`balance`: rules that go on learning, each from its own episodes only. Rule i in its n-th own episode earns a coin of mean mu_i - g_i/sqrt(n+1) (total shortfall about 2 g_i sqrt n).
Each says R(n) = C sqrt n + sampling error. The largest claim (S+R)/n is followed, no N known. Compared with the best rule played alone."""
import numpy as np
rng=np.random.default_rng(3)
def run(mu,g,C,N,L,say=None):
    K=len(mu);mu=np.array(mu);g=np.array(g);C=np.array(C);S=np.zeros((L,K));n=np.zeros((L,K));i=np.arange(L);out={};m=0.;alone=np.cumsum(mu[0]-g[0]/np.sqrt(np.arange(N)+1))
    for t in range(N):
        with np.errstate(all='ignore'): cl=np.where(n==0,9,(S+C*np.sqrt(n)+np.sqrt(n*np.log(1+n)))/n)
        p=np.argmax(cl+1e-9*rng.random((L,K)),1);q=np.clip(mu[p]-g[p]/np.sqrt(n[i,p]+1),0,1);S[i,p]+=rng.random(L)<q;n[i,p]+=1;m+=q.mean()
        if t+1 in (100,1000,10000): out[t+1]=(round((t+1)*mu[0]-m,1),round((t+1)*mu[0]-alone[t],1),round(((C+np.sqrt(np.log(1+n)))*np.sqrt(n)).sum(1).mean()+K,1),round(n[:,0].mean()/(t+1),2))
    return out
print('per N: (behind mu of the best rule, the best rule alone, bound of balance, share of episodes given to it)')
for tag,mu,g,C in (('10 rules, best learns slowly, claims true',[.8]+[.5]*9,[.5]+[0]*9,[1.]+[0]*9),
                   ('same, all claim to be learning',[.8]+[.5]*9,[.5]+[0]*9,[1.]*10),
                   ('same, best hides that it learns',[.8]+[.5]*9,[.7]+[0]*9,[0.]*10),
                   ('2 rules',[.8,.5],[.5,0],[1.,0.])):
    print(tag,run(mu,g,C,10000,200),flush=True)

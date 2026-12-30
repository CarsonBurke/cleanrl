"""When the actor's weights move each turn, must the critic wait for fresh rows to notice?
To first order V_{th+u}(s) - V_th(s) = u.G(s), and G(s) = dV/dth obeys its own one-turn equation with the lived row's miss as pay:
G(s) = E[ miss * score(a|s) + g G(s') ].  So the critic can move with the actor's own write.  One life, small random tables.
 plain : V <- V + k miss at s.        told : the same, G learnt from the same rows, and V <- V + G u after each actor write u.
 exactG: told, with the true G (what the idea could give at best).   Actor writes are the same for all: steps on exact life pay.
Score: critic's squared error over the turn-visited states / spread of V, averaged over the life, at the best k of a grid (hindsight, for each)."""
import sys, numpy as np
eta=float(sys.argv[1]); g,n,S,A,T=.9,100,6,3,12000; I=np.eye(S)
def world():
    r=np.random.default_rng(1); P=r.dirichlet(np.ones(S)*.3,(n,S,A)); return P,r.normal(size=(n,S,A)),np.random.default_rng(2)
def solve(th,P,R):
    p=np.exp(th-th.max(2,keepdims=True)); p/=p.sum(2,keepdims=True); M=np.linalg.inv(I-g*np.einsum('nsa,nsaz->nsz',p,P)); V=np.einsum('nsz,nz->ns',M,(p*R).sum(2))
    Q=R+g*np.einsum('nsaz,nz->nsa',P,V); return p,V,M[:,:,:,None]*(p*(Q-V[:,:,None]))[:,None]     # G: n, s, (z,a)
ks=np.array([.02,.05,.1,.2,.4]); K=len(ks); P,R,rng=world(); N=np.arange(n); th=np.zeros((n,S,A)); s=np.zeros(n,int); cum=P.cumsum(3)
V={m:np.zeros((n,K,S)) for m in("plain","told","exactG")}; G=np.zeros((n,K,S,S,A)); err={m:np.zeros((n,K)) for m in V}; var=0; J=[]
for t in range(T):
    p,Vt,Gt=solve(th,P,R); a=(p[N,s].cumsum(1)>rng.random((n,1))).argmax(1); s2=np.minimum((cum[N,s,a]>rng.random((n,1))).argmax(1),S-1); y=R[N,s,a]
    if t>=T//10:
        for m in V: err[m]+=((V[m]-Vt[:,None])**2).mean(2)
        var+=Vt.var(1)
    if t%1000==0: J.append(Vt.mean())
    u=eta*Gt.mean(1); sc=np.zeros((n,S,A)); sc[N,s]-=p[N,s]; sc[N,s,a]+=1
    for m in V:
        d=y[:,None]+g*V[m][N,:,s2]-V[m][N,:,s]
        if m=="told": G[N,:,s]+=ks[None,:,None,None]*(d[:,:,None,None]*sc[:,None]+g*G[N,:,s2]-G[N,:,s])
        V[m][N,:,s]+=ks*d
    V["told"]+=np.einsum('nkszа,nza->nks'.replace('а','a'),G,u); V["exactG"]+=np.einsum('nsza,nza->ns',Gt,u)[:,None]
    th=th+u; s=s2
print(f"actor step {eta:g}, mean value first/last {J[0]:.2f}/{J[-1]:.2f}")
for m in V:
    e=np.median(err[m]/var[:,None],0); print(f"  {m:6s} median error/spread by k "+" ".join(f"{k:g}:{x:.4f}" for k,x in zip(ks,e))+f" | best {e.min():.4f}",flush=True)

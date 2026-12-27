# The rule of go_on.py in d directions and with bounded acts. The later writes at the guess are summed in closed form: after j of them the doubt is P1 - j P1 f f'P1/(v + j f'P1f), so the sum over a life needs one digamma difference.
# Tried acts: guess +- step along each axis of the doubt in the best weights and along its lean on the pay error. No threshold.
import numpy as np,sys
from scipy.special import digamma
d,N,B=int(sys.argv[1]),int(sys.argv[2]),int(sys.argv[3]);mode=sys.argv[4]          # open | bound
near,s0=float(sys.argv[5]),float(sys.argv[6])
def v(U):
    r=np.sqrt((U**2).sum(-1));lo,hi=(.05,.1) if mode=='bound' else (1.,2.)
    x=np.clip((r-lo)/(hi-lo),0,1);far=2. if mode=='bound' else 1.
    return near+(far-near)*x*x*(3-2*x)
clip=(lambda U:np.clip(U,-1,1)) if mode=='bound' else (lambda U:U)
steps=np.r_[np.linspace(.02,2,40)] if mode=='bound' else np.geomspace(.01,40,32)
def run(kind):
    g=np.random.default_rng(1);th=s0*g.normal(size=(B,d));b=g.normal(size=B);J=np.tile(np.diag(np.r_[np.ones(d)/s0**2,1.]),(B,1,1));h=np.zeros((B,d+1));L=np.zeros(B);far=np.zeros(B)
    for t in range(1,N+1):
        n=N-t;P=np.linalg.inv(J);m=np.einsum('bij,bj->bi',P,h)[:,:d];c=clip(m)
        if n==0:u=c
        else:
            W=np.linalg.eigh(P[:,:d,:d])[1].transpose(0,2,1);l=P[:,:d,d];l=l/(np.linalg.norm(l,axis=1,keepdims=True)+1e-30);D=np.concatenate([W,l[:,None]],1);D=np.concatenate([D,-D],1)
            U=np.concatenate([c[:,None],clip(c[:,None,None]+D[:,:,None]*steps[None,None,:,None]).reshape(B,-1,d)],1);K=U.shape[1]
            F=np.concatenate([U,np.ones((B,K,1))],2);PF=F@P;vu=v(U);q=vu+(PF*F).sum(-1)
            tr=np.trace(P[:,:d,:d],axis1=1,axis2=2)[:,None]-(PF[...,:d]**2).sum(-1)/q
            rest=n*tr
            if kind=='on':
                f=np.concatenate([c,np.ones((B,1))],1);vm=v(c)[:,None];Pf=np.einsum('bij,bj->bi',P,f);a=(PF*f[:,None]).sum(-1)
                P1f=Pf[:,None]-PF*(a/q)[...,None];G=(P1f*f[:,None]).sum(-1);r=vm/G
                rest=rest-(P1f[...,:d]**2).sum(-1)*(n/G-vm/G**2*(digamma(n+r)-digamma(r)))
            cost=((U-m[:,None])**2).sum(-1) if mode=='open' else ((U-m[:,None])**2).sum(-1)-((c-m)**2).sum(-1)[:,None]
            u=U[np.arange(B),(cost+rest).argmin(1)]
        o=clip(th);L+=((u-th)**2).sum(1)-((o-th)**2).sum(1);far+=np.linalg.norm(u-c,axis=1)>.5
        vv=v(u);y=(u*th).sum(1)+b+np.sqrt(vv)*g.normal(size=B);f=np.concatenate([u,np.ones((B,1))],1);J=J+f[:,:,None]*f[:,None]/vv[:,None,None];h=h+f*(y/vv)[:,None]
    print('%s d %d noise square near %g prior %g | N %5d %-4s | loss %.2f +- %.2f = %.3f sqrt N | long steps %.1f'%(mode,d,near,s0,N,kind,L.mean(),L.std()/B**.5,L.mean()/N**.5,far.mean()),flush=True)
for k in('once','on'):run(k)

"""Independent check of Astra's one-pass writes (ShownDirections (1), AveragedDirections (1)) on 324's bodies, turned by an
unknown rotation.  Loss = pay given up a turn (pay before the row is shown), summed, in units of the best r's pay a turn.
 step : one frame, step 1/b with b^2 = sum |x|^4.   sketch : second frame, averaged with the shrink.   full : top r of the running M x M sum.
Usage: one_pass_check_v1.py r"""
import sys, numpy as np
r=int(sys.argv[1]); M,n,T=8,200,30000; rng=np.random.default_rng(1)
g=rng.uniform(0,.97,(n,M)); F=np.exp(rng.normal(0,.5,(n,M))); Q=np.linalg.qr(rng.normal(size=(n,M,M)))[0]
Sig=np.einsum('nij,nj,nkj->nik',Q,F,Q); best=np.sort(F,1)[:,::-1][:,:r].sum(1); sd=np.sqrt(F*(1-g*g))
U=np.tile(np.eye(M)[:,:r],(n,1,1)); b2=np.zeros(n); S=np.zeros((n,M,M)); C=np.zeros((n,M,M)); h=rng.normal(size=(n,M))*np.sqrt(F)
def top(A): return np.linalg.eigh(A)[1][:,:,-r:]
def worth(V): return np.einsum('nji,njk,nki->n',V,Sig,V)
R=U.copy(); V=U.copy(); L={k:np.zeros(n) for k in("step","sketch","full")}; marks={100,1000,3000,10000,30000}
for t in range(1,T+1):
    h=g*h+sd*rng.normal(size=(n,M)); x=np.einsum('nij,nj->ni',Q,h)
    for k,W in(("step",U),("sketch",R),("full",V)): L[k]+=1-worth(W)/best
    P=U@U.transpose(0,2,1); b2+=(x*x).sum(1)**2; xU=np.einsum('ni,nij->nj',x,U)
    U=np.linalg.qr(U+x[:,:,None]*xU[:,None,:]/np.sqrt(b2)[:,None,None])[0]
    w,E=np.linalg.eigh(S+P); R=E[:,:,-r:]; w=np.maximum(w-w[:,[-r-1]],0); S=np.einsum('nij,nj,nkj->nik',E,w,E)
    C+=x[:,:,None]*x[:,None,:]
    if t<200 or t%5==0: V=top(C)
    if t in marks: print(f"r {r} turns {t}: "+"; ".join(f"{k} lost so far mean {v.mean():.1f} worst {v.max():.0f}" for k,v in L.items())+f"; share of best now {(worth(U)/best).mean():.4f} {(worth(R)/best).mean():.4f} {(worth(V)/best).mean():.4f}",flush=True)

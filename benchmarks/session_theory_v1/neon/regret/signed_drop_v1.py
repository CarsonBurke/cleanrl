"""358: 339's drop always merges the least known directions.  Astra: the nearest small belief (forward KL) merges the run of M-r ordered variances with the smallest log(mean / geometric mean), so a slot may also hold a direction LESS known than the rest.
Same bodies and loss as 339/341 (20 numbers, 200 bodies, 3000 rows, change d told).  Full matrices are used to carry out both rules exactly; cost is not measured.
Guess before running: with r=1 and 3 the signed rule wins by under 10% (few directions stand out as less known), more when change is on and uneven in what the rows show.
Usage: signed_drop_v1.py p r mixing d"""
import sys, numpy as np
p,r,load,d=int(sys.argv[1]),int(sys.argv[2]),float(sys.argv[3]),float(sys.argv[4]); M,n,T=20,200,3000; g=np.random.default_rng(1); I=np.eye(M); K=M-r
th=g.normal(size=(n,M)); O=np.linalg.qr(g.normal(size=(n,M,M)))[0]; U=O[:,:,:p]; W=U@U.transpose(0,2,1)/p; Lx=O.copy(); Lx[:,:,p:p+5]*=3
if load: Lx[:,:,:p]+=load*O[:,:,p:2*p]
ks=("full","339","signed"); m={k:np.zeros((n,M)) for k in ks}; C={k:np.tile(I,(n,1,1)) for k in ks}; L={k:np.zeros(n) for k in ks}; out=[]; low=0.; Dv={k:0. for k in ks}
for t in range(1,T+1):
    for k in ks: e=th-m[k]; L[k]+=np.einsum('ni,nij,nj->n',e,W,e)/2
    x=np.einsum('nij,nj->ni',Lx,g.normal(size=(n,M))); y=(x*th).sum(1)+g.normal(size=n)
    for k in ks:
        c=np.einsum('nij,nj->ni',C[k],x); q=c/(1+(c*x).sum(1))[:,None]; m[k]=m[k]+q*(y-(x*m[k]).sum(1))[:,None]; Cn=C[k]-q[:,:,None]*c[:,None]
        if k!="full":
            w,V=np.linalg.eigh((Cn+Cn.transpose(0,2,1))/2); w=np.maximum(w,1e-12); cs=np.concatenate([np.zeros((n,1)),np.cumsum(w,1)],1); cl=np.concatenate([np.zeros((n,1)),np.cumsum(np.log(w),1)],1)   # ascending variances
            mean=(cs[:,K:]-cs[:,:-K])/K; gap=np.log(mean)-(cl[:,K:]-cl[:,:-K])/K; j=np.full(n,r) if k=="339" else gap.argmin(1); idx=np.arange(M)[None]; blk=(idx>=j[:,None])&(idx<j[:,None]+K)
            w=np.where(blk,mean[np.arange(n),j][:,None],w); Cn=(V*w[:,None])@V.transpose(0,2,1)
            if k=="signed": low+=(r-j).mean()/T
        C[k]=Cn+d*I
    if d: th=th+d**.5*g.normal(size=(n,M))
    if t in (300,T): out.append("  ".join(f"{k} {L[k].mean():.1f}" for k in ks)+f"  (signed-339 {(L['signed']-L['339']).mean():+.1f}±{(L['signed']-L['339']).std()/n**.5:.1f})")
print(f"paid {p} slots {r} mixing {load} change {d}: "+" | ".join(out)+f" | slots holding a less known direction {low:.2f}",flush=True)

"""370: should forgetting be weighted by what is paid?  339 keeps the r best known directions whatever they are for.  Here the paid directions W are TOLD (in an agent: where its own credit points), and the slots go to the directions whose variance, if averaged with the rest, would be wrong by most where it is paid.
339    : slots = r smallest variances
priced : slots = r largest  (V_j' W V_j) * (v_j - average of the merged)^2, chosen from the average of all, then the rest averaged
Mean kept whole in both.  Full matrices carry both rules out; cost not measured.
Guess before running: priced loses at least 20% less than 339 when slots <= paid directions; little difference when slots are twice the paid ones.
Usage: priced_drop_v1.py p r mixing d"""
import sys, numpy as np
p,r,load,d=int(sys.argv[1]),int(sys.argv[2]),float(sys.argv[3]),float(sys.argv[4]); M,n,T=20,200,3000; g=np.random.default_rng(1); I=np.eye(M); K=M-r
th=g.normal(size=(n,M)); O=np.linalg.qr(g.normal(size=(n,M,M)))[0]; U=O[:,:,:p]; W=U@U.transpose(0,2,1)/p; Lx=O.copy(); Lx[:,:,p:p+5]*=3
if load: Lx[:,:,:p]+=load*O[:,:,p:2*p]
ks=("full","339","priced"); m={k:np.zeros((n,M)) for k in ks}; C={k:np.tile(I,(n,1,1)) for k in ks}; L={k:np.zeros(n) for k in ks}; out=[]; low=0.; Dv={k:0. for k in ks}
for t in range(1,T+1):
    for k in ks: e=th-m[k]; L[k]+=np.einsum('ni,nij,nj->n',e,W,e)/2
    x=np.einsum('nij,nj->ni',Lx,g.normal(size=(n,M))); y=(x*th).sum(1)+g.normal(size=n)
    for k in ks:
        c=np.einsum('nij,nj->ni',C[k],x); q=c/(1+(c*x).sum(1))[:,None]; m[k]=m[k]+q*(y-(x*m[k]).sum(1))[:,None]; Cn=C[k]-q[:,:,None]*c[:,None]
        if k!="full":
            w,V=np.linalg.eigh((Cn+Cn.transpose(0,2,1))/2); w=np.maximum(w,1e-12); cs=np.concatenate([np.zeros((n,1)),np.cumsum(w,1)],1); cl=np.concatenate([np.zeros((n,1)),np.cumsum(np.log(w),1)],1)   # ascending variances
            if k=="339": keep=np.tile(np.arange(M)<r,(n,1))
            else: om=np.einsum('nij,nik,nkj->nj',V,W,V); sc=om*(w-w.mean(1,keepdims=True))**2; keep=np.argsort(np.argsort(-sc,1),1)<r; low+=(keep&(np.arange(M)>=r)).sum(1).mean()/T/r
            av=np.where(keep,0,w).sum(1,keepdims=True)/K; w=np.where(keep,w,av); Cn=(V*w[:,None])@V.transpose(0,2,1)
        C[k]=Cn+d*I
    if d: th=th+d**.5*g.normal(size=(n,M))
    if t in (300,T): out.append("  ".join(f"{k} {L[k].mean():.1f}" for k in ks)+f"  (priced-339 {(L['priced']-L['339']).mean():+.1f}±{(L['priced']-L['339']).std()/n**.5:.1f})")
print(f"paid {p} slots {r} mixing {load} change {d}: "+" | ".join(out)+f" | slots not on the best known {low:.2f}",flush=True)

"""371: 370 again with Astra's exact price (93): one drop C -> B costs, over ALL later rows (settled, evenly shown, rare drop), tr W [log B - log C + B^-1 (C - B)].
On the eigenvectors of C: merged directions share b = pay-weighted mean of their variances, and the kept slots are those with the largest  om_j (log(b/c_j) + c_j/b - 1)  (four rounds; no rotation).  om_j = V_j'(W + share*I/M)V_j.
339    : share = infinity          paid : share 0          half : share 1 (half the weight on everything)
Paid directions W are told.  Each drop is priced as if it were the only one; here it happens every row.
Guess before running: paid beats 339 by 5-20% when slots <= paid directions and no mixing, but loses with mixing, since a direction with no pay weight is kept wrongly; half never loses by over 3%.
Usage: priced_drop_v2.py p r mixing d"""
import sys, numpy as np
p,r,load,d=int(sys.argv[1]),int(sys.argv[2]),float(sys.argv[3]),float(sys.argv[4]); M,n,T=20,200,3000; g=np.random.default_rng(1); I=np.eye(M); K=M-r
th=g.normal(size=(n,M)); O=np.linalg.qr(g.normal(size=(n,M,M)))[0]; U=O[:,:,:p]; W=U@U.transpose(0,2,1)/p; Lx=O.copy(); Lx[:,:,p:p+5]*=3
if load: Lx[:,:,:p]+=load*O[:,:,p:2*p]
ks=("full","339","paid","half"); m={k:np.zeros((n,M)) for k in ks}; C={k:np.tile(I,(n,1,1)) for k in ks}; L={k:np.zeros(n) for k in ks}; out=[]; low=0.; Dv={k:0. for k in ks}
for t in range(1,T+1):
    for k in ks: e=th-m[k]; L[k]+=np.einsum('ni,nij,nj->n',e,W,e)/2
    x=np.einsum('nij,nj->ni',Lx,g.normal(size=(n,M))); y=(x*th).sum(1)+g.normal(size=n)
    for k in ks:
        c=np.einsum('nij,nj->ni',C[k],x); q=c/(1+(c*x).sum(1))[:,None]; m[k]=m[k]+q*(y-(x*m[k]).sum(1))[:,None]; Cn=C[k]-q[:,:,None]*c[:,None]
        if k!="full":
            w,V=np.linalg.eigh((Cn+Cn.transpose(0,2,1))/2); w=np.maximum(w,1e-12); cs=np.concatenate([np.zeros((n,1)),np.cumsum(w,1)],1); cl=np.concatenate([np.zeros((n,1)),np.cumsum(np.log(w),1)],1)   # ascending variances
            if k=="339": keep=np.tile(np.arange(M)<r,(n,1))
            else:
                om=np.einsum('nij,nik,nkj->nj',V,W,V)+(1/M if k=="half" else 1e-9); keep=np.zeros((n,M),bool)
                for _ in range(4): b=np.where(keep,0,om*w).sum(1,keepdims=True)/np.where(keep,0,om).sum(1,keepdims=True); keep=np.argsort(np.argsort(-om*(np.log(b/w)+w/b-1),1),1)<r
            o1=om if k!='339' else 1.+0*w; av=np.where(keep,0,o1*w).sum(1,keepdims=True)/np.where(keep,0,o1).sum(1,keepdims=True); w=np.where(keep,w,av); Cn=(V*w[:,None])@V.transpose(0,2,1)
        C[k]=Cn+d*I
    if d: th=th+d**.5*g.normal(size=(n,M))
    if t in (300,T): out.append("  ".join(f"{k} {L[k].mean():.1f}" for k in ks)+"  (less 339: "+" ".join(f"{k} {(L[k]-L['339']).mean():+.1f}±{(L[k]-L['339']).std()/n**.5:.1f}" for k in ks[2:])+")")
print(f"paid {p} slots {r} mixing {load} change {d}: "+" | ".join(out),flush=True)

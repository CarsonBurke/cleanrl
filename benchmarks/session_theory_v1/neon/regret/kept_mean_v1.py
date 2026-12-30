"""337, lead's repair: keep the believed answer m whole (M numbers), and hold how much is known as A = a I + B'B with r rows in B.
Write: m += A^-1 x (y - x.m), A taken after the row.  When B is full, drop one direction and spread what it knew evenly: a += dropped/M.
r=0 is a delta rule whose step sets itself (1/a).  which direction to drop: loud = the least known; pay = the least known weighed by later use W.
Same bodies, luck and loss as paid_evidence_v1.  Usage: kept_mean_v1.py p r mixing"""
import sys, numpy as np
p,r,load=int(sys.argv[1]),int(sys.argv[2]),float(sys.argv[3]); M,n,T=20,200,3000; g=np.random.default_rng(1); I=np.eye(M)
th=g.normal(size=(n,M)); O=np.linalg.qr(g.normal(size=(n,M,M)))[0]; U=O[:,:,:p]; W=U@U.transpose(0,2,1)/p; Lx=O.copy(); Lx[:,:,p:p+5]*=3
if load: Lx[:,:,:p]+=load*O[:,:,p:2*p]
ks=("loud","pay") if r else ("loud",); m={k:np.zeros((n,M)) for k in ks}; B={k:np.zeros((n,r,M)) for k in ks}; a={k:np.ones(n) for k in ks}; L={k:0. for k in ks}; out=[]
for t in range(1,T+1):
    for k in ks: e=th-m[k]; L[k]+=np.einsum('ni,nij,nj->n',e,W,e).mean()/2
    x=np.einsum('nij,nj->ni',Lx,g.normal(size=(n,M))); y=(x*th).sum(1)+g.normal(size=n)
    for k in ks:
        N=np.concatenate([B[k],x[:,None]],1); A=a[k][:,None,None]*I+N.transpose(0,2,1)@N; m[k]+=np.linalg.solve(A,x[:,:,None])[...,0]*(y-(x*m[k]).sum(1))[:,None]
        w,V=np.linalg.eigh(N@N.transpose(0,2,1)); R=V.transpose(0,2,1)@N; w=np.maximum(w,0)                     # rows of R orthogonal, energy w
        s=w if k=="loud" else np.einsum('nki,nij,nkj->nk',R,W,R)+1e-9*w; o=np.argsort(s,1); R=np.take_along_axis(R,o[:,:,None],1); w=np.take_along_axis(w,o,1); B[k]=R[:,1:]; a[k]+=w[:,0]/M
    if t in (300,T): out.append({k:round(float(v),1) for k,v in L.items()})
print(f"paid {p}, slots {r}, mixing {load}: ",out,flush=True)

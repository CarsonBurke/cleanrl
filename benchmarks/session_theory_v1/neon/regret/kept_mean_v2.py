"""339: which spread of the dropped certainty?  Belief m whole, A = background + B'B with r rows in B, quietest direction (surplus w) dropped at each row.
even: a += w/M (337).  harm: average the UNCERTAINTY of what is not kept, and take the same amount off each kept surplus (Astra, exact at M=r+1).
harmadd: the same amount, nothing taken off.  diag: background is a diagonal, a_i += w u_i^2 (M more numbers).  full: all M(M+1)/2.
Guess before running: harm clearly better than even where unpaid rows are loud (r too small for them), near equal elsewhere, none reaches full; diag no better than harm here since the axes are random.
Same bodies, luck and loss as kept_mean_v1.  Usage: kept_mean_v2.py p r mixing"""
import sys, numpy as np
p,r,load=int(sys.argv[1]),int(sys.argv[2]),float(sys.argv[3]); M,n,T=20,200,3000; g=np.random.default_rng(1); I=np.eye(M); K=M-r
th=g.normal(size=(n,M)); O=np.linalg.qr(g.normal(size=(n,M,M)))[0]; U=O[:,:,:p]; W=U@U.transpose(0,2,1)/p; Lx=O.copy(); Lx[:,:,p:p+5]*=3
if load: Lx[:,:,:p]+=load*O[:,:,p:2*p]
ks=("full","even","harm","harmadd","diag"); m={k:np.zeros((n,M)) for k in ks}; B={k:np.zeros((n,r,M)) for k in ks}; a={k:np.ones((n,M)) for k in ks}; F=np.tile(I,(n,1,1)); L={k:np.zeros(n) for k in ks}; out=[]
if r==0: ks=("full","even","harm"); L={k:L[k] for k in ks}
for t in range(1,T+1):
    for k in ks: e=th-m[k]; L[k]+=np.einsum('ni,nij,nj->n',e,W,e)/2
    x=np.einsum('nij,nj->ni',Lx,g.normal(size=(n,M))); y=(x*th).sum(1)+g.normal(size=n)
    for k in ks:
        if k=="full": F+=x[:,:,None]*x[:,None]; A=F
        else: N=np.concatenate([B[k],x[:,None]],1); A=a[k][:,:,None]*I+N.transpose(0,2,1)@N
        m[k]+=np.linalg.solve(A,x[:,:,None])[...,0]*(y-(x*m[k]).sum(1))[:,None]
        if k=="full": continue
        w,V=np.linalg.eigh(N@N.transpose(0,2,1)); w=np.maximum(w,0); R=V.transpose(0,2,1)@N; d=w[:,0]
        if k=="even": a[k]+=(d/M)[:,None]; B[k]=R[:,1:]
        elif k=="diag": a[k]+=R[:,0]**2; B[k]=R[:,1:]
        else:
            a0=a[k][:,0]; D=a0*d/(K*a0+(K-1)*d); a[k]+=D[:,None]; B[k]=R[:,1:]
            if k=="harm": B[k]=B[k]*np.sqrt(np.maximum(w[:,1:]-D[:,None],0)/np.maximum(w[:,1:],1e-12))[:,:,None]
    if t in (300,T): out.append({k:f"{v.mean():.1f}±{(v-L['even']).std()/n**.5:.1f}" for k,v in L.items()})
print(f"paid {p}, slots {r}, mixing {load} (± is of the difference from even)",*out,sep="\n  ",flush=True)

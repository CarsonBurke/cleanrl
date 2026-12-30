"""337 (Astra's write): belief held as m=F z, C=I-F F', F with r columns.  Row (x,y): append C x/sqrt(s) to F and (y-x.m)/sqrt(s) to z,
s=n2+x.C x; then keep the r directions of F that matter most.  pay: by later use W (law of the act contrasts); spread: by how much is known.
full: r=M.  delta: m += k e x, best k in hindsight (constant or 1/t-type).  M unknown gains N(0,1), rows x with loud sides, use u from W.
Loss = summed (u.(theta-m))^2/2 over fresh uses u~W.   Columns: loss at 300 / 3000 rows, mean over lives."""
import numpy as np
r0=np.random.default_rng(1); M,n,T=20,200,3000
def run(p,r,load,seed=1,loud=3.):
    g=np.random.default_rng(seed); th=g.normal(size=(n,M)); O=np.linalg.qr(g.normal(size=(n,M,M)))[0]; U=O[:,:,:p]; W=U@U.transpose(0,2,1)/p
    Lx=O.copy(); Lx[:,:,p:p+5]*=loud                                      # 5 loud directions of no use
    if load: Lx[:,:,:p]+=load*O[:,:,p:2*p]                                # paid part mixed with a quiet unpaid part in every row
    ms={"full":M,"pay":r,"spread":r}; F={k:np.zeros((n,M,v)) for k,v in ms.items()}; z={k:np.zeros((n,v)) for k,v in ms.items()}
    ks=np.array([.0003,.001,.003,.01]); md=np.zeros((n,8,M)); L={k:0. for k in ms}; Ld=np.zeros(8); out=[]
    for t in range(1,T+1):
        for k in ms: e=th-np.einsum('nij,nj->ni',F[k],z[k]); L[k]+=np.einsum('ni,nij,nj->n',e,W,e).mean()/2
        e=th[:,None]-md; Ld+=np.einsum('nki,nij,nkj->nk',e,W,e).mean(0)/2
        x=np.einsum('nij,nj->ni',Lx,g.normal(size=(n,M))); y=(x*th).sum(1)+g.normal(size=n)
        for k,v in ms.items():
            f=F[k]; Cx=x-np.einsum('nij,nj->ni',f,np.einsum('nij,ni->nj',f,x)); s=1+(x*Cx).sum(1); er=y-np.einsum('ni,nij,nj->n',x,f,z[k])
            f=np.concatenate([f,(Cx/np.sqrt(s)[:,None])[:,:,None]],2); q=np.concatenate([z[k],(er/np.sqrt(s))[:,None]],1)
            G=f.transpose(0,2,1)@((W@f) if k=="pay" else f); w,V=np.linalg.eigh(G+(1e-9*f.transpose(0,2,1)@f)); V=V[:,:,-v:]; F[k]=f@V; z[k]=np.einsum('nij,ni->nj',V,q)
        kk=np.concatenate([ks,1/(t+np.array([100,300,1000,3000]))]); er=y[:,None]-np.einsum('nki,ni->nk',md,x); md+=kk[None,:,None]*er[:,:,None]*x[:,None]
        if t in (300,T): out.append({**{k:round(v,1) for k,v in L.items()},"delta":round(np.nanmin(np.where(np.isfinite(Ld),Ld,np.inf)),1)})
    print(f"M {M} paid directions {p}, slots {r}, mixing {load}: ",out,flush=True)
import sys; run(int(sys.argv[1]),int(sys.argv[2]),float(sys.argv[3]))

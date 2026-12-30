"""372: check of Astra's pay curvature.  Hessian_ij of average pay = E[(pi_ij/pi + z_i u_j + z_j u_i) TD], exact worth and credit, on random bodies (12 places, 3 acts, 2 way numbers shared by all places), against finite differences.
Then the memory weight: a slope error b costs b' K^-1 b / 2 when the way sits at its best (K = -Hessian).  Checked by moving pay slightly and re-solving the best way."""
import numpy as np
g=np.random.default_rng(1); S,A,D=12,3,2
def parts(P,r,F,th):
    q=F@th; pi=np.exp(q-q.max(1,keepdims=True)); pi/=pi.sum(1,keepdims=True); u=F-(pi[:,:,None]*F).sum(1,keepdims=True); Pp=np.einsum('sa,sat->st',pi,P)
    d=np.linalg.lstsq(np.vstack([Pp.T-np.eye(S),np.ones(S)]),np.r_[np.zeros(S),1],rcond=None)[0]; rb=(pi*r).sum(1); rho=d@rb
    h=np.linalg.lstsq(np.vstack([np.eye(S)-Pp,d]),np.r_[rb-rho,0],rcond=None)[0]; td=r-rho+P@h-h[:,None]; w=d[:,None]*pi
    src=np.einsum('sa,sak,sat->tk',w,u,P)/d[:,None]; z=np.linalg.lstsq(np.vstack([np.eye(S)-(d[:,None]*Pp).T/d[:,None],d]),np.vstack([src,np.zeros(D)]),rcond=None)[0]
    slope=np.einsum('sa,sak,sa->k',w,u,td); cov=np.einsum('sa,sak,sal->skl',pi,u,u)
    pij=np.einsum('sak,sal->sakl',u,u)-cov[:,None]                       # pi_ij / pi for a softmax
    zu=np.einsum('sk,sal->sakl',z,u); return rho,slope,np.einsum('sa,sakl,sa->kl',w,pij+zu+zu.transpose(0,1,3,2),td)
gap=0.; rat=[]
for b in range(200):
    P=g.dirichlet(np.full(S,.5),size=(S,A)); r=g.normal(size=(S,A)); F=g.normal(size=(S,A,D)); th=g.normal(size=D)*.5; _,sl,H=parts(P,r,F,th); e=1e-5
    fd=np.stack([(parts(P,r,F,th+e*np.eye(D)[i])[1]-parts(P,r,F,th-e*np.eye(D)[i])[1])/2/e for i in range(D)]); gap=max(gap,abs(fd-H).max()/abs(H).max())
    r1=g.normal(size=(S,A)); t=th.copy(); ok=False                        # Newton with halving until better, from th
    for _ in range(200):
        R,sl,H=parts(P,r,F,t); w,V=np.linalg.eigh(-H); st=V@((V.T@sl)/np.maximum(abs(w),1e-3)); a=1.
        while a>1e-8 and parts(P,r,F,t+a*st)[0]<R: a/=2
        t=t+a*st
        if abs(t).max()>8: break
        if abs(sl).max()<1e-11: ok=w.min()>1e-3; break
    if not ok: continue
    eps=1e-4; K=-H; b1=parts(P,r+eps*r1,F,t)[1]; t2=t.copy()               # old best way t in the moved body: slope b1
    for _ in range(20): _,sl,H2=parts(P,r+eps*r1,F,t2); t2=t2-np.linalg.solve(H2,sl)
    rat.append((parts(P,r+eps*r1,F,t2)[0]-parts(P,r+eps*r1,F,t)[0])/(b1@np.linalg.solve(K,b1)/2))
print(f"curvature: worst relative gap {gap:.1e} on 200 bodies | regular best way found in {len(rat)}; true loss / (b'K^-1 b/2): median {np.median(rat):.4f}, range {min(rat):.4f}..{max(rat):.4f}",flush=True)

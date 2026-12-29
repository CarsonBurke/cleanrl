"""Item 220. Setting of one_number_per_feature.py (weights .5 and w2). stale: S_j+=u_j+x_j(y-mu), never re-read (219).
reread: T_j=sum over tried rows of x_j(y-sum_{i!=j} u_i x_i) with TODAY's u, one pass over j a mark; same gate and read-out.
Computed here through A=sum xx', b=sum xy, which equals re-reading every stored row. dense: exact Gaussian belief, width 1/D.
Guess before the run: reread under 100 at rho .9, below dense, growth like a log; danger: settling on the wrong near-copy."""
import numpy as np, sys
D=int(sys.argv[1]); rho=float(sys.argv[2]); far=int(sys.argv[3]); w2=float(sys.argv[4]); M=32000; R=24; g=np.random.default_rng(1); k=D//2 if far else 1
S=np.zeros((R,D)); A=np.zeros((R,D,D)); B=np.zeros((R,D)); u=np.zeros((R,D)); m=np.zeros(R); H=np.stack([np.eye(D)/D]*R); b=np.zeros((R,D)); c={n:np.zeros(R) for n in('stale','reread','dense')}
lo=np.log(D-1) if D>2 else 0.
def read(T,mm): return T/(mm+1)/(1+np.exp(np.clip(lo-T*T/(2*(mm+1))+.5*np.log(1+mm),-500,500)))
for i in range(1,M+1):
    s=g.choice([-1.,1.],(R,D)); fl=np.where(g.random((R,D))<(1+rho)/2,1.,-1.); fl[:,0]=s[:,0]; x=np.cumprod(fl,1)
    t=.5*x[:,0]+w2*x[:,k]; y=np.where(g.random(R)<(1+t)/2,1.,-1.); tr=(g.random(R)<.5)*1.; v=read(S,m[:,None])
    F={'stale':(v*x).sum(1),'reread':(u*x).sum(1),'dense':(b*x).sum(1)}
    for a in F: c[a]+=(np.clip(F[a],-1,1)-t)**2
    S+=(v+x*(y-F['stale'])[:,None])*tr[:,None]; m+=tr; B+=x*(y*tr)[:,None]; A+=(x*tr[:,None])[:,:,None]*x[:,None,:]
    for j in range(D): u[:,j]=read(B[:,j]-(A[:,j]*u).sum(1)+m*u[:,j],m)
    Hx=np.einsum('rij,rj->ri',H,x); K=Hx/(1+(x*Hx).sum(1))[:,None]*tr[:,None]; b+=K*(y-F['dense'])[:,None]; H-=K[:,:,None]*Hx[:,None,:]
    if i in(2000,8000,M): print(f"D={D} rho={rho} far={far} w2={w2} M={i:6d}: "+' | '.join(f"{a} {c[a].mean():6.1f}+-{c[a].std()/R**.5:.1f} max {c[a].max():.0f}" for a in c),flush=True)

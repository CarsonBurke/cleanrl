"""Three ways to fit rho, h, the act slope q at the current mean act, and the bend K jointly on lived rows,
s'=As+Ba, r=-s'Qs-.1|a|^2 + pay noise, rows from an OLDER rule with act noise, judged for the current rule m(s)=-Ks:
  free : r = rho + h(s) - h(s') + b'Ls - b'Kb/2,  L free (no body model)
  tied : slope = r_a + B' grad h with a body slope B that is wrong by `off` (relative), corrected issued-act rows
  mean : the same tie, but slopes taken at the current mean act and its predicted landing
  both : tied + b'Ds with D penalised; its size is set by marginal likelihood
Prints median relative error of the act slope q(s)=Ls over 20 bodies."""
import numpy as np
n,m,c=4,2,.1
iu=np.triu_indices(n);ju=np.triu_indices(m)
feat=lambda s:s[:,iu[0]]*s[:,iu[1]];dfeat=lambda s,d:d[:,iu[0]]*s[:,iu[1]]+s[:,iu[0]]*d[:,iu[1]]
def one(seed,N,sd,off,noise=.1):
    r=np.random.default_rng(seed);A=.9*np.linalg.qr(r.standard_normal((n,n)))[0];B=.4*r.standard_normal((n,m))
    G=.3*np.linalg.pinv(B)@A;K=G+.1*r.standard_normal((m,n));F=A-B@K
    if max(abs(np.linalg.eigvals(F)))>.97 or max(abs(np.linalg.eigvals(A-B@G)))>.97:return None
    P=np.zeros((n,n))
    for _ in range(3000):P=np.eye(n)+c*K.T@K+F.T@P@F
    s=r.standard_normal((N,n));ex=sd*r.standard_normal((N,m))
    for t in range(1,N):
        if t%50:s[t]=A@s[t-1]+B@(-G@s[t-1]+ex[t-1])
    a=-s@G.T+ex;s1=s@A.T+a@B.T;y=-(s**2).sum(1)-c*(a**2).sum(1)+noise*r.standard_normal(N);b=a+s@K.T
    L=2*(c*K-B.T@P@F);Bh=B+off*np.linalg.norm(B)/np.sqrt(B.size)*r.standard_normal(B.shape)
    Fh=np.linalg.lstsq(s,s1-a@Bh.T,rcond=None)[0].T-Bh@K   # mean landing from the same wrong B, the rest of the body refitted
    one_=np.ones((N,1));dv=feat(s)-feat(s1);quad=np.stack([(.5 if i==j else 1.)*b[:,i]*b[:,j] for i,j in zip(*ju)],1)
    lin=(b[:,:,None]*s[:,None,:]).reshape(N,-1);out=[]
    w=np.linalg.lstsq(np.hstack([one_,dv,quad,lin]),y,rcond=None)[0];Lf=w[-n*m:].reshape(m,n);out.append(Lf)
    issued=(np.hstack([one_,dv+dfeat(s1,b@Bh.T),quad]),y+2*c*(a*b).sum(1))
    mean=(np.hstack([one_,dv+dfeat(s@Fh.T,b@Bh.T),-quad]),y-2*c*((s@K.T)*b).sum(1))
    def tied(w):
        H=np.zeros((n,n));H[iu]=w[1:1+len(iu[0])];H=(H+H.T)/2
        return 2*c*K+2*Bh.T@H@Fh
    for X,z in(issued,mean):
      out.append(tied(np.linalg.lstsq(X,z,rcond=None)[0]))
      # both: D ~ N(0, tau^2), flat prior on the rest, noise profiled; tau by restricted likelihood
      q,_=np.linalg.qr(X);Z=lin-q@(q.T@lin);zz=z-q@(q.T@z);U,sv,Vt=np.linalg.svd(Z,full_matrices=False);u=U.T@zz;rest=zz@zz-u@u;dof=N-X.shape[1];best=None
      for g in np.concatenate([[0],np.logspace(-6,6,49)]):
          d=1+g*sv**2;s2=(rest+(u*u/d).sum())/dof;l=dof*np.log(s2)+np.log(d).sum()
          if best is None or l<best[0]:best=(l,g)
      g=best[1];D=Vt.T@(g*sv/(1+g*sv**2)*u);w=np.linalg.lstsq(X,z-lin@D,rcond=None)[0]
      out.append(tied(w)+D.reshape(m,n))
    return [np.linalg.norm(e-L)/np.linalg.norm(L) for e in out]
print("rows  act noise  body error | free  | issued act: tied, both | mean act: tied, both")
for N in(300,1000,10000):
    for sd in(.1,.3):
        for off in(0.,.1,.3):
            R=[x for x in(one(k,N,sd,off) for k in range(20)) if x];print("%5d  %.1f  %.1f | %.3f | %.3f  %.3f | %.3f  %.3f   (%d)"%(N,sd,off,*np.median(R,0),len(R)))

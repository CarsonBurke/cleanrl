"""Bellman residual fit of a value on rows with noisy acts, still body: s'=As+Ba, r=-s'Qs-.1|a|^2, average pay.
Raw rows: r = rho + h(s) - h(s'). Regressor h(s') moves with the act noise, so the fit is biased (double sampling).
Corrected rows: r - r_a.b = rho + h(s) - [h(s') - grad h(s').B b], b = a - m(s). Slopes r_a, B are the true ones.
Bend rows add one unknown constant K: r - r_a.b = rho + h(s) - [h(s') - grad h(s').B b] + b'Kb/2, exact in this body.
(Plus, because the slopes are taken at the act that was issued, not at m)
Last column: the bend read from those rows against the true one, K = 2(.1 I + B'PB).
Pay noise .1 is added in the second block. Prints the error of the quadratic form of h for the noise-free rule, relative, against noise size."""
import numpy as np
r=np.random.default_rng(1);n,m=4,2
A=.9*np.linalg.qr(r.standard_normal((n,n)))[0];B=.4*r.standard_normal((n,m));K=.3*np.linalg.pinv(B)@A;Q=np.eye(n);c=.1
F=A-B@K;P=np.zeros((n,n))
for _ in range(3000):P=Q+c*K.T@K+F.T@P@F
iu=np.triu_indices(n);feat=lambda s:np.stack([s[:,i]*s[:,j] for i,j in zip(*iu)],1)
dfeat=lambda s,d:np.stack([d[:,i]*s[:,j]+s[:,i]*d[:,j] for i,j in zip(*iu)],1)
true=np.array([-(P[i,j]+(P[j,i] if i!=j else 0)) for i,j in zip(*iu)])
N=20000
trueK=2*(c*np.eye(m)+B.T@P@B);ju=np.triu_indices(m)
for noise in(0.,.1):
  print("pay noise",noise)
  for sd in(.05,.1,.2,.4):
      s=np.zeros((N+1,n));a=np.zeros((N,m));b=sd*r.standard_normal((N,m));pay=np.zeros(N)
      for t in range(N):
          if t%50==0:s[t]=r.standard_normal(n)
          a[t]=-K@s[t]+b[t];nx=A@s[t]+B@a[t];pay[t]=-s[t]@Q@s[t]-c*a[t]@a[t]+noise*r.standard_normal()
          s[t+1]=nx
      k=np.arange(N)%50!=49;s0,s1=s[:-1][k],s[1:][k];a_,b_,p=a[k],b[k],pay[k]
      one=np.ones((k.sum(),1));out=[]
      for corr,bend in((0,0),(1,0),(1,1)):
          X=np.hstack([one,feat(s0)-feat(s1)+corr*dfeat(s1,b_@B.T)]);y=p+corr*2*c*(a_*b_).sum(1)
          if bend:X=np.hstack([X,np.stack([.5*(1 if i==j else 2)*b_[:,i]*b_[:,j] for i,j in zip(*ju)],1)])
          w=np.linalg.lstsq(X,y,rcond=None)[0];out.append(np.linalg.norm(w[1:1+len(true)]-true)/np.linalg.norm(true))
      ke=np.abs(w[1+len(true):]-trueK[ju]).max()/np.abs(trueK).max()
      print("act noise %.2f | relative error of h: raw %.4f corrected %.4f with bend %.4f | bend error %.3f"%(sd,*out,ke))

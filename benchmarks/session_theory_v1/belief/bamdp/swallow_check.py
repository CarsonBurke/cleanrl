"""One state: y=.9s+a, pay -s^2-.1a^2+noise, old rule a=-.3s+sd*xi, current rule a=-.5s. True h=-1.2202 s^2, q=-.8762 s, K=2.6405."""
import numpy as np
P=1.025/.84;L=.1-2*P*.4;K=.2+2*P
for sd in(0.,.01,.03,.1,.3):
  out=[]
  for seed in range(40):
    r=np.random.default_rng(seed);N=1000;s=np.zeros(N);a=np.zeros(N);y=np.zeros(N);x=0
    for t in range(N):
        if t%20==0:x=r.standard_normal()
        s[t]=x;a[t]=-.3*x+sd*r.standard_normal();x=y[t]=.9*x+a[t]
    pay=-s**2-.1*a**2+.1*r.standard_normal(N);b=a+.5*s;o=np.ones(N);row=[]
    for Bh in(1.,1.3):
        c=s@(y-a*Bh)/(s@s);fh=lambda s,a:c*s+Bh*a;m=-.5*s;T=lambda H:.1+2*Bh*H*(c-.5*Bh)
        ls=lambda X,z:np.linalg.lstsq(X,z,rcond=1e-10)[0]
        w=ls(np.stack([o,s*s-y*y+2*fh(s,m)*Bh*b,-.5*b*b],1),pay+.2*m*b);row.append(T(w[1]))
        # joint, REML
        X=np.stack([o,s*s-y*y+2*fh(s,m)*Bh*b,-.5*b*b],1);z=pay+.2*m*b;U,sv,_=np.linalg.svd(X/np.linalg.norm(X,axis=0),full_matrices=False);Q=U[:,sv>1e-9];l=b*s;lp=l-Q@(Q.T@l);zp=z-Q@(Q.T@z);G=lp@lp;best=None
        for g in np.r_[0,np.logspace(-6,6,49)]:
            D=g*(lp@zp)/(1+g*G);v=(N-Q.shape[1])*np.log((zp@zp-g*(lp@zp)**2/(1+g*G)))+np.log1p(g*G)
            if best is None or v<best[0]-1e-9:best=(v,D)
        w=ls(X,z-l*best[1]);row.append(T(w[1])+best[1]);row.append(np.std(z-X@w-l*best[1]))
        u=ls(np.stack([o,s*s-y*y+fh(s,a)**2-fh(s,m)**2],1),pay+.1*a*a-.1*m*m);row.append(T(u[1]))
    out.append(row)
  o=np.array(out);e=lambda j:np.median(abs(o[:,j]/L-1));print('old act sd %.2f | right body: tied %.2f joint %.2f (residual sd %.3f) unexp %.3f | slope 30%% high: tied %.2f joint %.2f (residual sd %.3f) unexp %.2f'%(sd,e(0),e(1),np.median(o[:,2]),e(3),e(4),e(5),np.median(o[:,6]),e(7)))
print('hand example: true',-.64*P+.2*L-.02*K,' h=0, K true needs slope',(-1.009+.02*K)/.2,'against',L)

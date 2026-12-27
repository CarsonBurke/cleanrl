# Astra's profiled-bias information: y=x g+xi, s=g+b+eta, b free; Var xi=v, eta=w, cov=r. Against generalized least squares done by brute force.
import numpy as np
rng=np.random.default_rng(0);n=40
for v,w,r in((2.,1.,.6),(1.,3.,-1.2),(5.,.5,0.)):
    x=rng.normal(size=n)+.7;g,b=1.3,-2.
    z=rng.multivariate_normal([0,0],[[v,r],[r,w]],size=n);y=x*g+z[:,0];s=g+b+z[:,1]
    X=np.zeros((2*n,2));X[:n,0]=x;X[n:,0]=1;X[n:,1]=1
    O=np.block([[v*np.eye(n),r*np.eye(n)],[r*np.eye(n),w*np.eye(n)]]);W=np.linalg.inv(O);M=X.T@W@X;m=X.T@W@np.r_[y,s]
    I=M[0,0]-M[0,1]**2/M[1,1];h=m[0]-M[0,1]*m[1]/M[1,1];u=v-r*r/w;xb=x.mean()
    print((v,w,r),'information %.8f %.8f'%(I,n*xb**2/v+((x-xb)**2).sum()/u),'moment %.8f %.8f'%(h,n*xb*y.mean()/v+((x-xb)*(y-y.mean()-r/w*(s-s.mean()))).sum()/u))

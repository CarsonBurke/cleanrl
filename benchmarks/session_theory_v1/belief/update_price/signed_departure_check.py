# Astra's signed departure. (1) Information on one contrast after refitting every nuisance: T + (a0+x-z'u)^2/(t2+h). (2) min_x x^2 + sum w/(t+(d+x)^2), d>0: optimum positive, x/(d+x)=sum w/(t+(d+x)^2)^2. (3) six acts: profile over one signed number against direct minimisation.
import numpy as np
from scipy.optimize import brentq,minimize
r=np.random.default_rng(0)
for _ in range(3):
    n,k=30,4;X=r.normal(size=(n,k));a=X@r.normal(size=k)+r.normal(size=n);z=r.normal(size=k);a0,x,t2=r.normal(),r.normal(),.7
    u=np.linalg.lstsq(X,a,rcond=None)[0];T=((a-X@u)**2).sum();h=z@np.linalg.solve(X.T@X,z)
    M=np.c_[a,X];g=np.r_[a0+x,z];S=M.T@M+np.outer(g,g)/t2;print('information %.8f, brute %.8f'%(T+(a0+x-z@u)**2/(t2+h),1/np.linalg.inv(S)[0,0]))
for d in(.01,.1,.5):
    for s in(.3,.9,4.):
        w=s*np.array([.5,.5]);t=np.array([1.,1.]);f=lambda x:x*x+(w/(t+(d+x)**2)).sum();L=lambda x:(w/(t+(d+x)**2)**2).sum()
        x=brentq(lambda x:x-(d+x)*L(x),0,50);g=np.linspace(-6,6,1200001);b=g*g+sum(wi/(ti+(d+g)**2) for wi,ti in zip(w,t));print('contrast already there %.2f, need %.1f: go on by %.4f | grid %.4f'%(d,s,x,g[b.argmin()]))
for _ in range(3):
    D=r.normal(size=(5,6))*.5;q=r.normal(size=6)*.3;v=r.normal(size=6)*2;C=np.eye(6);W=D.T@D
    def prof(e):zz=np.linalg.solve(W+e*e*C,v-e*q);return e*e+(v-e*q)@zz
    es=np.linspace(-8,8,160000);es=es[np.abs(es)>1e-3];p=min(minimize(lambda e:prof(e[0]),[e0],method='Nelder-Mead',options=dict(xatol=1e-10,fatol=1e-13)).fun for e0 in(-4,-2,-1,-.3,.3,1,2,4))
    full=lambda x:v@np.linalg.solve(W+np.outer(q+x,q+x),v)+x@x
    print('six acts: profile %.6f, direct %.6f'%(p,min(minimize(full,r.normal(size=6)*s,method='BFGS').fun for s in(.3,1,2,3) for _ in range(20))))

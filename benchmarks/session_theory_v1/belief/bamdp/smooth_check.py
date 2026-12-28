import numpy as np
from scipy.optimize import minimize
z=np.linspace(-1,1,20001); f=lambda y:np.trapz(y,z)
e=0
for g,W,s in((.5,10,.3),(.9,4,1.),(.7,40,.8)):
    pz=.5*np.ones_like(z); m=g*s*s*z; e=max(e,abs(-s*s+W*f(pz*m*m)-(-s*s+W*g*g*s**4/3)),abs(W*f(pz*abs(m))-W*g*s*s/2))
print("latched body: Q error %.1e"%e)

from scipy.interpolate import CubicSpline
sg=.5; J=1/sg**2; x=np.linspace(-4,4,321); dx=x[1]-x[0]; phi=lambda t:np.exp(-t*t/2/sg**2)/np.sqrt(2*np.pi)/sg; L=np.linspace(0,10,201); U=np.concatenate([[0],np.geomspace(.03,1,36)])
def step(Vn,d):
    m=d*np.tanh(L/2); best=np.full(len(L),-9.); arg=np.zeros(len(L)); p=1/(1+np.exp(-L)); S=CubicSpline(L,Vn,bc_type=('not-a-knot',(1,0.)))
    for u in U:
        A=(1+d)/2*phi(x-u)+(1-d)/2*phi(x+u); B=(1-d)/2*phi(x-u)+(1+d)/2*phi(x+u); v=S(np.minimum(abs(L[:,None]+np.log(A/B)),10))
        q=2*abs(m)*u-u*u+((p[:,None]*A+(1-p)[:,None]*B)*v).sum(1)*dx; b=q>best+1e-11; best[b]=q[b]; arg[b]=u
    return best,arg
C=[0.]; [C.append((C[-1]+np.sqrt(C[-1]**2+4))/2) for _ in range(9)]
for h in (2,3,5,8):
    out=[]; d0=(J*C[h-1]**2)**-.25
    for k in (.9,.98,1.02,1.1,1.25):
        V=np.zeros(len(L))
        for i in range(h): V,a=step(V,k*d0)
        out.append((k,round(float(a[0]),3),"%.1e"%V[0]))
    print(h,"places, threshold delta %.3f: (delta/threshold, first departure, gain)"%d0,out,flush=True)

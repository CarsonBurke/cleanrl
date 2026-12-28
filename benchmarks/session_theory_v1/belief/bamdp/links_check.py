import numpy as np, sympy as sp
from scipy import stats,special
r=np.random.default_rng(0)
z=sp.symbols('z0:3');R=sum(q*q for q in z);G=(1-R)**5
D=sp.diff(G,z[0],z[2]);h=sp.expand(sp.diff(D,z[0],2)-sp.diff(D,z[1],2)-sp.diff(D,z[2],2));hf=sp.lambdify(z,h,'numpy')
n=6_000_000;Z=r.normal(size=(n,3));Z*=(r.random(n)**(1/3)/np.linalg.norm(Z,axis=1))[:,None];H=hf(*Z.T);p0=3/4/np.pi
g=np.linspace(-1,1,161);X=np.stack(np.meshgrid(g,g,g,indexing='ij'),0).reshape(3,-1);X=X[:,(X**2).sum(0)<=1];hm=np.abs(hf(*X)).max();dm=p0/hm
print("max|h| %.1f, largest delta %.2e"%(hm,dm))
w=dm*H/p0  # relative density change, delta=max
nv=lambda a:np.array([1,np.cos(np.pi*a),np.sin(np.pi*a)])/2**.5
print("moment changes (se):",[("%.1e"%(w*f).mean(),"%.0e"%((w*f).std()/n**.5)) for f in (1+0*w,Z[:,0]*Z[:,2],Z[:,0]**2*Z[:,2],Z[:,0]**3*Z[:,2])])
Hp=np.polynomial.polynomial.Polynomial([1,0,-1])**6*(np.pi/6);H2,H3=Hp.deriv(2),Hp.deriv(3)
for a in (.4,.7):
    x=Z@nv(a);th=Z@nv(1);k=(1+np.cos(np.pi*a))*np.sin(np.pi*a)/2;y=np.linspace(-1,1,20001);dy=y[1]-y[0]
    for nm,f in (("sin4x",lambda t:np.sin(4*t)),("|x|>.3 sign",lambda t:np.sign(t)*(abs(t)>.3))):
        print("a",a,nm,"law change %.1e | link: sampled %.5f +- %.5f formula %.5f"%((w*abs(x)**1.5).mean(),(w*th*f(x)).mean(),(w*th*f(x)).std()/n**.5,(-dm*k*H3(y)*f(y)).sum()*dy))
y=np.linspace(-1,1,40001);dy=y[1]-y[0];gy=.75*(1-y*y);A=np.linspace(-1,1,4001);c=.1
def F(dl): return np.array([-c*a*a+np.maximum(abs((1-np.cos(np.pi*a))/2*y*gy-dl*(1+np.cos(np.pi*a))*np.sin(np.pi*a)/2*H3(y))-c*gy,0).sum()*dy for a in A[::4]])
A4=A[::4];F0=F(0)
for s in (.1,.5,1):
    Fp,Fm=F(s*dm),F(-s*dm);l=(Fp.max()+Fm.max())/2-((Fp+Fm)/2).max();print("delta/max",s,"best first act + %.3f, - %.3f"%(A4[Fp.argmax()],A4[Fm.argmax()]),"best value %.4f (delta=0 %.4f) loss from missing the sign %.2e, share %.3f, loss/delta-frac %.2e"%(Fp.max(),F0.max(),l,l/F0.max(),l/s))
print("SMOOTH: 1/p rests (cap tau=.5) by dims; also tau .7,.9")
cap=lambda d,t:.5*stats.beta.sf(t*t,.5,(d-1)/2)
for d in (2,3,6,7,10,17,20,30,60):
    u=np.linspace(.5001,1,4000);pe=(cap(d,.5/u)/u**2).max()
    print(d,"1/p %.1f; surely rests to T=%.1f, surely moves after %.1f | tau.7: %.3g tau.9: %.3g"%(1/cap(d,.5),1/pe-1,1/cap(d,.5)+2*d-1,1/cap(d,.7),1/cap(d,.9)))
u=np.linspace(.01,.499,5000);hh=np.exp(-1/u**2-1/(.25-u**2));i=(hh*u).argmax();print("largest shared pay signal /M (eps=.5): %.2e at radius %.2f"%(.5*(hh*u)[i],u[i]))
s=np.linspace(.5005,1,200001);ps=np.exp(-(1-s)/(s-.5));d2=np.gradient(np.gradient(ps,s),s);print("max|psi'| %.2f max|psi''| %.1f"%(np.gradient(ps,s).max(),abs(d2[5:-5]).max()))
from scipy.optimize import brentq
c4=.25;L=lambda f:.5*((1-f)*np.log(4*(1-f)/(1-c4))-(2-f)*np.log(2-f));print("f* %.4f"%brentq(L,.25,.4),"L(0) %.4f"%L(0))
# fixed stroke, simulated two-turn value and first-stroke-1 loss
for j in (2,4):
    e=.25;t=np.linspace(0,1,100001);B=-.25*(e*t)**(2/j)+t*(.75+e*(1-t));print("stroke j",j,"best |a| %.4f loss %.4f"%((e*t[B.argmax()])**(1/j),1.5-B.max()))

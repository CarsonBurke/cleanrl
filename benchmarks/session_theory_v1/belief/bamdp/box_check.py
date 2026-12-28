import numpy as np,math,itertools
from scipy.optimize import brentq
g0=np.random.default_rng(0);P=lambda v:np.clip(v,-1,1)
def hs(a,s,v):
    D=P(a+s)-a;return a+s-v,D,np.sign(D)*np.sqrt(np.maximum(2*s*D-D*D,0))
lam=lambda r:brentq(lambda l:-math.log1p(-l/2)/l-r,1e-9,2-1e-13)
print('lambda(1),(2)',lam(1.),lam(2.))
# 1. one-row drop: general concave smooth scores, rank-deficient J, K/L from .7 to 3
mn=dict(canon=9.,half=9.,squares=9.,ineq=9.);cnt=0
for _ in range(6000):
    d=int(g0.integers(1,4));A=g0.normal(size=(d,d));H=A@A.T*g0.uniform(0,.5);B=g0.normal(size=(2,d));w_=g0.uniform(0,2,2)*g0.choice([1,3]);sh=g0.normal(size=2);c=g0.normal(size=d)*g0.choice([.5,3,8])
    L=np.linalg.eigvalsh(H+(B.T*w_)@B)[-1]
    q=lambda a:c-H@a-B.T@(w_*np.tanh(B@a+sh));f=lambda a:c@a-a@H@a/2-w_@np.log(np.cosh(B@a+sh))
    x=np.zeros(d)
    for _ in range(3000):
        y=P(x+q(x)/L)
        if abs(y-x).max()<1e-14:break
        x=y
    else: continue
    n=np.where(abs(x)==1,q(x),0.);k=int(g0.integers(1,5));J=g0.normal(size=(d,k));b=np.linalg.norm(J,2)*g0.uniform(1,1.5)
    z=g0.normal(size=k)*g0.choice([.3,2,10]);v=J@z;a=P(v);m=f(x)-f(a)
    if m<1e-7:continue
    cnt+=1;K=L*g0.uniform(.7,3)
    for i,h in enumerate(hs(a,q(a)/K,v)):
        dz=J.T@h/b**2;dr=lambda w:2*(w-v)@h-b*b*(dz@dz)
        mn['canon']=min(mn['canon'],(dr(x+n/K)*K-lam(K/L)*m-(2-lam(K/L))*n@(x-a))/m)
        if i and K>=L:
            c_=n/K*g0.uniform(.5,1,d) if g0.random()<.5 else n/K*g0.choice([.5,1],d)
            mn['half']=min(mn['half'],(dr(x+c_)*K-m)/m)
    if K>=L:mn['squares']=min(mn['squares'],m-K*(hs(a,q(a)/K,v)[2]**2).sum()/2)
print('cases',cnt,'min slack',mn)
# 2. sharp example: relative drop K*drop/m as eps->0, K=L=1
l1=lam(1.);xx=(np.arange(200000)+.5)/200000;W=2-l1*xx
for ep in(.1,.01,.001):
    l=ep/W;C=1-ep;q1,q2=(l*l/C).mean(),l.mean();print('sharp eps',ep,(2*q1-q1**2-q2**2)/(xx*l*l/C).mean())
# 3. rotations: angle steps Delta_t; target 2 J'1, squared movement 8 sum Delta^2
def rot(T,kind,D):
    z0=z1=0.;v0=v1=0.;L=0;o=[];S=0;nx=100
    for t in range(1,T+1):
        a0=max(-1,min(1,v0));a1=max(-1,min(1,v1));d0,d1=1-a0,1-a1;L+=d0+d0*d0/2+d1+d1*d1/2
        if kind=='raw':v0=v1=2.
        elif kind=='act':v0+=d0;v1+=d1
        else:v0+=math.sqrt(d0*d0+2*d0);v1+=math.sqrt(d1*d1+2*d1)
        if t==nx:o.append(round(L,2));nx*=10
        th=D(t);S+=8*th*th;c,s=math.cos(th),math.sin(th);v0,v1=c*v0-s*v1,s*v0+c*v1
    return o,round(S,2)
for nm,D in(('log',lambda t:math.log((t+1)/t)),('t^-.6',lambda t:t**-.6)):
    for k in('raw','act','root'):print('rotation',nm,k,rot(10**6,k,D))
# 4. martingale target, root write: exact average over all sign paths
T=12;eps=np.array(list(itertools.product([-1,1],repeat=T)));Kq=1.;th=np.cumsum(np.r_[0,1/np.arange(1,T)]);amp=np.array([.7,1.6])
u=np.zeros((len(eps),2))+[1.5,.3];z=np.zeros_like(u);d2=(u[0]@u[0]);S2=X2=0
for t in range(T):
    c,s=math.cos(th[t]),math.sin(th[t]);J=np.array([[c,-s],[s,c]]);v=z@J.T;tt=u@J.T;a=P(v);x=P(tt)
    X2+=(((a-tt)**2).sum(1)-((x-tt)**2).sum(1)).mean()/2;z=z+hs(a,tt-a,v)[2]@J
    if t<T-1:
        D=eps[:,[t]]*amp/(t+1)*np.array([1,(-1)**t]);S2+=(D**2).sum(1).mean();u=u+D
print('martingale X',X2**.5,'bound',(2*S2)**.5+(d2+3*S2)**.5)
# 5. filters under read errors: charge (6) and raw comparison (scalar bend kappa..K, random J, common u)
w6=wr=9.
for _ in range(1500):
    k=2;u=g0.normal(size=k)*3;z=g0.normal(size=k)*3;zr=z.copy();y=np.zeros(k);yr=g0.normal(size=k);b=2.;K=1.
    kap=g0.uniform(.2,1);start=((z-u)**2).sum();sr=((zr-yr)**2).sum();sm=ch=smr=cr=0
    for t in range(30):
        J=g0.normal(size=(2,k));J*=b*g0.uniform(.3,1)/np.linalg.norm(J,2);e=g0.normal(size=2)*.5;h_=g0.uniform(kap,1,2)
        w0=J@u;x=P(w0);n=K*(w0-x);qf=lambda a:n+h_*(x-a);mf=lambda a:n@(x-a)+(h_*(x-a)**2).sum()/2 # canonical lift = Ju
        v=J@z;a=P(v);h=hs(a,qf(a)/K,v)[2];hh=hs(a,(qf(a)+e)/K,v)[2];vt=J@(z-y-u)+w0
        R=h@h-((J.T@h)**2).sum()/b**2;sm+=mf(a);ch+=max(0,2*(vt-a)@h-R);y=y+J.T@(hh-h)/b**2;z=z+J.T@hh/b**2
        v=J@zr;a=P(v);Jy=J@yr;lo=x+n/2/K;w=np.where(n>0,np.maximum(Jy,lo),np.where(n<0,np.minimum(Jy,lo),lo))
        l=a-P(v+w-Jy);smr+=mf(a);cr+=(2*K*K/kap-K)*l@l+max(0,-n@l)
        zr=zr+J.T@(a+(qf(a)+e)/K-v)/b**2;yr=yr+J.T@(w0+e/K-Jy)/b**2
    w6=min(w6,K*b*b*start+K*ch-sm);wr=min(wr,K*b*b*sr+cr-smr)
print('min slack (6) sum',w6,'raw comparison',wr)
# 6. same feature, targets +-1/2 : root vs the best fixed weight
z=0;L=0
for t in range(1000):c=.5*(-1)**t;L+=(z-c)**2/2;z+=c-z
print('unrealizable: root per turn',L/1000,'fixed 0',.125)
# 7. actor v=z1*z2, target 1 beyond nothing: local-slope root, b^2=|J|^2
for z in((0.,0.),(.1,-.1),(.05,.05),(-1.,.2)):
    z=np.array(z);L=0
    for t in range(2000):
        v=z[0]*z[1];a=P(v);q=2-a;L+=q*q/2-.5;J=z[::-1].copy();h=float(hs(np.array([a]),np.array([q]),np.array([v]))[2][0]);n=J@J
        if n>0:z=z+J*h/max(n,1.)
    print('net v=z1z2 start loss',round(L,2),'end',z.round(2))

import numpy as np
from scipy.optimize import minimize
g=np.random.default_rng(0)
# --- Note 1: scalar body, standing rule rests, so Q^pi=pay
def life(a,rho,D,c,de,ka,Rk=None):
    x=0;R=h2=j2=e2=0
    for u in a:
        s=de+(c*x if Rk is None else c*max(x-Rk,0)); m=ka*(s*s/2 if abs(s)<=1 else abs(s)-.5); A=ka*(s*u-u*u/2)
        R+=A;h2+=m;j2+=m-A;e2+=u*u; x=rho*x+D*u
    return R,h2,j2,e2
sl=[];gr=[];rat=[]
for _ in range(300):
    rho,D,ka=g.uniform(0,.9),g.uniform(.2,2),g.uniform(.3,3); al=g.uniform(.02,.48); c=al*(1-rho)/D; de=g.uniform(0,1); T=12
    f=lambda a:-life(a,rho,D,c,de,ka)[0]
    o=minimize(f,np.full(T,.5),bounds=[(-1,1)]*T)
    for a in (o.x,g.uniform(-1,1,T)):
        R,h2,j2,e2=life(a,rho,D,c,de,ka); M2=T*ka*de**2/2
        gr.append(abs(R-(h2-j2))); sl.append(M2/(1-2*al)-R); sl.append(np.sqrt(M2)+c*np.sqrt(ka/2)*D/(1-rho)*np.sqrt(e2)-np.sqrt(h2)); sl.append(np.sqrt(2/ka)*(np.sqrt(h2)+np.sqrt(j2))-np.sqrt(e2))
print('N1 identity err',max(gr),'min slack',min(sl))
for T in (10,100,10000):
    rho,D,al=.8,1,.3;c=al*.2; de=1-2*al
    r=life(np.ones(T),rho,D,c,de,1)[0]/(T*de**2/2/(1-2*al))
    Rk=D*(1-rho**3)/(1-rho); a2=.3; c2=a2*(1-rho)/(D*rho**3)
    r2=life(np.ones(T),rho,D,c2,1-2*a2,1,Rk)[0]/(T*(1-2*a2)/2)
    print('  T',T,'earned/bound',round(r,4),'k=3 version',round(r2,4),'alpha=.6,delta=0 earned per turn',round(life(np.ones(T),rho,D,.12,0,1)[0]/T,4))
# N1 identity sum N = R-M^2 fails when only Q^pi gaps are unpooled
a=np.linspace(-1,1,2001);Qs=[np.maximum(a*z,0) for z in(1,-1)];B=(Qs[0]+Qs[1])/2;print('N1 pooled Q*: R',1.0,'M2',0,'W',1-B.max(),'N',B.max()-B[1000])
# --- Note 2
for d in(.1,.001):print('factor two',4*d*(1-d)**2/(2*d*(1-d)))
# random joined histories: finite sample space, partitions
w=1e9;w2=1e9
def ce(z,lab,p):
    o=np.zeros_like(z)
    for l in np.unique(lab):
        i=lab==l;o[i]=(p[i]@z[i])/p[i].sum()
    return o
for _ in range(500):
    n=24;p=g.dirichlet(np.ones(n));T=7;k=int(g.integers(0,4));ZX=g.normal(size=n);ZY=ZX+g.normal(size=n)*.5
    nx,ny=g.integers(0,2,(T,n)),g.integers(0,2,(T,n)) # own new readings
    nx[0]=ny[0]=0
    lab=lambda cols:np.unique(np.array(cols).T,axis=0,return_inverse=True)[1].ravel()
    nr=lambda u:np.sqrt(p@u**2); B=B2=FJ=0
    H0=None
    for t in range(T):
        s=max(t-k,0); X=lab(list(nx[:t+1])+list(ny[:s+1]));Y=lab(list(ny[:t+1])+list(nx[:s+1]));H=lab(list(nx[:t+1])+list(ny[:t+1]))
        b,c=ce(ZX,X,p),ce(ZX,Y,p);B+=nr(b-c)**2;h=ce(ZX,H,p)
        w=min(w,(nr(h-b)+nr(h-c))**2-nr(b-c)**2)
        B2+=nr(ce(ZX,X,p)-ce(ZY,Y,p))**2;FJ+=nr(ce(ZX,H,p)-ce(ZY,H,p))**2
    v=lambda z:nr(z-p@z)
    w=min(w,k*v(ZX)**2-B); w2=min(w2,np.sqrt(FJ)+np.sqrt(k)/2*(v(ZX)+v(ZY))-np.sqrt(B2))
print('N2 min slack (1),(2)',w,'general delay',w2)
ep=.01;aa=np.linspace(-1,1,401);print('two-turn best',((1-aa)**2/8-ep*(1-aa)**2).max(),.5-4*ep,'bound R^2',(2/(2*2**.5))**2)
th=g.uniform(0,2*np.pi,5);ang=np.pi*(1-aa)/2;print('circle best',((2-2*np.cos(ang))/8-ep*(1-aa)**2).max(),'>=',.5-4*ep)
# --- Note 3: (1),(2) with quadrature-free deterministic smooth body, one hidden parameter averaged
F=lambda x,a,t:.6*np.sin(x+a)+.3*x*a+.1*t; r=lambda x,a:np.cos(x)*a-a*a/2+.2*x*x
pi=lambda x,l:.4*np.sin(x)+l*(.7+np.cos(x))+l*l*x*.5; TT=5
def V(x,t,l=0,th=.3):
    s=0
    for q in range(t,TT):
        u=pi(x,l);s=s+r(x,u);x=F(x,u,th)
    return s
def Q(x,u,t,th):return r(x,u)+V(F(x,u,th),t+1,0,th)
h=1e-3; res=np.zeros(4)
for th_ in(.3,-.8):
    J=lambda l:V(.2,0,l,th_); res[0]+=(J(h)-2*J(0)+J(-h))/h**2
    path=lambda l:[.2]+[None]*(TT-1)
    def P(l):
        x=.2;o=[]
        for t in range(TT):o.append(x);x=F(x,pi(x,l),th_)
        return o
    X0,Xp,Xm=P(0),P(h),P(-h); L=.2;tel=0
    XL=P(L)
    for t in range(TT):
        x=X0[t];xi=(Xp[t]-Xm[t])/(2*h);u=pi(x,0);d=(pi(x,h)-pi(x,-h))/(2*h);e=(pi(x,h)-2*u+pi(x,-h))/h**2
        qf=lambda y:(Q(y,pi(y,0)+h,t,th_)-Q(y,pi(y,0)-h,t,th_))/(2*h)
        gg=lambda y:qf(y)*(pi(y,h)-pi(y,-h))/(2*h)
        res[1]+=d*d*(Q(x,u+h,t,th_)-2*Q(x,u,t,th_)+Q(x,u-h,t,th_))/h**2+qf(x)*e+2*xi*(gg(x+h)-gg(x-h))/(2*h)
        A=lambda y,l:Q(y,pi(y,l),t,th_)-Q(y,pi(y,0),t,th_)
        res[3]+=A(XL[t],L)-A(x,L); tel+=A(x,L)
    res[2]+=J(L)-J(0)-tel
print('N3 bend direct/(1)',res[0],res[1],' (2)',res[2],res[3])
# (6): F contracting, r smooth
Fx=lambda x,W:.5*x+.3*np.sin(x)*W[0]+W[0]-.4*W[1]+.2*W[1]**2; rr=lambda x,W:x+.7*x*x-1.0*W[0]+W[0]*x+W[1]**2+cc*W[0]+dd*W[1]
def X(W):
    x=0
    for _ in range(200):x=Fx(x,W)
    return x
cc=dd=0;Js=lambda l:rr(X((l,l)),(l,l)); cc=-(Js(1e-4)-Js(-1e-4))/2e-4
gv=[(rr(X(tuple(1e-4*v)),1e-4*v)-rr(X(tuple(-1e-4*v)),-1e-4*v))/2e-4 for v in np.eye(2)]
bend=(Js(1e-3)-2*Js(0)+Js(-1e-3))/1e-6;p=1/(1-.5)
x=.5
for i in range(1,200001):
    s=i**-.4;W=np.array([s+s**1.5,s]) ;xn=Fx(x,W)
    if i in(100,2000,40000,200000):print('N3 (6) i',i,'raw',2*rr(x,W)/s**2,'corrected',2*(rr(x,W)-gv[0]*s**1.5+p*(xn-x))/s**2,'bend',bend)
    x=xn
# (7) shift-free with N = whole space
f=lambda l,xx:(lambda V:0)(0)
Hm=g.normal(size=(3,3));Hm=Hm+Hm.T;g1=g.normal(size=3);VV=g.normal(size=(14,3));t=np.array([1,1,0.])
C=np.vstack([np.ones(14),VV.T,[VV[:,i]*VV[:,j] for i in range(3) for j in range(i,3)]]);rhs=np.r_[0,0,0,0,[t[i]*t[j] for i in range(3) for j in range(i,3)]]
al=np.linalg.lstsq(C,rhs,rcond=None)[0];S=VV+np.array([5,-3,0]);y=2+S@g1+.5*np.einsum('ij,jk,ik->i',S,Hm,S);print('(7) read',2*al@y,'true',t@Hm@t)
# sharp tapes
i=np.arange(1,6);ai=1/(i+1);print('tapes',abs((1-ai)/i-ai).max(),[(s+s*s)-s-s*s for s in(.1,.3)])
J=lambda l,c,b:-l*l/2+2*c*l*b-b*b
print('(3) bends',[2*J(1,c,1) for c in(1,0)],'nonlinear finite',J(1,1,1))

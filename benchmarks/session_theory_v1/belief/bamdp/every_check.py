"""Exact checks for AstraEveryTurn. No sampling of bodies: second moments are propagated exactly."""
import os
os.environ.setdefault('OMP_NUM_THREADS','1');os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
import numpy as np
g=np.random.default_rng(0)
# 1. Joint witness. Hidden b*~N(0,tau2), reading noise v each row (independent of acts). b=posterior mean.
# x'=rho x+D a, pay -(a-b*-c x)^2/2, command a=z, write z'=z-(K_t/V)(a-u_t): exact slope of the learner's own Q
# at the command issued, so Q contains the effect of a on place AND on the write. J=1,h=1,mu=1,b=1.
def witness(T,rho=.5,D=.3,c=.3,tau2=1.,v=1.,V=2.3,z0=.5,ph=0.):
    P=1/(1/tau2+np.arange(T+1)/v); inn=P[:-1]-P[1:]
    H=np.zeros((3,3)); Ks=np.zeros(T);U=np.zeros((T,3));M=np.zeros((T,3,3));dirs=np.zeros((T,3))
    q=np.array([-c,0,-1.]) # a-b-cx = a+q.s
    for t in reversed(range(T)):
        K=1.
        for _ in range(200):
            w=np.array([D,-ph*K/V,0]); K=1-w@H@w
        w=np.array([D,-ph*K/V,0]); w0=np.array([D,(1-ph)*K/V,0]); F=np.diag([rho,1-(1-ph)*K/V,1.])
        # stationarity at a=u: -(u+q s)+w'H(F s+w0 u)=0
        U[t]=(w@H@F-q)/(1-w@H@w0)
        F2=F+np.outer([0,K/V,0],U[t]) # s'=F2 s + w a
        # check that the best forced act really is u, for the writer that uses this u
        s=g.normal(size=3);Q=lambda a:-(a+q@s)**2/2+(F2@s+w*a)@H@(F2@s+w*a)/2
        a=U[t]@s;assert abs(Q(a+1e-3)-Q(a-1e-3))<1e-9 and abs(Q(a)-Q(a+1)-K/2)<1e-8
        ez=np.array([0,1.,0]);M[t]=F2+np.outer(w,ez);r=ez+q
        H=-np.outer(r,r)+M[t].T@H@M[t];Ks[t]=K;dirs[t]=w
    assert Ks.max()<=V/2
    S2=np.outer([0,z0,0],[0,z0,0]);d2=(U[0]@[0,z0,0]-z0)**2;Sm=SS=loss=0;s0=S2.copy()
    pay=0
    for t in range(T):
        e=np.array([0,1,0])-U[t];Sm+=Ks[t]/2*(e@S2@e);r=np.array([0,1,0])+q;pay-=r@S2@r/2
        if t<T-1:
            L=U[t+1]@M[t]-U[t];SS+=L@S2@L+U[t+1][2]**2*inn[t]
        S2=M[t]@S2@M[t].T;S2[2,2]+=inn[t]
    # Bayes: state (x,b), pay -(a-b-cx)^2/2 can be made zero every turn
    lossv=-pay
    k=Ks.min();cc=np.sqrt(2*V/k);S=np.sqrt(SS);R=cc*S+np.sqrt(d2+(1+cc*cc)*SS)
    A=np.zeros((T,T));Del=np.zeros((T,3)) # row t: sqrt(K/2)*(e_z-U).Delta as function of departures
    Phi=np.zeros((3,T))
    for t in range(T):
        A[t]=np.sqrt(Ks[t]/2)*(np.array([0,1,0])-U[t])@Phi
        Phi=M[t]@Phi;Phi[:,t]+=dirs[t]
    al=np.linalg.norm(A,2)*np.sqrt(2/k)
    idle=0;x2=np.array([[0,0],[0,0.]]) # never writes
    s=np.outer([0,z0,0],[0,z0,0]);N=np.diag([rho,1.,1.]);N[0,1]=D
    for t in range(T):
        r=np.array([0,1,0])+q;idle+=r@s@r/2;s=N@s@N.T;s[2,2]+=inn[t]
    return dict(K=(Ks.min().round(3),Ks.max().round(3)),uz=abs(U[:-1,1]).max().round(4),alpha=al.round(3),d2=round(d2,3),S2=SS.round(3),sum_m=Sm.round(3),bound_m=(V*R*R).round(2),loss=lossv.round(3),bound=(V*R*R/(1-2*al)).round(2),never_writes=round(idle,1))
for ph,V,c in((0,2.3,.3),(0,2.3,.1),(.05,2.6,.1),(.1,2.6,.1),(.2,2.6,.1),(.5,4.,.1)):
  for T in(5,50,500,1500):
    try:print("ph",ph,"V",V,"c",c,"T",T,{k:np.array(x).tolist() for k,x in witness(T,V=V,c=c,D=.2,ph=ph).items()})
    except AssertionError:print("ph",ph,"V",V,T,"fails: no fixed point or V<2K")
# 2. Tracking bound incl. aggregate/tolerant version, cyclic + random features, exact second moments
wm=9;wt=9
for _ in range(2000):
    n=int(g.integers(1,4));h=n;T=n*int(g.integers(2,12));Bm=np.linalg.qr(g.normal(size=(n,n)))[0]*g.uniform(.5,1.5)
    V=2*np.linalg.norm(Bm[0])**2;rho=g.uniform(.4,1);noise=g.uniform(0,.5)*g.integers(0,2)
    J=[Bm[t%n]*g.uniform(.6,1) for t in range(T)];mu=min(sum(np.outer(J[t+i],J[t+i]) for i in range(n)).trace()*0+np.linalg.eigvalsh(sum(np.outer(J[t+i],J[t+i]) for i in range(n)))[0]/n for t in range(0,T,n))
    b=max(map(np.linalg.norm,J));D=g.normal(size=(T,n))*g.uniform(0,1);
    if g.random()<.5:D=np.abs(D)
    D[-1]=0;e=g.normal(size=n);E=np.outer(e,e);d2=e@e;mean=e.copy();sm=0;N2=0;S2=(D**2).sum()
    # g=rho_t*J^T J(-e)+noise ; <g,-e>=2 rho_t m ; choose rho_t so that ratio is rho>=... aggregate
    for t in range(T):
        A=np.outer(J[t],J[t]);sm+=.5*np.trace(A@E)
        Mx=np.eye(n)-(rho/V)*A # step eta=rho/V on exact slope plus noise
        E=Mx@E@Mx.T+(rho/V)**2*noise**2/n*np.eye(n);mean=Mx@mean
        N2+=noise**2
        E=E-np.outer(mean,D[t])-np.outer(D[t],mean)+np.outer(D[t],D[t]);mean=mean-D[t]
    f=(1+b/mu**.5)*np.sqrt(h*(h-1)/2);c=np.sqrt(2*V/(rho**2*mu))+f;S=S2**.5;nn=(rho/V)*N2**.5
    R=c*S+np.sqrt(d2+(1+2*f+c*c)*S2+nn**2+2*(1+f)*nn*S);wt=min(wt,V/rho**2*R*R-sm)
print('min slack tolerant (4)-(5), h=1..3',wt)
# 3. sparse-use example with exact slope: V=1 breaks (1); V=2 and half slope/V=1/2 compared
for ga,V in((1,1),(1,2),(.5,.5)):
    e=1.;print('gamma',ga,'V',V,'(1) ok',ga>=.5 and ga**2<=V/2,'step/e',ga/V,end=' ')
    z=0;cost=0
    for j in range(200):u=1-j%2;cost+=(z-u)**2/2;z+=ga/V*(u-z)
    print('cost per test',cost/200)
# 4. floor of read noise, fixed scalar target, exact E e^2: constant step vs 1/(V+gamma t/2)
for T in(100,1000,10000):
    o=[]
    for sch in(0,1):
        e2=1;s=0;V=2
        for t in range(T):
            eta=1/(V+(.25*t if sch else 0));s+=e2/2;e2=(1-eta)**2*e2+eta**2*.25
        o.append(round(s,2))
    print('noise floor T',T,'constant step',o[0],'shrinking',o[1])
# 5. edge: slope 1 outward, distance eps to limit: m/|e|^2
print('edge m/|e|^2',[eps/eps**2 for eps in(.1,.01,.001)])
# 6. moments of g=J'xi(xi.q)
J=g.normal(size=(2,3));q=g.normal(size=2);x,w=np.polynomial.hermite_e.hermegauss(10);w=w/w.sum()
print('E|g|^2',sum(w[i]*w[j]*((J.T@np.array([x[i],x[j]]))**2).sum()*(x[i]*q[0]+x[j]*q[1])**2 for i in range(10) for j in range(10)),np.trace(J@J.T)*(q@q)+2*((J.T@q)**2).sum())

import numpy as np,time
from scipy.stats import norm
t0=time.time();g=np.random.default_rng(0)
# ---- (2),(3),(5) clipped Gaussian with atoms, exact expectations by quadrature
xg,wg=np.polynomial.legendre.leggauss(400)
def law(m,s):
    return np.r_[-1,xg,1],np.r_[norm.cdf((-1-m)/s),wg*norm.pdf((xg-m)/s)/s,norm.sf((1-m)/s)]
for m in(0.,.8,1.,1.2):
    s=.1;A,p=law(m,s);E=lambda f:(p*f).sum();mu=E(A);b=A-mu;sc=np.sqrt(E(b*b));y=b/sc
    Z=np.stack([y**0,y,y**2,y**3]);M=(Z*p)@Z.T;dz=np.array([0,1/sc,0,3/sc]);t=np.linalg.solve(M,dz)@Z
    q,h,c=.7,2.,5.;F=c+q*A-h*A*A/2;dF=q-h*A;u=.4;d=u-A
    k=.3+.8*b;Z2=Z[:3];cc=np.array([0,.3/sc,2*.8*sc/sc]);mult=np.linalg.solve((Z2*p)@Z2.T,cc)@Z2
    S=np.where(A==-1,-norm.pdf((-1-m)/s)/(s*norm.cdf((-1-m)/s)),np.where(A==1,norm.pdf((1-m)/s)/(s*norm.sf((1-m)/s)),(A-m)/s**2));pin=norm.cdf((1-m)/s)-norm.cdf((-1-m)/s)
    print('m %.1f inside %.3f | slope err %.1e, vote charge minus E[R] %.1e, (5) err %.1e | sd multiplier*sigma: cubic %.2f, 1/sd(A) %.2f, (5) with k=1ish %.2f, face bound %.2f | loc score: E[S b] - inside %.1e'%(m,pin,E(t*F)-E(dF),E((dF-t*F)*d)-E(F),E(k*dF)-E(mult*F),np.sqrt(E(t*t))*s,s/sc,np.sqrt(E(mult**2))/.3*s,s*np.sqrt(27*max(0,2-3*pin)**2/4/pin),E(S*b)-pin))
# ---- later centred terms under a held private draw: centre at public vs fresh law
n=400000;xd=g.standard_normal(n);A0=xd+.5*g.standard_normal(n);A1=xd+.5*g.standard_normal(n);r=1/1.25
print('held draw: E[A0*C1] centred at old marginal mean %.3f, given A0 %.3f, given private draw %.3f'%((A0*A1).mean(),(A0*(A1-r*A0)).mean(),(A0*(A1-xd)).mean()))
# ---- point 6. x+=rho x+b+om, pay c'x+eps, slope of act v=c/(1-rho); critic v-D; body exact
def run(rho,tau,om,Ks,T=3000,n=300,p=6,sg=.1,seed=1,ctrl=True):
    r=np.random.default_rng(seed);D=tau*r.standard_normal((n,p));v=np.full(p,.4);vh=v-D
    ep=np.sqrt(np.maximum(1-(om*np.linalg.norm(vh,axis=1))**2,.05))
    x=r.standard_normal((n,p))*np.sqrt((sg**2+om**2)/(1-rho**2));bs=np.zeros((T,n,p));de=np.zeros((T,n));xs=np.zeros((T,n,p))
    for t in range(T):
        b=sg*r.standard_normal((n,p));w=om*r.standard_normal((n,p));e=ep*r.standard_normal(n)
        xs[t]=x;bs[t]=b;de[t]=e+(vh*w).sum(1)+(1-rho)*(D*x).sum(1)+(0 if ctrl else (vh*b).sum(1));x=rho*x+b+w
    cs=np.concatenate([np.zeros((1,n)),np.cumsum(de,0)]);out=[]
    base=(D**2).sum(1).mean()
    for K in Ks:
        hi=np.minimum(np.arange(T)+K,T);R=cs[hi]-cs[np.arange(T)+1];z=np.einsum('tni,tn->ni',bs,R)/T/sg**2
        a=(z*D).sum()/(z*z).sum();nz=(z-D*(1-rho**(K-1))).std();nn=(z**2).sum(1);js=np.maximum(0,1-(p-2)*nz**2/nn)[:,None]
        out.append('K%d noise sd %.2f raw %.2f best-w %.2f JS %.2f |'%(K,nz,((z-D)**2).sum(1).mean()/base,((a*z-D)**2).sum(1).mean()/base,((js*z-D)**2).sum(1).mean()/base))
    X=np.einsum('tni,tnj->nij',xs,xs);h=np.einsum('tni,tn->ni',xs,de);Dv=np.linalg.solve(X,h[...,None])[...,0]/(1-rho)
    out.append('value refit from places: %.3f, best-w %.3f'%(((Dv-D)**2).sum(1).mean()/base,1-(Dv*D).sum()**2/(Dv**2).sum()/(D**2).sum()));return out
print('left-over share of squared slope error (1 = no correction)')
for rho,Ks in((.5,(2,5,10)),(.9,(5,20,50)),(.98,(20,100,300))):
    for tau in(.1,.3,1.):print('rho',rho,'slope err sd',tau,*run(rho,tau,.1,Ks))
print('places vary more (om=.5): ',*run(.9,.3,.5,(5,20,50)))
print('no later controls: ',*run(.9,.3,.1,(5,20,50),ctrl=False))
# ---- (11) sizes; and old rows with a control centred under the TARGET rule
for dm in(.001,.003,.01,.03):
    v=np.exp(6*(dm/.1)**2)-1;print('shift',dm,'of .1 in six joints: root of (11) at 10,100,1000 turns',*['%.3g'%np.sqrt(max(0,np.expm1(min(700,L*np.log1p(v)))-L*v)) for L in(10,100,1000)])
n=400000;L=30;ko,kn,rho,s=.1,.3,.95,.1;x=np.ones(n);ret=np.zeros(n);co=np.zeros(n);w1=np.zeros(n);lw=np.zeros(n);Vc=np.zeros(L+1)
for j in range(L-1,-1,-1):Vc[j]=1+(rho-kn)*Vc[j+1]
for j in range(L):
    b=s*g.standard_normal(n);a=-ko*x+b;ret+=x;co+=Vc[j+1]*(a+kn*x);dl=(b*(-(kn-ko)*x)/s**2-((kn-ko)*x)**2/2/s**2);lw+=dl;w1+=np.expm1(dl);x=rho*x+a+.05*g.standard_normal(n)
print('target value %.3f | old rows raw %.3f | first-order ratio %.3f | full ratio %.3f (sd %.1f) | control centred under target %.3f+-%.4f'%(Vc[0],ret.mean(),(ret*(1+w1)).mean(),(ret*np.exp(lw)).mean(),(ret*np.exp(lw)).std(),(ret-co).mean(),(ret-co).std()/n**.5))
print('time',round(time.time()-t0))

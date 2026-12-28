import numpy as np
r=np.random.default_rng(1)
# A pathwise, with places, 3 bodies, acts and actors depending on whole history; optional fitted J (noise) with/without Bellman residual term
X,A,B,T=3,2,3,5
def V(P,R,d,n):  # body-wise value of fixed place->act table d, n turns left
    v=np.zeros((B,X))
    for _ in range(n): v=np.array([[R[x,d[x]]+P[b,x,d[x]]@v[b] for x in range(X)] for b in range(B)])
    return v
worst=wm=wf=wf2=0
for trial in range(12):
    P=r.dirichlet(np.ones(X)*.5,(B,X,A));R=r.normal(size=(X,A));p0=r.dirichlet(np.ones(B))
    acts={};ds={};noise={}
    gd=lambda h:ds.setdefault(h,r.integers(0,A,X)); ga=lambda h:acts.setdefault(h,int(r.integers(A)))
    def J(h,d,x,w,n,fit):
        v=(w@V(P,R,d,n))[x]
        return v+(fit and n>0)*noise.setdefault((h,tuple(d)),r.normal())
    for fit in (0,1):
        tot=[]
        def go(h,x,w,ret,S,D,t):
            global worst,wm,wf,wf2
            if t==T: 
                g=J(('0',),gd(('0',)),0,p0,T,fit)
                if fit: wf=max(wf,abs(ret-g-S)); wf2=max(wf2,abs(ret-g-S-D))
                else: worst=max(worst,abs(ret-g-S))
                return
            d=gd(h);a=ga(h);n=T-t-1
            def Q(ac):
                s=0
                for x2 in range(X):
                    q=w*P[:,x,ac,x2]; s+=q.sum()*(R[x,ac]+J(h+(ac,x2),d,x2,q/q.sum(),n,fit))
                return s
            Qa,Qd=Q(a),Q(d[x]);C=Qd-Qa;dl=Qd-J(h,d,x,w,T-t,fit);me=0
            for x2 in range(X):
                q=w*P[:,x,a,x2];z=q.sum();w2=q/z;h2=h+(a,x2);e=R[x,a]+J(h2,d,x2,w2,n,fit)-Qa;me+=z*e
                I=J(h2,gd(h2),x2,w2,n,fit)-J(h2,d,x2,w2,n,fit)
                go(h2,x2,w2,ret+R[x,a],S+I-C+e,D+dl,t+1)
            wm=max(wm,abs(me))
        go(('0',),0,p0,0,0,0,0)
print("A pathwise err exact J %.1e, max |E e| given past %.1e; fitted J: err without residual %.2f, with %.1e"%(worst,wm,wf,wf2))
# B credit: used gain k, right gain k*
y=r.normal(size=4_000_00);kst=.5;g=kst*y+r.normal(size=y.size)*.7
for k in (.25,.5,1.,1.25): print("B k/k*=%.1f credited %.3f real %.3f real/credited %.2f (2k*/k-1=%.2f)"%(k/kst,.5*k*k*(y*y).mean(),(g*k*y-.5*(k*y)**2).mean(),(g*k*y-.5*(k*y)**2).mean()/(.5*k*k*(y*y).mean()),2*kst/k-1))
# C step: size eta of Newton
H=3.;G=2.
for eta in (.05,.5,1): D=eta*G/H;print("C eta",eta,"true",G*D-.5*H*D*D,"half step*slope",.5*D*G,"trapezoid",.5*D*(G+G-H*D))
# D hidden scale asymptotics
from scipy import optimize,integrate,special
S=np.array([.5,4.]);w=np.array([.93,.07])
def Bz(t):
    x=t*t
    def f(y):
        q=w*np.exp(-y*y/2/(1+x*S))/np.sqrt(2*np.pi*(1+x*S));return q.sum()*max(np.sqrt((S*q).sum()/q.sum())-1,0)**2
    yy=np.linspace(0,min(40/t**0,40),2000001);q=w[:,None]*np.exp(-yy**2/2/(1+x*S[:,None]))/np.sqrt(2*np.pi*(1+x*S[:,None]));p=q.sum(0);M=(S@q)/np.maximum(p,1e-300);return 2*(p*np.maximum(np.sqrt(M)-1,0)**2).sum()*(yy[1]-yy[0])
M=lambda x,z:(w*(1+x*S)**-.5*np.exp(z*S/2/(1+x*S))@S)/(w*(1+x*S)**-.5*np.exp(z*S/2/(1+x*S))).sum()
z=lambda x:optimize.brentq(lambda z:M(x,z)-1,1e-6,20)
z0=z(0);a=(M(0,z0+1e-5)-M(0,z0-1e-5))/2e-5;lam=(z(1e-6)-z0)/1e-6;C=4*a*a*(w@np.exp(z0*S/2))*np.exp(-lam/2)/np.sqrt(2*np.pi*z0)
for t in (.2,.1,.05,.03): print("D bounded t",t,"num/asym %.3f"%(Bz(t)/(C*t**5*np.exp(-z0/2/t/t))))
for al in (3.,5.):
    aa=al/2;t2=.745*(al-2)/al;c=(al*t2/2)**aa/special.gamma(1+aa);d=aa-1;EZ=2**d*special.gamma(d+.5)/np.sqrt(np.pi)
    for t in (1e-2,1e-4,1e-8):
        # log grid in y and S
        ly=np.linspace(-3,np.log(1e4/t) if d<1 else np.log(1e3/t),3000);yy=np.exp(ly);L=np.linspace(-6,2*np.log(1/t)+45,3000);SS=t2*np.exp(L);W=np.exp(-aa*L-aa*np.exp(-L));W/=W.sum()
        N=np.zeros_like(yy);p=np.zeros_like(yy)
        v=1+t*t*SS
        for i,y in enumerate(yy): q=W*np.exp(-y*y/2/v)/np.sqrt(2*np.pi*v);p[i]=q.sum();N[i]=q@SS
        Bn=2*np.trapz(np.maximum(np.sqrt(N)-np.sqrt(p),0)**2*yy,ly);As=aa*c/d*EZ*(t*t/(4*d*np.log(1/t)))**d
        print("D heavy a=%.1f t=%.0e B/t^2 %.3g num/asym %.2f"%(aa,t,Bn/t**2,Bn/As))

"""(A) exact honest posterior (particles over z, level integrated out in closed form) as the level walk shrinks to a known level.
(B) differencing memories.  One direction, v=1."""
import numpy as np,time
t0=time.time();w=5e-4;f=1.5*(2*w)**(1/3)
def exact(rule,r_over_s,n=160,K=800,T=1500,p0=.1,seed=1):
    g=np.random.default_rng(seed);s2=1/(1+r_over_s**2/4);R2=r_over_s**2*s2
    z=np.sqrt(p0)*g.standard_normal(n);L=np.zeros(n);Z=np.sqrt(p0)*g.standard_normal((n,K));m=np.zeros((n,K));P=0.;acc=np.zeros(n)
    for t in range(T):
        P+=R2;L+=np.sqrt(R2)*g.standard_normal(n)
        mu=Z.mean(1);E=Z-mu[:,None];p=(E*E).mean(1);k3=(E**3).mean(1)
        x=np.sqrt(p/4)*-np.where(k3>=0,1,-1) if rule=='skew' else np.sqrt(p/2)*(1-2*(t%2))
        a=mu+x;e2=(a-z)**2;acc+=e2*(t>=T//4);y=L-e2/2+np.sqrt(s2)*g.standard_normal(n)
        inn=y[:,None]+(a[:,None]-Z)**2/2-m;q=P+s2;lw=-inn**2/(2*q);W=np.exp(lw-lw.max(1,keepdims=True));m=m+P/q*inn;P=P*s2/q
        C=np.cumsum(W,1);C/=C[:,-1:];U=(np.arange(K)+g.random((n,1)))/K
        i=np.minimum((np.searchsorted((C+np.arange(n)[:,None]).ravel(),(U+np.arange(n)[:,None]).ravel())).reshape(n,K)-np.arange(n)[:,None]*K,K-1)
        Z=np.take_along_axis(Z,i,1)+np.sqrt(w)*g.standard_normal((n,K));m=np.take_along_axis(m,i,1);z=z+np.sqrt(w)*g.standard_normal(n)
    d=acc/(T-T//4)/f;return d.mean(),d.std()/n**.5
import sys
for q in map(float,sys.argv[1:]):
    print('exact posterior r/s=%.3f'%q,*['%s %.3f+-%.3f'%((ru,)+exact(ru,q)) for ru in('skew','alt')],'t',round(time.time()-t0),flush=True)
def diff(kind,rho,n=500,T=2400,p0=.1,seed=1):
    g=np.random.default_rng(seed);R2=4*rho**2;s2=1-rho**2;D=R2+2*s2;z=np.sqrt(p0)*g.standard_normal(n);M=np.zeros(n);p=p0;L=np.zeros(n);acc=np.zeros(n);yo=xo=Mo=0;po=p0;claim=0
    for t in range(T):
        sg=1-2*(t%2)
        if kind=='overlap alt':x=np.sqrt(p/2)*sg*np.ones(n)
        elif kind=='overlap fresh':x=np.sqrt(p)*g.standard_normal(n)
        else:
            if t%2==0:X=np.sqrt(p)*g.standard_normal(n)
            x=X*sg
        L+=np.sqrt(R2)*g.standard_normal(n);a=M+x;e2=(a-z)**2;acc+=e2*(t>=T//4);claim+=p*(t>=T//4);y=L-e2/2+np.sqrt(s2)*g.standard_normal(n)
        if t%2 or(kind[0]=='o' and t):
            # y-yo = -(a-z)^2/2+(ao-z)^2/2 + noise, linear in z once the squares cancel
            ao=Mo+xo;h=a-ao;q=D+h*h*p;inn=(y-yo)+(a*a-ao*ao)/2-h*M;yo,xo,Mo=y,x,M;M=M+p*h/q*inn;p=np.mean(p*D/q) if False else p*D/q
        else:yo,xo,Mo=y,x,M
        p=p+w;z=z+np.sqrt(w)*g.standard_normal(n)
    d=acc/(T-T//4)/f;return d.mean(),d.std()/n**.5
for rho in(.1,.5,.9):
    print('differenced rho',rho,'disjoint pair predicted %.3f'%(1.0583*(1+rho**2)**(1/3)),*['%s %.3f+-%.3f;'%((k,)+diff(k,rho)) for k in('disjoint pair','overlap fresh','overlap alt')])
print('time',round(time.time()-t0))

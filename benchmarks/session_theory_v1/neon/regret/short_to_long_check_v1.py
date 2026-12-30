# (a) is (V-nc)/(n sigma) a function of (u, rho) for whole rows? (b) does greedy trying unlock itself from mu>c, with lived pay only?
import numpy as np, sys
from math import *
from scipy.stats import norm
def psi(n,u,rho,G=1601,L=7.):
    # sigma=1, c=0, tau^2 = n/rho; state m = posterior mean; backward over pulls, stopping = safe for ever (known pay 0)
    t2=n/rho; m=np.linspace(-L,L,G); V=np.zeros(G); gh,gw=np.polynomial.hermite_e.hermegauss(41); gw=gw/gw.sum()
    for j in range(n-1,-1,-1):          # j pulls done
        s0=1/(1+j/t2); s1=1/(1+(j+1)/t2); sd=sqrt(s0-s1)
        E=sum(w*np.interp(m+sd*g,m,V+0*m) for g,w in zip(gh,gw)) if j<n-1 else 0
        # beyond the grid: linear in m times rows left
        V=np.maximum(0,m+E)
    return np.interp(u,m,V)/n
if sys.argv[1]=='a':
    rho=float(sys.argv[2])
    for u in(-.6,-.3,0.): print('rho',rho,'u',u,' '.join('n=%d %.4f'%(n,psi(n,u,rho)) for n in(1,2,5,20,80,200)),flush=True)
else:
    # each option: mu ~ N(-.7,.6), theta ~ N(mu,1), c=0, n rows, one try shows theta. Worth after a try, per row left, is learnt
    # from tried options only by least squares on powers of mu (degree deg). Before any lesson it is c=0.
    deg=int(sys.argv[2]); n=int(sys.argv[3]); r=np.random.default_rng(1); K=30000
    f=lambda m:m*norm.cdf(m)+norm.pdf(m)
    A=np.eye(deg+1)*1e-6; b=np.zeros(deg+1); lost=0; tried=0; T=0
    for i in range(1,K+1):
        mu=-.7+.6*r.standard_normal(); x=mu**np.arange(deg+1); w=np.linalg.solve(A,b) if tried>deg else np.zeros(deg+1)
        go=mu+(n-1)*(w@x)>0; true=mu+(n-1)*f(mu); lost+=max(true,0)-(true if go else 0)
        if go: th=mu+r.standard_normal(); y=max(th,0); A+=np.outer(x,x); b+=x*y; tried+=1
        if i in(10,100,1000,10000,K):
            g=np.linspace(-3.5,1.5,1001); q=g+(n-1)*(np.vander(g,deg+1,increasing=True)@w); h=g+(n-1)*f(g)
            ok=norm.pdf((g+.7)/.6); ok/=ok.sum()
            print('deg',deg,'n',n,'options',i,'tried',tried,'share tried now %.3f'%ok[q>0].sum(),'Bayes %.3f'%ok[h>0].sum(),'loss/option %.4f'%(lost/i),flush=True)

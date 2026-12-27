# Astra's least-cost departure: minimise |a|^2 + v'(T+aa')^-1 v. Claim: a=0 if |T^-1 v|<=1, else a = sqrt(l)(T+lI)^-1 v with |(T+lI)^-1 v|=1. Against many-start minimisation, and against a whole added Gram G at cost tr G.
import numpy as np
from scipy.optimize import minimize,brentq
rng=np.random.default_rng(0)
for k in range(8):
    n=4;G=rng.normal(size=(n,n));T=G@G.T*[1,.05,3,.3][k%4]+1e-3*np.eye(n);v=rng.normal(size=n)*[.3,1,3,.1][k%4]
    f=lambda a:a@a+v@np.linalg.solve(T+np.outer(a,a),v);nz=lambda l:np.linalg.norm(np.linalg.solve(T+l*np.eye(n),v))
    if nz(0)<=1:a=np.zeros(n)
    else:l=brentq(lambda l:nz(l)-1,0,1e6,xtol=1e-14,rtol=1e-14);a=l**.5*np.linalg.solve(T+l*np.eye(n),v)
    b=min(minimize(f,rng.normal(size=n)*s,options=dict(gtol=1e-10)).fun for s in(.01,.1,1,3) for _ in range(6))
    h=lambda x:(lambda L:np.trace(L@L.T)+v@np.linalg.solve(T+L@L.T,v))(x.reshape(n,n));c=min(minimize(h,rng.normal(size=n*n)*s).fun for s in(.1,1,2) for _ in range(3))
    print('case %d: size at no move %.2f | rule moves %.3f, loss %.7f | best found %.7f | best whole Gram %.7f'%(k,nz(0),np.linalg.norm(a),f(a),b,c))
# the unseen-sign example: r=x-a^2/2, x'=x/2 +- (a-x^2)/8, act w=x^2 lived; whole remaining pay from a different first act u, writer continuing
for sg in(1,-1):
    def life(u,x=.3,N=12):
        s=0
        for t in range(N):a=u if t==0 else x*x;s+=x-a*a/2;x=x/2+sg*(a-x*x)/8
        return s
    print('body %+d: lived pay %.6f, first act .0001 more, change per unit: %+.4f'%(sg,life(.09),(life(.0901)-life(.09))*1e4))

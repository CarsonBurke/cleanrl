# Many directions, H, J0 and free readings F not lined up. Twice loss of a sure path: sum_t tr(H J_t^-1) + v tr(H^-1 X_total), J_t = J0 + X_t + F t. Earlier buying never hurts (J larger -> tr(H J^-1) smaller), and the rest is convex, so X >= 0 is best exactly when G = v H^-1 - sum_t J^-1 H J^-1 is >= 0 and G X = 0. Solve for X alone, then test those conditions, and that spreading or random other plans don't beat it.
import numpy as np
from scipy.optimize import minimize
g=np.random.default_rng(0);N=300;v=1.;T=np.arange(N)
def rand(d,lo,hi):
    q=np.linalg.qr(g.normal(size=(d,d)))[0];return (q*np.exp(g.uniform(np.log(lo),np.log(hi),d)))@q.T
for case in range(6):
    d=4;H,J0,F=rand(d,.2,5),rand(d,.3,3),rand(d,.0003,3);Hi=np.linalg.inv(H)
    def f(X,Xs=None):
        J=J0+(X if Xs is None else Xs)+F*T[:,None,None];Ji=np.linalg.inv(J);return np.einsum('ij,tji->',H,Ji)+v*np.trace(Hi@X),v*Hi-np.einsum('tij,jk,tkl->il',Ji,H,Ji)
    def fun(b):
        B=b.reshape(d,d);c,G=f(B@B.T);return c,(2*G@B).ravel()
    r=min((minimize(fun,g.normal(size=d*d)*3,jac=True,method='BFGS',options=dict(maxiter=5000,gtol=1e-7)) for _ in range(3)),key=lambda r:r.fun);B=r.x.reshape(d,d);X=B@B.T;c,G=f(X);worst=1e9
    for _ in range(300):
        W=[ (lambda z:z@z.T)(g.normal(size=(d,d))*g.choice([.1,.5,2])) for _ in range(2)];s=g.integers(1,N);Xs=np.where((T<s)[:,None,None],X*g.uniform(0,1),X);Xs=np.where((T<s)[:,None,None],Xs,X+W[0]*g.choice([0,1]));tot=Xs[-1];worst=min(worst,f(tot,Xs)[0])
    print('case %d: best %.3f | bought along directions %s | least of G %.1e, |GX| %.1e | best of 300 other plans %.3f | never looking %.3f'%(case,c,np.round(np.linalg.eigvalsh(X),2),np.linalg.eigvalsh(G)[0],abs(G@X).max(),worst,f(0*X)[0]),flush=True)

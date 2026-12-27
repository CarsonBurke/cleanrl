# One direction, bend h, chance v, N turns, start information J0, free information j a turn; a look of size a (cost h a, twice loss) adds h^2 a/v. By hand: buy at once up to Y with Y(Y+jN)=h^2 N/v, if above J0. Checked against a search over all buying plans turn by turn (convex, projected Newton-free: backward grid).
import numpy as np
from scipy.optimize import minimize
def cost(b,h,v,N,J0,j):
    J=J0+np.cumsum(b)+j*np.arange(N);return (h/J).sum()+v/h*b.sum()
def grad(b,h,v,N,J0,j):
    J=J0+np.cumsum(b)+j*np.arange(N);return v/h-np.cumsum((h/J**2)[::-1])[::-1]
for h,v,N,J0,j in [(1,1,400,1,0),(1,1,400,1,.01),(1,1,400,1,.05),(1,1,400,1,.3),(1,1,400,1,2),(5,1,400,1,.3),(.2,1,400,1,.05),(1,4,400,.1,.05)]:
    Y=(-j*N+((j*N)**2+4*h*h*N/v)**.5)/2;X=max(Y-J0,0);one=np.zeros(N);one[0]=X
    r=minimize(cost,np.full(N,.01),jac=grad,args=(h,v,N,J0,j),bounds=[(0,None)]*N,method='L-BFGS-B',options=dict(maxiter=20000,maxfun=100000,ftol=1e-14))
    print('h %g v %g J0 %g free %g | bought by formula %.2f, by search %.2f (in first 5 turns %.0f%%) | loss formula %.3f, search %.3f, never looking %.2f | look until sqrt(v/N) regardless %.2f'%(h,v,J0,j,X,r.x.sum(),100*r.x[:5].sum()/max(r.x.sum(),1e-9),cost(one,h,v,N,J0,j),r.fun,cost(0*one,h,v,N,J0,j),cost(np.r_[max(h*(N/v)**.5-J0,0),np.zeros(N-1)],h,v,N,J0,j)))

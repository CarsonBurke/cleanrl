# Astra's trap: precision x, spend e, cost 1/x+e a turn. e=1/x is best for a life of unknown length (2 sqrt(2N)), yet its own whole future saving prices a unit of x at 2 against a cost of 1, so improving on it spends without end.
# Way out tried: mean over all life lengths N, even on a log scale, of loss_N/N^b. A cost at turn t then weighs t^-b. By parts: sum t^-b (1/x+x') -> 1/x + b x/t at each t, best x = sqrt(t/b), for every path at once.
# Below: from rule e=c/x, worth of a unit of x at turn t, and the x (over sqrt t) one improvement moves to; then improvement repeated on "keep x at least y sqrt t". Weighed (b=1/2) and unweighed.
import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq
def worth(y,c,b):  # t=1, x=y; path x_s^2=y^2+2c(s-1), written in v=y/x_s
    return (1+c)/c*quad(lambda v:(1+y*y*(1/v**2-1)/2/c)**-b if v>0 else float(b==0),0,1,limit=400)[0]
print('rule e=c/x | worth of a unit of x on its own path, weighed / unweighed | one improvement moves x/sqrt t to (from sqrt 2c)')
for c in(.1,.3,1.,3.,10.):
    y=(2*c)**.5;w=worth(y,c,.5);g=lambda y:worth(y,c,.5)-1;print('   c %-4g | %.4f / %.4f | %.3f (from %.3f)'%(c,w,worth(y,c,0.),brentq(g,1e-6,50),y))
# In age (log t) with y=x/sqrt t the growing precision becomes a state that comes back: over a stretch of ages t -> rho t choose y'>=y, pay (y'-y)+ln(rho)/y', next y = y'/sqrt rho. Weight t^-1/2 cancels every t. Plain average-cost policy improvement, from three bad rules:
rho=1.05;dl=np.log(rho);G=np.geomspace(.05,20,1200);n=len(G);nx=G/rho**.5;k=np.clip(np.searchsorted(G,nx)-1,0,n-2);f=np.clip((nx-G[k])/(G[k+1]-G[k]),0,1)
def improve(pi):
    M=np.eye(n+1);M[:n,n]=dl;r=np.zeros(n+1);a=np.arange(n);M[a,k[pi]]-=1-f[pi];M[a,k[pi]+1]-=f[pi];r[:n]=G[pi]-G+dl/G[pi];M[n]=0;M[n,n//2]=1
    z=np.linalg.solve(M,r);W=z[:n];q=G+dl/G+(1-f)*W[k]+f*W[k+1];best=np.empty(n,int);b=n-1
    for i in range(n-1,-1,-1):
        if q[i]<=q[b]+1e-12:b=i
        best[i]=b
    return z[n],best
for nm,y0 in(('hardly spends, floor .1',.1),('floor 1',1.),('spends hard, floor 10',10.)):
    pi=np.maximum(np.arange(n),np.searchsorted(G,y0));h=[]
    for _ in range(9):
        lam,new=improve(pi);h.append(2*lam);done=(new==pi).all();pi=new
        if done:break
    print('   from "%s": loss/sqrt N after each improvement %s | rule settles at x >= %.3f sqrt t'%(nm,' '.join('%.3f'%v for v in h),G[pi[0]]))
for y in(1.,2**.5,2.):print('   keep x=y sqrt t, y %.3f: loss/sqrt N in the limit %.3f (floor for unknown length 2.828)'%(y,2/y+y))

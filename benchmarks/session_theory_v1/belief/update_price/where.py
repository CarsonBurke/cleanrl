# The joined equation with fast places, tested. A turn at place x: push +-u by coin, spend r(x)u^2/2, row = value of the place (free, unknown) + g(x) u paid + noise 1; doubt costs h/(2S), S = paid precision with the place values not known.
# Foretold: only kappa = min r/g^2 matters. S = sqrt(2h t/kappa), loss/sqrt N -> sqrt(2 h kappa), all looking at that place, however rare. Places follow a sticky chain; 40 lives; exact precisions.
import numpy as np
rg=np.random.default_rng(0);N=300000;L=40;h=1.;g=np.array([1.,.5,2.]);r=np.array([1.,1.,1.6]);T=np.array([[.90,.09,.01],[.10,.895,.005],[.30,.20,.50]])
w,v=np.linalg.eig(T.T);p=np.real(v[:,np.argmax(np.real(w))]);p/=p.sum();cum=T.cumsum(1);cum[:,-1]=1.;x=np.empty((N,L),int);x[0]=0
for t in range(1,N):x[t]=(rg.random((L,1))>cum[x[t-1]]).sum(1)
t=np.arange(1,N+1)[:,None];coin=rg.choice([-1.,1.],(N,L));k=r/g**2;print('time spent at places',p.round(3),'| cost per unit taught r/g^2',k.round(3))
marks=(3000,30000,300000)
def live(q):  # q[x]: how the wanted gain of S per turn is shared over places, sum p q g^2 = 1
    kap=(p*q*r).sum();y=(2*h/kap)**.5;u=coin*np.sqrt(q[x]*y/2)*t**-.25;z=g[x]*u;S=1.+np.cumsum(z*z,0)
    for j in range(3):
        i=x==j;S-=np.cumsum(z*i,0)**2/np.maximum(np.cumsum(i,0),1)
    R=np.cumsum(r[x]*u*u/2+h/(2*np.maximum(S,1.)),0);return (2*h*kap)**.5,[R[m-1]/m**.5 for m in marks]
for j in range(3):
    q=np.zeros(3);q[j]=1/(p[j]*g[j]**2);f,o=live(q);print('look only at place %d          | foretold %.3f | lived %s'%(j,f,'  '.join('%.3f+-%.3f'%(a.mean(),a.std()/L**.5) for a in o)))
for nm,q in(('same push everywhere',np.ones(3)),('push^2 ~ taught per cost g^2/r',g**2/r)):
    q=q/(p*q*g**2).sum();f,o=live(q);print('%-29s | foretold %.3f | lived %s'%(nm,f,'  '.join('%.3f+-%.3f'%(a.mean(),a.std()/L**.5) for a in o)))

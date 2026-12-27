# Spread equal to the doubt in the acts, S = J P J' (a fresh draw of the weights each turn), against 1/bend spread at the derived size a_t = s sqrt(p/(2 d t)) and multiples. Same hill as spread_price.py.
# "exact": the memory runs on expected rows (P only, no luck, no quadratic leftover); loss = tr(G P)/2 + spread cost. "lived": the filter on real rows, started near (doubt .1 a weight), quadratic leftover given its mean and spread.
import numpy as np,sys
seed=int(sys.argv[1]);rg=np.random.default_rng(seed);s=1.;P0=.1
def world(p,d,n,hard):
    J=np.eye(p).reshape(n,d,p) if p==n*d else rg.normal(size=(n,d,p))*(n*d/p)**0/np.sqrt(p)
    H=np.array([(lambda q:q@np.diag(10**rg.uniform(-hard,hard,d))@q.T)(np.linalg.qr(rg.normal(size=(d,d)))[0]) for _ in range(n)]);return J,H
def exact(J,H,rule,N):
    n,d,p=J.shape;K=np.einsum('jab,jbc->jac',H,J);Gj=np.einsum('jab,jac->jbc',J,K);G=Gj.mean(0);Hi=np.linalg.inv(H);A=np.eye(p)/P0;L=0;t=0.
    while t<N:
        dt=max(.02,min(.01*t,N-t)) if t>0 else .02;P=np.linalg.inv(A)
        S=np.einsum('jab,bc,jdc->jad',J,P,J) if rule=='own' else np.repeat(np.eye(d)[None],n,0)*d*s*np.sqrt(p/(2*d*(t+1)))/np.trace(H,axis1=1,axis2=2).mean() if rule=='even' else rule*s*np.sqrt(p/(2*d*(t+1)))*Hi
        L+=dt*.5*(np.trace(G@P)+np.einsum('jab,jba->',H,S)/n);A=A+dt*np.einsum('jab,jac,jcd->bd',K,S,K)/n/s**2;t+=dt
    return L
def lived(J,H,rule,N,B=60):
    n,d,p=J.shape;K=np.einsum('jab,jbc->jac',H,J);Gj=np.einsum('jab,jac->jbc',J,K);Hr=np.linalg.cholesky(np.linalg.inv(H));R=np.random.default_rng(seed+1);th=np.sqrt(P0)*R.normal(size=(B,p));w=np.zeros((B,p));P=np.repeat(P0*np.eye(p)[None],B,0);loss=np.zeros(B)
    for t in range(1,N+1):
        j=R.integers(n,size=B)
        if rule=='own':
            C=np.linalg.cholesky(P+1e-12*np.eye(p));a=np.einsum('bxy,byz,bz->bx',J[j],C,R.normal(size=(B,p)))
        else:a=np.sqrt(rule*s*np.sqrt(p/(2*d*(t+1))))*np.einsum('bxy,by->bx',Hr[j],R.normal(size=(B,d)))
        e=np.einsum('bxy,by->bx',J[j],w-th);u=e+a;pay=-.5*np.einsum('bx,bxy,by->b',u,H[j],u);loss-=pay
        GP=Gj[j]@P;z=pay+s*R.normal(size=B)+.5*np.einsum('bx,bxy,by->b',a,H[j],a)+.5*np.trace(GP,axis1=1,axis2=2);v=s*s+.5*np.einsum('bxy,byx->b',GP,GP);k=np.einsum('bx,bxy->by',a,K[j]);Pk=np.einsum('bxy,by->bx',P,k);g=Pk/(v+(k*Pk).sum(1))[:,None];w=w+g*z[:,None];P=P-g[:,:,None]*Pk[:,None]
    return loss.mean(),loss.std()/B**.5
N=3000;print('seed %d, life loss over s sqrt(2 p d N)'%seed)
for p,d,n,hard in((1,1,1,0),(12,3,4,0),(12,3,4,1),(12,3,40,0),(12,3,40,1),(48,3,40,.5)):
    J,H=world(p,d,n,hard);u=s*np.sqrt(2*p*d*N);U=s*np.sqrt(2*p*d*1e6)
    print('p %2d d %d places %2d bends 10^+-%.1f | N=1e6 expected rows: own doubt %.2f, 1/bend x.5 %.2f x1 %.2f x2 %.2f, even x1 %.2f'%(p,d,n,hard,*[exact(J,H,r,1e6)/U for r in('own',.5,1,2,'even')]),end='',flush=True)
    if p<48:print(' | N=3,000 lived: '+', '.join('%s %.2f (%.2f)'%(m,*(x/u for x in lived(J,H,r,N))) for m,r in(('own',"own"),('x1',1.),('x2',2.))),end='')
    print(flush=True)

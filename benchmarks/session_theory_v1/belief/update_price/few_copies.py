# Spread from K copies of the weights' error instead of the full doubt: each copy starts as a draw of the prior and takes the memory's own write with fresh noise of the reading's size for a target, so its covariance is the doubt P.
# Act move = J (sum_k xi_k E_k)/sqrt K with fresh xi each turn. Lived rows of own_doubt.py's hill. "full": K without limit. Memory's gain exact here, so this tests the number of copies only.
import numpy as np,sys
seed=int(sys.argv[1]);rg=np.random.default_rng(seed);s=1.;P0=.1
def world(p,d,n,hard):
    J=np.eye(p).reshape(n,d,p) if p==n*d else rg.normal(size=(n,d,p))/np.sqrt(p)
    H=np.array([(lambda q:q@np.diag(10**rg.uniform(-hard,hard,d))@q.T)(np.linalg.qr(rg.normal(size=(d,d)))[0]) for _ in range(n)]);return J,H
def lived(J,H,K_,N,B=80):
    n,d,p=J.shape;K=np.einsum('jab,jbc->jac',H,J);Gj=np.einsum('jab,jac->jbc',J,K);R=np.random.default_rng(seed+1);th=np.sqrt(P0)*R.normal(size=(B,p));w=np.zeros((B,p));P=np.repeat(P0*np.eye(p)[None],B,0);loss=np.zeros((B,2))
    if K_:E=np.sqrt(P0)*R.normal(size=(B,p,K_))
    for t in range(1,N+1):
        j=R.integers(n,size=B)
        m=np.einsum('byk,bk->by',E,R.normal(size=(B,K_)))/np.sqrt(K_) if K_ else np.einsum('byz,bz->by',np.linalg.cholesky(P+1e-12*np.eye(p)),R.normal(size=(B,p)))
        a=np.einsum('bxy,by->bx',J[j],m);e=np.einsum('bxy,by->bx',J[j],w-th);u=e+a;pay=-.5*np.einsum('bx,bxy,by->b',u,H[j],u);loss[:,int(t>N//2)]-=pay
        GP=Gj[j]@P;z=pay+s*R.normal(size=B)+.5*np.einsum('bx,bxy,by->b',a,H[j],a)+.5*np.trace(GP,axis1=1,axis2=2);v=s*s+.5*np.einsum('bxy,byx->b',GP,GP);k=np.einsum('bx,bxy->by',a,K[j]);Pk=np.einsum('bxy,by->bx',P,k);g=Pk/(v+(k*Pk).sum(1))[:,None];w=w+g*z[:,None];P=P-g[:,:,None]*Pk[:,None]
        if K_:E=E+g[:,:,None]*(np.sqrt(v)[:,None]*R.normal(size=(B,K_))-np.einsum('by,byk->bk',k,E))[:,None]
    return loss
N=3000
for p,d,n,hard in((12,3,4,.5),(12,3,40,.5),(48,3,40,.5)):
    J,H=world(p,d,n,hard);u=s*np.sqrt(2*p*d*N);o=[]
    for K_ in(1,2,4,8,16,0):x=lived(J,H,K_,N);o.append('%s %.2f (%.2f), worst life %.1f'%(K_ or 'full',x.sum(1).mean()/u,x.sum(1).std()/len(x)**.5/u,x.sum(1).max()/u))
    print('seed %d p %d d %d places %d | loss over s sqrt(2pdN) by copies: '%(seed,p,d,n)+' | '.join(o),flush=True)

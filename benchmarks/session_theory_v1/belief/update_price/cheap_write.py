# Cheap writes for weights and K=4 copies alike, in place of the exact gain. Variants: 'exact'; 'copies' gain E(E'k)/K over s^2+|E'k|^2/K; 'diag' a doubt kept per weight; 'own size' plain direction k, step from the copies' doubt along the row: (|E'k|^2/K)/(s^2+|E'k|^2/K)/|k|^2.
# Header of few_copies.py: spread from K copies of the weights' error instead of the full doubt: each copy starts as a draw of the prior and takes the memory's own write with fresh noise of the reading's size for a target, so its covariance is the doubt P.
# Act move = J (sum_k xi_k E_k)/sqrt K with fresh xi each turn. Lived rows of own_doubt.py's hill. "full": K without limit. Memory's gain exact here, so this tests the number of copies only.
import numpy as np,sys
seed=int(sys.argv[1]);rg=np.random.default_rng(seed);s=1.;P0=.1
def world(p,d,n,hard):
    J=np.eye(p).reshape(n,d,p) if p==n*d else rg.normal(size=(n,d,p))/np.sqrt(p)
    H=np.array([(lambda q:q@np.diag(10**rg.uniform(-hard,hard,d))@q.T)(np.linalg.qr(rg.normal(size=(d,d)))[0]) for _ in range(n)]);return J,H
def lived(J,H,rule,N,B=80,K_=4):
    n,d,p=J.shape;K=np.einsum('jab,jbc->jac',H,J);R=np.random.default_rng(seed+1);th=np.sqrt(P0)*R.normal(size=(B,p));w=np.zeros((B,p));P=np.repeat(P0*np.eye(p)[None],B,0);q=np.full((B,p),P0);loss=np.zeros(B);E=np.sqrt(P0)*R.normal(size=(B,p,K_))
    for t in range(1,N+1):
        j=R.integers(n,size=B);m=np.einsum('byk,bk->by',E,R.normal(size=(B,K_)))/2
        a=np.einsum('bxy,by->bx',J[j],m);u=np.einsum('bxy,by->bx',J[j],w-th)+a;pay=-.5*np.einsum('bx,bxy,by->b',u,H[j],u);loss-=pay
        JE=np.einsum('bxy,byk->bxk',J[j],E);left=.5*np.einsum('bxk,bxy,byk->b',JE,H[j],JE)/K_
        z=pay+s*R.normal(size=B)+.5*np.einsum('bx,bxy,by->b',a,H[j],a)+left;v=s*s+2*left**2;k=np.einsum('bx,bxy->by',a,K[j]);Ek=np.einsum('by,byk->bk',k,E);c=(Ek**2).mean(1)
        if rule=='exact':Pk=np.einsum('bxy,by->bx',P,k);g=Pk/(v+(k*Pk).sum(1))[:,None];P=P-g[:,:,None]*Pk[:,None]
        elif rule=='copies':g=np.einsum('byk,bk->by',E,Ek)/K_/(v+c)[:,None]
        elif rule=='diag':g=q*k;g/=(v+(k*g).sum(1))[:,None];q=q-g*q*k
        else:g=k*(c/(v+c)/np.maximum((k*k).sum(1),1e-30))[:,None]
        w=w+g*z[:,None];E=E+g[:,:,None]*(np.sqrt(v)[:,None]*R.normal(size=(B,K_))-Ek)[:,None]
    return loss,((E**2).mean((1,2)).mean()/((w-th)**2).mean())
for p,d,n,hard in((12,3,4,0),(12,3,4,.5),(12,3,40,.5),(48,3,40,.5)):
    J,H=world(p,d,n,hard);o=[]
    for rule in('exact','copies','diag','own size'):
        r=[]
        for N in(1000,4000):
            with np.errstate(all='ignore'):x,q=lived(J,H,rule,N)
            x=x/(s*np.sqrt(2*p*d*N));r.append('%.2f (worst %.1f)'%(x.mean(),x.max()))
        o.append('%s '%rule+' -> '.join(r)+', copies say/true error %.2f'%q)
    print('seed %d p %d places %d bends 10^+-%.1f, 1,000 -> 4,000 turns: '%(seed,p,n,hard)+' | '.join(o),flush=True)

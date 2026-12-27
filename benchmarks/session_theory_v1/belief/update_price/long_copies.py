# Longer lives of cheap_write.py: does understated doubt in the copies grow worse with age? Draws: full doubt; 4 copies; per-weight doubt drawn directly, no copies. Gain exact or per weight.
# Cheap writes for weights and K=4 copies alike, in place of the exact gain. Variants: 'exact'; 'copies' gain E(E'k)/K over s^2+|E'k|^2/K; 'diag' a doubt kept per weight; 'own size' plain direction k, step from the copies' doubt along the row: (|E'k|^2/K)/(s^2+|E'k|^2/K)/|k|^2.
# Header of few_copies.py: spread from K copies of the weights' error instead of the full doubt: each copy starts as a draw of the prior and takes the memory's own write with fresh noise of the reading's size for a target, so its covariance is the doubt P.
# Act move = J (sum_k xi_k E_k)/sqrt K with fresh xi each turn. Lived rows of own_doubt.py's hill. "full": K without limit. Memory's gain exact here, so this tests the number of copies only.
import numpy as np,sys
seed=int(sys.argv[1]);rg=np.random.default_rng(seed);s=1.;P0=.1
def world(p,d,n,hard):
    J=np.eye(p).reshape(n,d,p) if p==n*d else rg.normal(size=(n,d,p))/np.sqrt(p)
    H=np.array([(lambda q:q@np.diag(10**rg.uniform(-hard,hard,d))@q.T)(np.linalg.qr(rg.normal(size=(d,d)))[0]) for _ in range(n)]);return J,H
def lived(J,H,draw,gain,N,marks,B=48,K_=4):
    n,d,p=J.shape;K=np.einsum('jab,jbc->jac',H,J);Gj=np.einsum('jab,jac->jbc',J,K);R=np.random.default_rng(seed+1);th=np.sqrt(P0)*R.normal(size=(B,p));w=np.zeros((B,p));P=np.repeat(P0*np.eye(p)[None],B,0);q=np.full((B,p),P0);loss=np.zeros(B);E=np.sqrt(P0)*R.normal(size=(B,p,K_));out=[]
    for t in range(1,N+1):
        j=R.integers(n,size=B)
        if draw=='full':m=np.einsum('byz,bz->by',np.linalg.cholesky(P+1e-12*np.eye(p)),R.normal(size=(B,p)))
        elif draw=='copies':m=np.einsum('byk,bk->by',E,R.normal(size=(B,K_)))/2
        else:m=np.sqrt(q)*R.normal(size=(B,p))
        a=np.einsum('bxy,by->bx',J[j],m);u=np.einsum('bxy,by->bx',J[j],w-th)+a;pay=-.5*np.einsum('bx,bxy,by->b',u,H[j],u);loss-=pay
        left=.5*np.einsum('byz,bzy->b',Gj[j],P) if gain=='exact' else .5*np.einsum('byy,by->b',Gj[j],q)
        z=pay+s*R.normal(size=B)+.5*np.einsum('bx,bxy,by->b',a,H[j],a)+left;v=s*s+2*left**2/d;k=np.einsum('bx,bxy->by',a,K[j])
        if gain=='exact':Pk=np.einsum('bxy,by->bx',P,k);g=Pk/(v+(k*Pk).sum(1))[:,None];P=P-g[:,:,None]*Pk[:,None]
        else:g=q*k;g/=(v+(k*g).sum(1))[:,None];q=q-g*q*k
        w=w+g*z[:,None]
        if draw=='copies':E=E+g[:,:,None]*(np.sqrt(v)[:,None]*R.normal(size=(B,K_))-np.einsum('by,byk->bk',k,E))[:,None]
        if t in marks:
            G=Gj.mean(0);er=np.einsum('bx,xy,by->b',w-th,G,w-th).mean();dr=np.einsum('byk,yz,bzk->b',E,G,E).mean()/K_ if draw=='copies' else (np.einsum('yz,bzy->b',G,P) if gain=='exact' else (q*np.diag(G)).sum(1)).mean()
            out.append('%.2f (worst %.1f, draws say/true %.2f)'%(loss.mean()/(s*np.sqrt(2*p*d*t)),loss.max()/(s*np.sqrt(2*p*d*t)),dr/er))
    return ' -> '.join(out)
p,d,n,hard=[(12,3,4,.5),(12,3,40,.5),(24,3,40,.5)][int(sys.argv[2])];J,H=world(p,d,n,hard)
for draw,gain in(('full','exact'),('copies','exact'),('copies','per weight'),('per weight','per weight')):print('seed %d p %d places %d, 1,000 -> 4,000 -> 16,000 turns: draw %s, gain %s: '%(seed,p,n,draw,gain)+lived(J,H,draw,gain,16000,(1000,4000,16000)),flush=True)

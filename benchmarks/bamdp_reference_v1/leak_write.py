"""Which write does not leak. Claims .5 + <W, phi_i> + beta * width_i, the largest is followed, pay is a coin. At overlap 0 the writes key, joseph and bayes are the same.
 sgd     W += .05 phi err,            width of the own count
 key     W += phi err/(n_i+n0),       width of the own count          (erase and write along the key)
 keyP    as key, width sqrt(phi P phi) of the exact covariance        (right width for the other write)
 joseph  as key, width of the covariance that this write really has   (honest)
 bayes   W += P phi err/(v+phi P phi), P -= ...                       (erase along the key, write along P phi)
 diag    bayes with only the diagonal of P kept (diagonal precision)
 drop r  bayes, but only the r strongest learned directions of P0-P kept (P never too small)
 trunc r bayes, P cut to its r largest directions at the start        (P too small)
"""
import numpy as np, sys
V=.25;BB=lambda N:np.sqrt(2*np.log(N))
def feats(kind,K,d,rho,rng):
    if kind=='shared': return np.c_[np.full(K,np.sqrt(rho)),np.sqrt(1-rho)*np.eye(K)]
    F=rng.standard_normal((K,d));return F/np.linalg.norm(F,axis=1,keepdims=True)
def life(method,F,mu,N,L=40,seed=0,sig=None,r=None,beta=None,vmul=1.,smul=1.,widen=0.):
    """F: L x K x d, mu: L x K true pays"""
    rng=np.random.default_rng(seed);K,d=F.shape[1:];l=np.arange(L);b=beta or BB(N);sig=(sig or .5/b)*smul;v=V*vmul;n0=v/sig**2
    W=np.zeros((L,d));P=np.tile(np.eye(d)*sig**2,(L,1,1));n=np.zeros((L,K));reg=0.;best=mu.max(1);low=0.
    if method=='trunc': P[:,r:,r:]=0
    PF=np.einsum('lij,lkj->lki',P,F)
    for t in range(N):
        if method in('sgd','key'): w=np.sqrt(v/(n+n0))
        elif method=='diag': w=np.sqrt(np.einsum('lkd,ld->lk',F*F,D)) if t else np.full((L,K),sig)
        else: w=np.sqrt(np.maximum(np.einsum('lkd,lkd->lk',PF,F),0))
        c=.5+np.einsum('lkd,ld->lk',F,W)+(b+widen*np.sqrt(t/v))*w
        p=np.argmax(c+1e-9*rng.random((L,K)),1);f=F[l,p];m=mu[l,p];reg+=(best-m).mean();low+=np.maximum(best-c[l,p],0).mean()
        y=(rng.random(L)<m)-.5;err=(y-np.einsum('ld,ld->l',f,W))[:,None]
        if method=='diag' and t==0: D=np.full((L,d),sig**2)
        if method=='sgd': g=.05*f
        elif method in('key','keyP','joseph'): g=f/(n[l,p]+n0+1)[:,None]
        elif method=='diag': g=D*f/(v+(D*f*f).sum(1))[:,None];D=1/(1/D+f*f/v)
        else: h=PF[l,p];g=h/(v+(h*f).sum(1))[:,None]
        W+=g*err;n[l,p]+=1
        if method in('keyP','bayes','drop','trunc'):
            h=PF[l,p];s=(v+(h*f).sum(1))[:,None,None];P=P-h[:,:,None]*h[:,None,:]/s
            if method=='drop':
                e,U=np.linalg.eigh(sig**2*np.eye(d)-P);e[:,:-r]=0;P=sig**2*np.eye(d)-np.einsum('lij,lj,lkj->lik',U,e,U)
                PF=np.einsum('lij,lkj->lki',P,F)
            else: PF=PF-np.einsum('lk,ld->lkd',np.einsum('lkd,ld->lk',F,h),h)/s
        elif method=='joseph':
            h=np.einsum('lij,lj->li',P,f);s=v+(h*f).sum(1)
            P=P-g[:,:,None]*h[:,None,:]-h[:,:,None]*g[:,None,:]+s[:,None,None]*g[:,:,None]*g[:,None,:];PF=np.einsum('lij,lkj->lki',P,F)
    return reg,low
def shared(K,rho,L,top=.7,second=.6,rest=.4):
    F=np.tile(feats('shared',K,0,rho,None),(L,1,1));mu=np.full((L,K),rest);mu[:,0]=top;mu[:,1]=second;return F,mu
def rand(K,d,L,seed=0,e=0.,adv=False):
    F=[];M=[]
    for s in range(L):
        rng=np.random.default_rng(1000*seed+s);f=feats('r',K,d,0,rng);th=rng.standard_normal(d);m=f@th;m=.45*m/np.abs(m).max()
        x=rng.uniform(-1,1,K)*e if not adv else -e*np.sign(m-np.median(m))
        F.append(f);M.append(np.clip(.5+m+x,0,1))
    return np.array(F),np.array(M)
sec=sys.argv[1];N=5000;L=40;W0=['sgd','key','keyP','joseph','bayes']
if sec=='overlap':
    for K in (3,10,30):
        for rho in (0,.1,.3,.5,.8,.95):
            F,mu=shared(K,rho,L);y=mu[0]-.5;G=(1-rho)*np.eye(K)+rho;E=np.sqrt(y@np.linalg.solve(G,y))/(.5/BB(N))
            print(f"K={K:2d} overlap {rho:4} |theta-m0|/P0 {E:5.1f} (beta {BB(N):.1f}) loss of {(.7-mu[0]).mean()*N:.0f} at random: "+' '.join(f"{m} {life(m,F,mu,N,L)[0]:6.0f}" for m in W0),flush=True)
elif sec=='dim':
    for d in (3,6,12):
        for K in (10,100,1000):
            F,mu=rand(K,d,20);print(f"d={d:2d} K={K:4d} random {((mu.max(1)-mu.mean(1)).mean()*N):.0f}: "+' '.join(f"{m} {life(m,F,mu,N,20)[0]:6.0f}" for m in ('key','joseph','bayes') if not(m=='joseph' and K==1000)),flush=True)
elif sec=='rough':
    for d in (3,12):
        for K in (10,100,1000):
            for adv in (False,True):
                print(f"d={d:2d} K={K:4d} {'against' if adv else 'random '} "+' | '.join(f"e={e}: plain {life('bayes',*rand(K,d,20,e=e,adv=adv),N,20)[0]:5.0f} widened {life('bayes',*rand(K,d,20,e=e,adv=adv),N,20,widen=e)[0]:5.0f}" for e in (0.,.02,.05,.1)),flush=True)
    for N in (1000,4000,16000): print('N',N,' '.join(f"e={e}: {life('bayes',*rand(100,6,20,e=e),N,20)[0]:.0f}" for e in (0.,.05,.1)),flush=True)
elif sec=='cheap':
    for K,rho in ((10,.3),(10,.8),(30,.5)):
        F,mu=shared(K,rho,20);print(f"shared K={K} overlap {rho}: bayes {life('bayes',F,mu,N,20)[0]:.0f} diag {life('diag',F,mu,N,20)[0]:.0f} "+' '.join(f"drop{r} {life('drop',F,mu,N,20,r=r)[0]:.0f} trunc{r} {life('trunc',F,mu,N,20,r=r)[0]:.0f}" for r in (1,3,K)),flush=True)
    for K,d in ((100,12),):
        F,mu=rand(K,d,20);print(f"random K={K} d={d}: bayes {life('bayes',F,mu,N,20)[0]:.0f} diag {life('diag',F,mu,N,20)[0]:.0f} "+' '.join(f"drop{r} {life('drop',F,mu,N,20,r=r)[0]:.0f} trunc{r} {life('trunc',F,mu,N,20,r=r)[0]:.0f}" for r in (1,3,6,12)),flush=True)
    F,mu=shared(10,.3,L)
    for s in (.05,.1,.2,.5,1,2,4): print(f"prior width x{s}: shared {life('bayes',F,mu,N,L,smul=s)[0]:.0f} random12 {life('bayes',*rand(100,12,20),N,20,smul=s)[0]:.0f}",flush=True)
    for s in (.01,.1,.3,1,3,10): print(f"noise level v x{s}: shared {life('bayes',F,mu,N,L,vmul=s)[0]:.0f}",flush=True)

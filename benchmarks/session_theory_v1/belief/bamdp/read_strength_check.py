import numpy as np
from scipy.stats import beta
from scipy.special import betaln
rng=np.random.default_rng(1)
cap=lambda t,d:np.where(t>=0,.5*beta.sf(np.clip(t,0,1)**2,.5,(d-1)/2),1-.5*beta.sf(np.clip(-t,0,1)**2,.5,(d-1)/2))
for d in (6,12,24,42,120):print('d',d,'1/p',1/cap(.5,d),'log(1/p)/d',-np.log(cap(.5,d))/d,'limit',-.5*np.log(.75))
# A. crossing, balanced rows, exact sphere: chance normalised estimate hits, and mean square alignment of m0
for d in (42,100,400,1600):
    row=[]
    for r in (.1,.2,.25,1/3,.45,.6,1.):
        n=4000;a=1+rng.normal(size=n)/np.sqrt(r*d);perp=rng.chisquare(d-1,size=n)/(r*d)
        row.append(f'{r:.2f}:{(a/np.sqrt(a*a+perp)>.5).mean():.3f}')
    print('hit chance of the estimate by Q/d^2, d',d,row)
# B. adaptive designs on the exact sphere: rows picked from the past. trace of G and J, compare |m0|^2, theta.v, mse
def adapt(d,r,mode,reps=40,m=4):
    out=[]
    for _ in range(reps):
        th=rng.normal(size=d);th/=np.linalg.norm(th);D=np.eye(d)/d;b=np.zeros(d);T=2*d;e=r*d*d/(T*m);G=np.zeros((d,d));best=-1;t1=None
        for t in range(T):
            mu=D@b;v=mu/max(np.linalg.norm(mu),1e-12) if t else np.eye(d)[0];best=max(best,th@v)
            if mode=='greedy':X=np.vstack([v,rng.normal(size=(m-1,d))])            # one row along the present estimate
            if mode=='all':X=np.repeat(v[None],m,0)                               # everything along it
            if mode=='spread':w,q=np.linalg.eigh(D);X=q[:,-m:].T                  # least known directions
            if mode=='nearmiss':X=v+ .5*rng.normal(size=(m,d))/np.sqrt(d)*2
            X=X/np.linalg.norm(X,axis=1,keepdims=True)*np.sqrt(e);y=X@th+rng.normal(size=m)
            G+=X.T@X;b+=X.T@y
            D=np.linalg.inv(d*np.eye(d)+G)
        mu=D@b;J=1-np.trace(D);out.append((J,mu@mu,th@mu/np.linalg.norm(mu),best,((th-mu)**2).sum()))
    o=np.array(out).mean(0);print(f'd {d} Q/d^2 {r} {mode:8s} J {o[0]:.3f} |m0|^2 {o[1]:.3f} align^2 {np.mean(np.array(out)[:,2]**2):.3f} best cmd ever {o[3]:.3f} mse {o[4]:.3f} floor {(d-1)**2/((d-1)**2+r*d*d):.3f} P(best>1/2) {(np.array(out)[:,3]>.5).mean():.2f}',flush=True)
for r in (.2,.5):
    for mode in ('greedy','all','spread','nearmiss'):adapt(120,r,mode)
# C. attained cost over formula (1), third term, all B; and the proved floor
for d in (24,60,200):
    p=float(cap(.5,d));res=[]
    for lb in np.linspace(np.log(p*d)-6,np.log(d*d),16):
        B=np.exp(lb);L=np.log1p(B/(d*p));N=max(1,d/B*L);bst=1/p
        for r in np.geomspace(1e-4,3,40):
            Q=r*d*d;z=rng.normal(size=2000);a=1+z/np.sqrt(r*d);al=a/np.sqrt(a*a+rng.chisquare(d-1,size=2000)/(r*d))
            for ka in (min(.99,np.sqrt(r/(1+r))),min(1.,2*np.sqrt(r/(1+r)))):
                if ka>=1:h=(al>.5)*1.
                else:h=cap((.5-ka*al)/np.sqrt((1-ka*ka)*(1-al*al)),d-1)
                for K in np.geomspace(1,2/p,30):
                    s=-np.expm1(K*np.log1p(-np.minimum(h,1-1e-15))).mean() if 0 else (1-(1-h)**K).mean()
                    if s>0:bst=min(bst,(Q/B+K)/s)
        res.append(bst/N)
    print('d',d,'attained/formula over B: min',min(res),'max',max(res))

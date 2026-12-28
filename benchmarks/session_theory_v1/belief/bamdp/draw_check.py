import numpy as np,time
from scipy.optimize import lsq_linear
from scipy.special import ndtr,ndtri
t0=time.time();g=np.random.default_rng(1);clip=lambda x:np.clip(x,-1,1)
# (1),(2): arbitrary issued acts, drop rule, lambda>=0, no ridge, noisy readings
viol=-9;viol2=-9;tight=[]
for run in range(60):
    d=3;Bs=np.zeros((0,d+1));q=np.zeros(0);F=0;SR=0;u=g.uniform(-.3,.3,d);k=1.;eta=g.uniform(.1,2);lhs=0;rhs=0;x=np.zeros(d+1)
    for t in range(25):
        J=g.uniform(-1,1,d);a=clip(g.normal(0,1.2));qt=k*(clip(J@g.uniform(-1,1,d)*2)-a);qh=qt+g.normal(0,.5);B=np.r_[J,-a];dd=clip(J@u)-a
        lhs+=qt*dd-k*dd**2/2+(k-eta)*dd**2/2;rhs+=(qt-qh)*dd
        if abs(a)==1 and a*qh>=0:continue
        b=B@x;Bs=np.r_[Bs,B[None]];q=np.r_[q,qh];l=B@np.linalg.pinv(Bs.T@Bs)@B;R=qh**2-(1-l)*(qh-b)**2
        x=lsq_linear(Bs,q,(np.r_[-np.inf*np.ones(d),0],np.inf),method='bvls',tol=1e-13).x if len(q)>d else np.linalg.pinv(Bs)@q
        if x[-1]<0:x=np.r_[np.linalg.pinv(Bs[:,:-1])@q,0]
        Fn=(q**2).sum()-((q-Bs@x)**2).sum();viol=max(viol,Fn-F-R);F=Fn;SR+=R
    viol2=max(viol2,lhs-rhs-SR/(2*eta))
print('(1) worst increase minus R %.1e ; (2) worst lhs-rhs %.3f (must be <=0)'%(viol,viol2))
# noiseless count with random exact fits lambda>=0
worst=0;late=0
for run in range(300):
    d=4;xs=np.r_[g.normal(size=d),g.uniform(.3,2)];Bs=np.zeros((0,d+1));q=np.zeros(0);mis=0
    for t in range(80):
        N=np.eye(d+1)-np.linalg.pinv(Bs)@Bs if len(q) else np.eye(d+1);x0=np.linalg.pinv(Bs)@q if len(q) else np.zeros(d+1)
        for _ in range(500):
            x=x0+N@g.normal(size=d+1)*2
            if x[-1]>=0:break
        else:x=xs
        J=g.normal(size=d);a=clip(J@x[:d]/max(x[-1],1e-300));B=np.r_[J,-a];qh=B@xs
        if abs(a)==1 and a*qh>=0:continue
        if abs(qh)>1e-7:mis+=1;Bs=np.r_[Bs,B[None]];q=np.r_[q,qh]
    worst=max(worst,mis)
print('noiseless most mistakes',worst,'allowed',d+1)
# Bayes: theta=(w,lam), lam in [k,K]; places J in {1,.5}; readings with s
def bayes(rule,T=3000,n=1500,s=1.,k=.5,K=2.,seed=2,fixed=None,drop=False,H=None):
    r=np.random.default_rng(seed);G=np.tile(np.diag([1.,4.]),(n,1,1));h=np.tile(np.array([0.,4*1.]),(n,1))
    def draw(G,h):
        S=np.linalg.inv(G);m=np.einsum('nij,nj->ni',S,h);sl=s*np.sqrt(S[:,1,1]);lo=ndtr((k-m[:,1])/sl);hi=ndtr((K-m[:,1])/sl)
        lam=np.clip(m[:,1]+sl*ndtri(np.clip(lo+(hi-lo)*r.random(n),1e-15,1-1e-15)),k,K);be=S[:,0,1]/S[:,1,1]
        w=m[:,0]+be*(lam-m[:,1])+s*np.sqrt(np.maximum(S[:,0,0]-be*S[:,0,1],0))*r.standard_normal(n)
        al=(k-m[:,1])/sl;bb=(K-m[:,1])/sl;Z=np.maximum(hi-lo,1e-300);lm=np.clip(m[:,1]+sl*(np.exp(-al**2/2)-np.exp(-bb**2/2))/np.sqrt(2*np.pi)/Z,k,K)
        return w,lam,m[:,0]+be*(lm-m[:,1]),lm
    th=draw(G,h)[:2] if fixed is None else (np.full(n,fixed[0]),np.full(n,fixed[1]))
    out=[];acc=np.zeros(n);bound=0;D0=np.linalg.slogdet(G)[1]
    Ga=G.copy();sur=np.zeros((2,2));
    for t in range(T):
        J=1. if t%2==0 else .5
        w,lam,mw,ml=draw(G,h)
        if rule=='mean':w,lam=mw,ml
        if rule=='held':
            if t==0:hw,hl=w,lam
            w,lam=hw,hl
        a=clip(J*w/lam);A=clip(J*th[0]/th[1]);S=J*th[0];acc+=S*(A-a)-th[1]*(A*A-a*a)/2
        qh=S-th[1]*a+s*r.standard_normal(n);keep=~((np.abs(a)==1)&(a*qh>=0)) if drop else np.ones(n,bool)
        B=np.stack([J*np.ones(n),-a],1);G=G+(B[:,:,None]*B[:,None,:])*keep[:,None,None];h=h+B*(qh*keep)[:,None]
        if t+1 in(300,1000,3000):out.append('%.2f+-%.2f'%(acc.mean(),acc.std()/n**.5))
    hm=1.25/1. ;ld=(np.linalg.slogdet(G)[1]-D0).mean();c={'mean':1/(2*k)}.get(rule,(k+K)/(2*k*k))
    return out,'bound %.1f'%(c*s*s*hm/np.log(1+hm)*ld)
for ru in('fresh','mean','held'):print('loss sums T=300,1000,3000',ru,*bayes(ru))
for fx in(None,(1.5,1.)):
    for dr in(False,True):print('fresh, true theta',fx,'outward dropped from posterior',dr,bayes('fresh',fixed=fx,drop=dr,n=600)[0],'mean cmd',bayes('mean',fixed=fx,drop=dr,n=600)[0])
# readings from noise around the mean: gap E[(q-qhat)d], Q=S a-lam a^2/2, comparator u
N=4000000;xi=g.standard_normal(N);S,lm,sg,u=.6,1.5,.3,.7
for m,cl in((.2,False),(.9,True)):
    raw=m+sg*xi;a=clip(raw) if cl else raw;Q=S*a-lm*a*a/2;qv=S-lm*a;d=u-a;ins=np.abs(raw)<1 if cl else np.ones(N,bool)
    base=Q[ins].mean();gap=lambda qh:'%.4f+-%.4f'%(((qv-qh)*d).mean(),((qv-qh)*d).std()/N**.5)
    print('clip',cl,'averaged slope',gap(qv.mean()),'lam*var a %.4f'%(lm*a.var()),'| score read, baseline E[Q|inside]',gap((Q-base)*xi/sg),'| baseline off by .1',gap((Q-base-.1)*xi/sg),'| E[q d; on face] %.4f'%((qv*d*~ins).mean()))
# claim 6 ratios, known lambda=1
z=g.standard_normal(2000000)
for mu,sd in((0,.1),(.9,.3),(2,1.),(8,4.)):
    S=mu+sd*z;A=clip(S);At=clip(mu+sd*g.standard_normal(z.size));am=clip(mu);L=lambda a:(S*(A-a)-(A*A-a*a)/2).mean();print('S~N(%.1f,%.1f) draw/mean loss %.2f'%(mu,sd,L(At)/L(am)))
print('unknown lambda interior example ratio',1+2/3,'time',round(time.time()-t0))

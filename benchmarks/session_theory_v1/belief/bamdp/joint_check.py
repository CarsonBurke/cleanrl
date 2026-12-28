"""usage: joint_check.py N sd noise case...   deterministic 4-state 2-act bodies, truth by rollouts of the frozen current rule."""
import numpy as np,sys,time
t0=time.time();n,m,c=4,2,.1;iu=np.triu_indices(n);ju=np.triu_indices(m)
q2=lambda s:s[:,iu[0]]*s[:,iu[1]]
phi=lambda s:np.hstack([s,q2(s)])
def dphi(s,d):return np.hstack([d,d[:,iu[0]]*s[:,iu[1]]+s[:,iu[0]]*d[:,iu[1]]])
def body(seed,case):
    r=np.random.default_rng(seed);A=.9*np.linalg.qr(r.standard_normal((n,n)))[0];B=.4*r.standard_normal((n,m));G=.3*np.linalg.pinv(B)@A;K=G+.1*r.standard_normal((m,n))
    if max(abs(np.linalg.eigvals(A-B@K)))>.97 or max(abs(np.linalg.eigvals(A-B@G)))>.97:return None
    W=r.standard_normal((n,n));V=r.standard_normal((n,m));C=r.standard_normal((n,n));C/=np.linalg.norm(C,2)
    gam=.3 if case in('body','all') else 0;kap=2. if case in('bend','all') else 0;cs=1. if case in('feat','all') else 0
    f=lambda s,a:s@A.T+a@B.T+gam*(np.tanh(s@W.T+a@V.T)-np.tanh(s@W.T)*.5)@C.T
    cost=lambda s:c*(1+kap*s[:,0]**2)
    pay=lambda s,a:-(s**2).sum(1)-cost(s)*(a**2).sum(1)+cs*np.cos(3*s[:,0])
    return r,A,B,G,K,f,pay,cost
def one(seed,N,sd,noise,case,off=.3):
    z=body(seed,case)
    if z is None:return None
    r,A,B,G,K,f,pay,cost=z;E=1 if case=='onelife' else N//50;L=N//E
    s=r.standard_normal((E,n));S=[];Y=[];AA=[]
    ln=.1 if case=='chance' else 0
    for t in range(L):
        a=-s@G.T+sd*r.standard_normal((E,m));y=f(s,a)+ln*r.standard_normal((E,n));S.append(s);Y.append(y);AA.append(a);s=y
    s=np.concatenate(S);y=np.concatenate(Y);a=np.concatenate(AA)
    if not np.isfinite(y).all() or abs(y).max()>50:return None
    mm=lambda s:-s@K.T;b=a-mm(s);R=pay(s,a)+noise*r.standard_normal(len(s))
    # places of the current rule
    p=r.standard_normal((60,n));P=[]
    if case=='onelife':p=s[r.integers(0,len(s),60)]
    for t in range(20):
        if t%4==0:P.append(p)
        p=f(p,mm(p))
    P=np.concatenate(P)
    def Q(s,a):
        tot=pay(s,a);s=f(s,a)
        for _ in range(250):aa=mm(s);tot=tot+pay(s,aa);s=f(s,aa)
        base=pay(np.zeros((1,n)),np.zeros((1,m)))[0];return tot-251*base
    e=1e-3*np.eye(m);M0=mm(P);Q0=Q(P,M0)
    if not np.isfinite(Q0).all():return None
    qt=np.stack([(Q(P,M0+e[i])-Q(P,M0-e[i]))/2e-3 for i in range(m)],1);h=1e-2*np.eye(m)
    Kt=-np.stack([np.stack([(Q(P,M0+h[i]+h[j])-Q(P,M0+h[i]-h[j])-Q(P,M0-h[i]+h[j])+Q(P,M0-h[i]-h[j]))/4e-4 for j in range(m)],1) for i in range(m)],1)
    # learnt body: average act slope from the rows, then a 30% error; rest refitted
    one_=np.ones((len(s),1));Bf=np.linalg.lstsq(np.hstack([one_,s,a]),y,rcond=None)[0][1+n:].T
    Bh=Bf+off*np.linalg.norm(Bf)/np.sqrt(B.size)*r.standard_normal(B.shape);co=np.linalg.lstsq(np.hstack([one_,s]),y-a@Bh.T,rcond=None)[0]
    land=lambda s,a:np.hstack([np.ones((len(s),1)),s])@co+a@Bh.T
    ra=lambda s:-2*cost(s)[:,None]*mm(s)
    dv=phi(s)-phi(y);quad=np.stack([-(.5 if i==j else 1.)*b[:,i]*b[:,j] for i,j in zip(*ju)],1)
    ub=lambda s:np.hstack([np.ones((len(s),1)),s]);lin=lambda s,b:(b[:,:,None]*ub(s)[:,None,:]).reshape(len(s),-1);Li=lin(s,b)
    k=dv.shape[1];ys=land(s,mm(s));yP=land(P,M0);out={}
    def tied(w):return ra(P)+np.stack([dphi(yP,np.repeat(Bh[:,i][None],len(P),0))@w for i in range(m)],1)
    def mat(v):K_=np.zeros((m,m));K_[ju]=v;return K_+np.triu(K_,1).T
    ls=lambda X,z:np.linalg.lstsq(X,z,rcond=None)[0]
    w=ls(np.hstack([one_,dv]),R);out['raw']=(tied(w[1:1+k]),None)
    w=ls(np.hstack([one_,dv,quad,Li]),R);out['nobody']=(ub(P)@w[-m*(n+1):].reshape(m,n+1).T,mat(w[1+k:1+k+3]))
    X=np.hstack([one_,dv+dphi(ys,b@Bh.T),quad]);z=R-(ra(s)*b).sum(1)
    w=ls(X,z);out['tied']=(tied(w[1:1+k]),mat(w[1+k:]))
    def reml(X,z,Zs):
        qq,_=np.linalg.qr(X);Z=np.hstack(Zs);Zp=Z-qq@(qq.T@Z);zz=z-qq@(qq.T@z);g0=Zp.T@Zp;u=Zp.T@zz;tt=zz@zz;dof=len(z)-X.shape[1];best=None
        sz=[q.shape[1] for q in Zs];gr=np.r_[1e-9,np.logspace(-5,5,16)]
        for g in np.array(np.meshgrid(*[gr]*len(Zs))).reshape(len(Zs),-1).T:
            d=np.sqrt(np.repeat(g,sz));H=np.eye(len(d))+d[:,None]*g0*d;v=np.linalg.solve(H,d*u);s2=(tt-(d*u)@v)/dof;l=dof*np.log(s2)+np.linalg.slogdet(H)[1]
            if best is None or l<best[0]:best=(l,d*v)
        D=best[1];return D,ls(X,z-Z@D)
    D,w=reml(X,z,[Li]);out['joint']=(tied(w[1:1+k])+ub(P)@D.reshape(m,n+1).T,mat(w[1+k:]))
    # difference form: r - [r(s,a)-r(s,m)] = rho+h(s)-h(y)+h(land(s,a))-h(land(s,m)) + D.b - b'Eb/2, both D and E sized by the rows
    Xd=np.hstack([one_,dv+phi(land(s,a))-phi(ys)]);zd=R-(pay(s,a)-pay(s,mm(s)))
    D,w=reml(Xd,zd,[Li,quad]);wv=w[1:1+k];H=np.zeros((n,n));H[iu]=wv[n:];H=H+H.T
    Kd=2*cost(P)[:,None,None]*np.eye(m)-Bh.T@H@Bh+mat(D[-3:]);out['diff']=(tied(wv)+ub(P)@D[:-3].reshape(m,n+1).T,Kd)
    res={};best=(np.einsum('ni,nij,nj->n',qt,np.linalg.inv(Kt),qt)/2).mean()
    for nme,(q,Kh) in out.items():
        er=np.linalg.norm(q-qt)/np.linalg.norm(qt)
        if Kh is None:res[nme]=(er,np.nan,np.nan,np.nan,np.nan);continue
        Kh=np.broadcast_to(Kh,Kt.shape);ev=np.linalg.eigvalsh(Kh);g=lambda KK:(lambda v:v if np.isfinite(v) else -1e9)((Q(P,M0+np.linalg.solve(KK,q[...,None])[...,0])-Q0).mean()/best)
        res[nme]=(er,np.linalg.norm(Kh-Kt)/np.linalg.norm(Kt),(ev[:,0]<=0).mean(),g(Kh),g(Kt))
    return res
N,sd,noise=int(sys.argv[1]),float(sys.argv[2]),float(sys.argv[3])
for case in sys.argv[4:]:
    with np.errstate(all='ignore'):Rs=[x for x in(one(k,N,sd,noise,case) for k in range(20)) if x]
    print('N %d act sd %.1f pay sd %.1f %-8s bodies %d'%(N,sd,noise,case,len(Rs)))
    for nm in('raw','nobody','tied','joint','diff'):
        a=np.array([x[nm] for x in Rs]);print('   %-7s q err med %.3f p90 %.3f | K err med %.2f, bodies not pos-def %.2f | gain of a+q/K: med %.2f worst %.3g | with true K med %.2f'%(nm,np.median(a[:,0]),np.quantile(a[:,0],.9),np.median(a[:,1]),a[:,2].mean(),np.median(a[:,3]),a[:,3].min(),np.median(a[:,4])))
print('time',round(time.time()-t0),flush=True)

"""usage: arms_check.py N sd case...  pay noise .1, deterministic landing unless case has 'chance'.
Body models: T true, F fitted on the rows with a family that contains it, X fitted with linear landing + quadratic pay.
Arms: raw, tied, joint (REML D, free bend), unexp (the coordinator's row), unexp+D (free D.b - b'Eb/2 on top, both sized by REML); nobody has no model."""
import numpy as np,sys,time
t0=time.time();n,m,c=4,2,.1;iu=np.triu_indices(n);ju=np.triu_indices(m);iv=np.triu_indices(n+m)
qd=lambda s,i:s[:,i[0]]*s[:,i[1]];I1=lambda s:np.ones((len(s),1));ls=lambda X,z:np.linalg.lstsq(X,z,rcond=None)[0]
from itertools import combinations_with_replacement as cw
MON=[list(q) for d in(3,4) for q in cw(range(n),d)];RICH=[False]
phi=lambda s:np.hstack([s,qd(s,iu)]+([np.stack([s[:,q].prod(1) for q in MON],1)] if RICH[0] else []));ub=lambda s:np.hstack([I1(s),s])
def one(seed,N,sd,case):
    RICH[0]='rich' in case;r=np.random.default_rng(seed);A=.9*np.linalg.qr(r.standard_normal((n,n)))[0];B=.4*r.standard_normal((n,m));G=.3*np.linalg.pinv(B)@A
    gap=.3 if 'far' in case else .1;K=G+gap*r.standard_normal((m,n))
    if max(abs(np.linalg.eigvals(A-B@K)))>.95 or max(abs(np.linalg.eigvals(A-B@G)))>.95:return None
    W=r.standard_normal((n,n));V=r.standard_normal((n,m));C=r.standard_normal((n,n));C/=np.linalg.norm(C,2)
    gam=0 if 'lq' in case else .1 if 'mild' in case else .3;kap=2. if 'bend' in case else 0;cs=1. if 'feat' in case else 0;ln=.1 if 'chance' in case else 0
    f=lambda s,a:s@A.T+a@B.T+gam*(np.tanh(s@W.T+a@V.T)-.5*np.tanh(s@W.T))@C.T
    pay=lambda s,a:-(s**2).sum(1)-c*(1+kap*s[:,0]**2)*(a**2).sum(1)+cs*np.cos(3*s[:,0]);mm=lambda s:-s@K.T
    E=1 if 'onelife' in case else N//50;s=r.standard_normal((E,n));S=[];Y=[];AA=[]
    for t in range(N//E):
        a=-s@G.T+sd*r.standard_normal((E,m));y=f(s,a)+ln*r.standard_normal((E,n));S.append(s);Y.append(y);AA.append(a);s=y
    s=np.concatenate(S);y=np.concatenate(Y);a=np.concatenate(AA)
    if not np.isfinite(y).all() or abs(y).max()>30:return None
    b=a-mm(s);R=pay(s,a)+.1*r.standard_normal(len(s));p=r.standard_normal((60,n)) if E>1 else s[r.integers(0,N,60)];P=[]
    for t in range(20):
        if t%4==0:P.append(p)
        p=f(p,mm(p))+ln*r.standard_normal(p.shape)
    P=np.concatenate(P);M0=mm(P);z0=np.zeros((1,n));base=pay(z0,z0[:,:m])[0]
    T=200;reps=40 if ln else 1;zn=ln*np.random.default_rng(9).standard_normal((T+1,reps,1,n))
    def Q(s,a,T=T):
        g,q=s.shape[0],reps;s=np.repeat(s[None],q,0).reshape(-1,n);a=np.repeat(a[None],q,0).reshape(-1,m);tot=0
        for t in range(T+1):tot=tot+pay(s,a)-base;s=f(s,a)+np.broadcast_to(zn[t],(q,g,n)).reshape(-1,n);a=mm(s)
        return tot.reshape(q,g).mean(0)
    fd=lambda F,s,e:np.stack([(F(s,mm(s)+e*np.eye(m)[i])-F(s,mm(s)-e*np.eye(m)[i]))/(2*e) for i in range(m)],1)
    hs=lambda F,s,e:-np.stack([np.stack([(F(s,mm(s)+e*(u+v))-F(s,mm(s)+e*(u-v))-F(s,mm(s)-e*(u-v))+F(s,mm(s)-e*(u+v)))/(4*e*e) for v in np.eye(m)],1) for u in np.eye(m)],1)
    qt=fd(Q,P,1e-3)
    if not ln and np.linalg.norm(fd(lambda s,a:Q(s,a,100),P,1e-3)-qt)>1e-3*np.linalg.norm(qt):return None
    if not np.isfinite(qt).all() or abs(p).max()>30:return None
    Q0=Q(P,M0);Kt=hs(Q,P,1e-2);Kp=np.linalg.eigvalsh(Kt)[:,0]>0;evt,Ut=np.linalg.eigh(Kt);best=((np.einsum('nij,ni->nj',Ut,qt)**2/abs(evt)).sum(1)/2).mean()
    sa=lambda s,a:np.hstack([s,a]);bX=lambda s,a:np.hstack([I1(s),s,a]);pX=lambda s,a:np.hstack([I1(s),sa(s,a),qd(sa(s,a),iv)])
    bF=lambda s,a:np.hstack([bX(s,a),np.tanh(s@W.T+a@V.T),np.tanh(s@W.T)]);pF=lambda s,a:np.hstack([pX(s,a),(s[:,:1]**2)*(a**2).sum(1)[:,None],np.cos(3*s[:,:1])])
    def mk(bf,pf):
        w=ls(bf(s,a),y);v=ls(pf(s,a),R);return (lambda s,a:bf(s,a)@w),(lambda s,a:pf(s,a)@v)
    dv=phi(s)-phi(y);k=dv.shape[1];quad=np.stack([-(.5 if i==j else 1.)*b[:,i]*b[:,j] for i,j in zip(*ju)],1);Li=(b[:,:,None]*ub(s)[:,None,:]).reshape(len(s),-1);o=I1(s)
    mat=lambda v:np.array([[v[0],v[1]],[v[1],v[2]]])
    def reml(X,z,Zs):
        qq,_=np.linalg.qr(X);Z=np.hstack(Zs);Zp=Z-qq@(qq.T@Z);zz=z-qq@(qq.T@z);g0=Zp.T@Zp;u=Zp.T@zz;tt=zz@zz;dof=len(z)-X.shape[1];bst=None
        sz=[q.shape[1] for q in Zs];gr=np.r_[1e-9,np.logspace(-4,5,13)]
        for g in np.array(np.meshgrid(*[gr]*len(Zs))).reshape(len(Zs),-1).T:
            d=np.sqrt(np.repeat(g,sz));H=np.eye(len(d))+d[:,None]*g0*d;v=np.linalg.solve(H,d*u);l=dof*np.log((tt-(d*u)@v)/dof)+np.linalg.slogdet(H)[1]
            if bst is None or l<bst[0]:bst=(l,d*v)
        return bst[1],ls(X,z-Z@bst[1])
    def score(q,Kh):
        er=np.linalg.norm(q-qt)/np.linalg.norm(qt)
        if Kh is None:return er,np.nan,np.nan,np.nan,np.nan
        Kh=np.broadcast_to(Kh,Kt.shape);gs=[]
        ev,U=np.linalg.eigh(Kh);Ka=np.einsum('nij,nj,nkj->nik',U,abs(ev),U);Km=np.broadcast_to(Kh.mean(0),Kt.shape)
        for KK in(Kh,Ka,Km):g=(Q(P,M0+np.linalg.solve(KK,q[...,None])[...,0])-Q0).mean()/best;gs.append(g if np.isfinite(g) else -1e9)
        return (er,(ev[:,0]<=0).mean(),*gs)
    out={};w=ls(np.hstack([o,dv,quad,Li]),R);out['-','nobody']=score(ub(P)@w[-m*(n+1):].reshape(m,n+1).T,mat(w[1+k:4+k]))
    for nm,(F,rh) in dict(T=(f,pay),F=mk(bF,pF),X=mk(bX,pX)).items():
        Qh=lambda w:(lambda s,a:rh(s,a)+phi(F(s,a))@w);ms=mm(s);pf=lambda s,a:phi(F(s,a))
        # columns of b.grad_a h(F) at m, by central difference along b
        dcol=(pf(s,ms+1e-4*b)-pf(s,ms-1e-4*b))/2e-4;drb=(rh(s,ms+1e-4*b)-rh(s,ms-1e-4*b))/2e-4
        w=ls(np.hstack([o,dv]),R)[1:];out[nm,'raw']=score(fd(Qh(w),P,1e-4),hs(Qh(w),P,1e-2))
        X=np.hstack([o,dv+dcol,quad]);z=R-drb;w=ls(X,z);out[nm,'tied']=score(fd(Qh(w[1:1+k]),P,1e-4),mat(w[1+k:]))
        D,w=reml(X,z,[Li]);out[nm,'joint']=score(fd(Qh(w[1:1+k]),P,1e-4)+ub(P)@D.reshape(m,n+1).T,mat(w[1+k:]))
        X=np.hstack([o,dv+pf(s,a)-pf(s,ms)]);z=R-rh(s,a)+rh(s,ms);w=ls(X,z)[1:];out[nm,'unexp']=score(fd(Qh(w),P,1e-4),hs(Qh(w),P,1e-2))
        Zi=np.hstack([o,phi(s)-pf(s,ms)]);w0=ls(Zi.T@X,Zi.T@z)[1:];out[nm,'unexpIV']=score(fd(Qh(w0),P,1e-4),hs(Qh(w0),P,1e-2))
        w0=ls(np.hstack([o,phi(s)-pf(s,ms)]),z)[1:];out[nm,'modelland']=score(fd(Qh(w0),P,1e-4),hs(Qh(w0),P,1e-2))
        
        if 'noD' in case:continue
        D,w=reml(X,z,[Li,quad]);w=w[1:];out[nm,'unexp+D']=score(fd(Qh(w),P,1e-4)+ub(P)@D[:-3].reshape(m,n+1).T,hs(Qh(w),P,1e-2)+mat(D[-3:]))
    out['-','truth']=score(qt,Kt)
    return out
N,sd=int(sys.argv[1]),float(sys.argv[2])
for case in sys.argv[3:]:
    with np.errstate(all='ignore'):
        Rs=[]
        for k in range(100):
            x=one(k,N,sd,case)
            if x:Rs.append(x)
            if len(Rs)==(8 if 'chance' in case else 20):break
    print('## N %d act sd %.1f %s bodies %d | q error med (p90) ; share of bodies/places K not pos-def ; median gain with K / |K| / place-mean K'%(N,sd,case,len(Rs)))
    for nm in '-TFX':
        L=[]
        for key in Rs[0]:
            if key[0]==nm:a=np.array([x[key] for x in Rs]);L.append('%s %.3f (%.2f); %.2f; %.2f/%.2f/%.2f'%(key[1],np.median(a[:,0]),np.quantile(a[:,0],.9),a[:,1].mean(),*np.median(a[:,2:],0)))
        print('  ',nm,' | '.join(L))
    print('   t',round(time.time()-t0),flush=True)

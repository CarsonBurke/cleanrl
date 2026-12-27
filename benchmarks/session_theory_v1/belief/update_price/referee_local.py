import sys,time,numpy as np
from multiprocessing import Pool
sys.path.insert(0,'/var/tmp/oab/bodyproof/lq/referee')
from referee_fluid_price import fix,table,local,J0
R_=.5
def wide(a):  # same body/posterior as referee_fluid_price2; 'unsat' = price of living with current precision for the rest of life
    rule,n,L=a;cA,cB,delta=.55,.5,.8;rng=np.random.default_rng(11);A=cA+delta*(rng.random(L)-.5);B=cB+delta*(rng.random(L)-.5)
    W,Ks=table(A,B,min(n,200));wf,Kf,_=fix(A,B);lam=12/delta**2;a11=np.full(L,lam);a22=a11.copy();a12=0*A;t1=a11*cA;t2=a22*cB;x=0*A;R=0*A
    g=np.geomspace(.01,3,24);base=np.concatenate([[0],g,-g])
    for t in range(n):
        m=n-t;det=a11*a22-a12**2;mA=np.clip((a22*t1-a12*t2)/det,cA-.4,cA+.4);mB=np.clip((a11*t2-a12*t1)/det,cB-.4,cB+.4)
        w,K,_,_,_,k=local(mA,mB);Kg=table(mA,mB,m)[1][m] if m<=40 else K;d=0
        if m>1 and rule!='greedy':
            def score(D):
                u=(Kg*x)[:,None]+D;l11=a11[:,None]+x[:,None]**2;l12=a12[:,None]+x[:,None]*u;l22=a22[:,None]+u*u;c=K[:,None]
                p=(1+c*c)**2*(l11*l22-l12**2)/(c*c*l22+2*c*l12+l11);q=k[:,None]
                return D*D+(q*(m-1)/p if rule=='unsat' else q/p+(J0(p,q,1.,m-2) if m>2 else 0))
            D=np.sqrt(np.sqrt(k*m))[:,None]*base;S=score(D);S[:,0]-=1e-9*abs(S[:,0]);i=S.argmin(1);d=D[np.arange(L),i];D2=d[:,None]*np.linspace(.8,1.25,10);d=np.where(i==0,0,D2[np.arange(L),score(D2).argmin(1)])
        u=Kg*x+d;KT,WT=(Ks[m],W[m]) if m<=200 else (Kf,wf);R+=WT*(u-KT*x)**2;xn=A*x+B*u+rng.standard_normal(L)
        a11+=x*x;a12+=x*u;a22+=u*u;t1+=x*xn;t2+=u*xn;x=xn
    H,K,_,_,_,k=local(A,B);return a,R,(2*H*np.sqrt(k*n)).mean()
def loc(a):   # Section 7 simpler rule, scalar physical body, centre known, reading x'-Ax-Bu
    frac,n,L,rule=a;rng=np.random.default_rng(5);A,B=.55,.5;D,K,H=[float(z) for z in fix(np.array(A),np.array(B))];F=A+B*K;Sg=1/(1-F*F);Lc=H*F;k=Lc*Lc*Sg;p=frac*np.sqrt(k);tau=3.
    U=rng.normal(size=L)/np.sqrt(p);T=tau*rng.normal(size=L);Bn=B+n**-.25*U*np.sqrt(D);An=A-(Bn-B)*K+n**-.5*T;ok=(abs(An)<1.2);U,T,An,Bn=[z[ok] for z in(U,T,An,Bn)];L=len(U)
    W,Ks=table(An,Bn,min(n,300));x=np.zeros(L);Q=np.full(L,tau**-2);C=0*x;B0=np.full(L,p);y1=0*x;y2=0*x;Rg=0*x;g0=np.geomspace(1e-3,30,60);g0=np.concatenate([[0],g0,-g0])
    for t in range(n):
        j=n-t;aa=x/np.sqrt(n);S=B0-C*C/Q;M=(y2-C/Q*y1)/S;g=-M*Lc*aa;be=k*(j-1)/n;J=C/Q;de=1+aa*aa/Q
        if rule=='greedy': b=g
        else:
            f=lambda b:(b-g[:,None])**2+be/(S[:,None]+(b-(J*aa)[:,None])**2/de[:,None])
            c=g[:,None]+k**.25*g0;i=f(c).argmin(1);st=k**.25*abs(g0[i]);b=c[np.arange(L),i];c=b[:,None]+st[:,None]*np.linspace(-.2,.2,21);b=c[np.arange(L),f(c).argmin(1)]
        u=K*x+n**.25*b/np.sqrt(D);KT,WT=Ks[min(j,300)],W[min(j,300)];Rg+=WT*(u-KT*x)**2;xn=An*x+Bn*u+rng.standard_normal(L)
        r=xn-A*x-B*u;Q+=aa*aa;C+=b*aa;B0+=b*b;y1+=r*aa;y2+=r*b;x=xn
    s=max(1,frac);fv=np.sqrt(k)*(s-frac+1/s);return a,Rg/np.sqrt(n)/np.sqrt(k),fv/np.sqrt(k),1/frac
if __name__=='__main__':
    rng=np.random.default_rng(0);t0=time.time()
    # residual (8), d=3,m=2
    d,m=3,2;A=rng.normal(size=(d,d))*.3;B=rng.normal(size=(d,m));K=rng.normal(size=(m,d));Om=np.eye(d)*1.7;Dh=np.diag([1.3,.6]);U=rng.normal(size=(d,m));T=rng.normal(size=(d,d));n=1e4
    s=lambda M:np.sqrt(M);Bn=B+n**-.25*s(Om)@U@s(Dh);An=A-(Bn-B)@K+n**-.5*s(Om)@T;x=rng.normal(size=d);u=rng.normal(size=m);z=n**.25*s(Dh)@(u-K@x);rhs=(T@x+U@z)/np.sqrt(n)
    inv=np.linalg.inv(s(Om));mean=An@x+Bn@u;print('(8) as written, residual error %.3g ; with x\'-Ax-Bu %.3g'%(np.linalg.norm(inv@(mean-(A+B@K)@x)-rhs),np.linalg.norm(inv@(mean-A@x-B@u)-rhs)))
    # (23): one-row optimum
    bad=1e9
    for _ in range(300):
        m=rng.integers(1,5);G=rng.normal(size=(m,m));S=G@G.T/m+.01*np.eye(m);be=np.exp(rng.uniform(-2,3));l=np.linalg.eigvalsh(S);nu=np.clip(np.sqrt(be),l,np.r_[l[1:],np.inf]);best=(nu+be/nu-l).sum()
        bad=min(bad,min(b@b+be*np.trace(np.linalg.inv(S+np.outer(b,b))) for b in rng.normal(size=(200,m))*np.exp(rng.uniform(-3,2,(200,1))))-best)
    print('(23) min(challenger-claim) %.3g'%bad)
    print('GreedyFlat gains k0,k1,k:',[round(float(fix(np.array(a),np.array(b))[1]),4) for a,b in((.55,.5),(.95,.1),(.95,.9))])
    LL={100:4000,1000:3000,10000:1500,100000:400}
    jobs=[(wide,(r,n,LL[n])) for n in LL for r in('greedy','normal','unsat')]+[(loc,(fr,n,L,r)) for n,L in((1000,3000),(10000,1500),(100000,500)) for fr in(.25,) for r in('greedy','rule')]+[(loc,(2.,10000,1500,'rule'))]
    with Pool(6) as P: rs=[P.apply_async(f,(a,)) for f,a in sorted(jobs,key=lambda q:-q[1][1])];rs=[r.get() for r in rs]
    G={r[0]:r for r in rs}
    for a,X,*o in rs:
        if a[0] in('greedy','normal','unsat'): d=X-G[('normal',)+a[1:]][1];print('wide',a,'excess %.2f+-%.2f, minus normal %.2f+-%.2f, 2Hsqrt(kn) %.2f'%(X.mean(),X.std()/len(X)**.5,d.mean(),d.std()/len(X)**.5,o[0]))
        else: print('local p/sqrt(k)=%g n=%d %s: regret/sqrt(kn) %.3f+-%.3f ; proved limit %.3f ; never buying %.3f'%(a[0],a[1],a[3],X.mean(),X.std()/len(X)**.5,*o))
    print('sec',time.time()-t0)

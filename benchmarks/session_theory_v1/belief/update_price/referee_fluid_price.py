# Scalar LQ, v=1, x0=0, uniform square truth, moment-matched Gaussian posterior (mean clipped to the square for gains).
# Excess = sum w_m (u-K_m x)^2 at the true body: exact completion of the square (finite-horizon oracle).
import numpy as np, time
from multiprocessing import Pool
r=.5
def fix(A,B):
    b=r+B*B-A*A*r; P=(-b+np.sqrt(b*b+4*B*B*A*A*r))/(2*B*B); h=1+P; w=r+B*B*h; return w,-A*B*h/w,h
def table(A,B,mmax):
    P=0*A;W=[None];Ks=[None]
    for _ in range(mmax): h=1+P;w=r+B*B*h;W.append(w);Ks.append(-A*B*h/w);P=A*A*r*h/w
    return W,Ks
def local(A,B):
    w,K,h=fix(A,B);e=1e-5;gA=(fix(A+e,B)[1]-fix(A-e,B)[1])/(2*e);gB=(fix(A,B+e)[1]-fix(A,B-e)[1])/(2*e)
    DK=gB-K*gA;rho=A+B*K;return w,K,gA,gB,DK*DK,DK*DK/(1-rho*rho)
def J0(p,k,H,h): # fluid, M=0
    s=np.sqrt(k*h);return np.where(p<s,H*(2*s-p),k*H*h/p)
def run(a):
    rule,c,delta,n,L=a; rng=np.random.default_rng(7); cA,cB=.55,.5
    A=cA+delta*(rng.random(L)-.5);B=cB+delta*(rng.random(L)-.5);W,Ks=table(A,B,min(n,200));wf,Kf,_=fix(A,B)
    lam=12/delta**2;a11=np.full(L,lam);a22=a11.copy();a12=np.zeros(L);t1=a11*cA;t2=a22*cB;x=np.zeros(L);R=np.zeros(L);dep=np.zeros(L);big=np.zeros(L)
    base=np.concatenate([[0],np.geomspace(.01,3,24)]);base=np.concatenate([base,-base[1:]])
    for t in range(n):
        m=n-t;det=a11*a22-a12**2;mA=np.clip((a22*t1-a12*t2)/det,cA-delta/2,cA+delta/2);mB=np.clip((a11*t2-a12*t1)/det,cB-delta/2,cB+delta/2)
        w,K,gA,gB,DK2,k=local(mA,mB);Kg=table(mA,mB,m)[1][m] if m<=40 else K
        d=np.zeros(L)
        if rule!='greedy' and m>1:
            kk=k*c*c;u0=Kg*x
            def score(D):
                u=u0[:,None]+D;l11=a11[:,None]+x[:,None]**2;l12=a12[:,None]+x[:,None]*u;l22=a22[:,None]+u*u
                var=(gA[:,None]**2*l22-2*gA[:,None]*gB[:,None]*l12+gB[:,None]**2*l11)/(l11*l22-l12**2)
                p=DK2[:,None]/var;H=w[:,None];q=kk[:,None]
                if rule=='literal': return H*D*D+J0(p,q,H,m-1)
                return H*D*D+q*H/p+(J0(p,q,H,m-2) if m>2 else 0)   # turn-by-turn form: next turn's price is paid before the next buy
            sc=np.sqrt(np.sqrt(kk*m));D=sc[:,None]*base;S=score(D);S[:,0]-=1e-9*abs(S[:,0]);i=S.argmin(1);d=D[np.arange(L),i]
            D2=d[:,None]*np.linspace(.8,1.25,10);d=np.where(i==0,0,D2[np.arange(L),score(D2).argmin(1)])
        u=Kg*x+d;dep+=w*d*d;big=np.maximum(big,abs(d));KT,WT=(Ks[m],W[m]) if m<=200 else (Kf,wf)
        R+=WT*(u-KT*x)**2;xn=A*x+B*u+rng.standard_normal(L)
        a11+=x*x;a12+=x*u;a22+=u*u;t1+=x*xn;t2+=u*xn;x=xn
    H,_,_,_,DK2,k=local(A,B);_,_,gA,gB,_,_=local(A,B);p0=DK2*lam/(gA**2+gB**2)
    return a,R.mean(),R.std()/np.sqrt(L),dep.mean(),big.mean(),(2*H*np.sqrt(k*n)).mean(),J0(p0,k,H,n).mean(),np.median(p0/np.sqrt(k*n)),np.median(R)
if __name__=='__main__':
    # HJB with M>0: stationarity of P, by brute minimisation
    for M in(.03,1.,5.):
        k,h=.4,200.;P=np.geomspace(1e-3,1e3,2000001);f=P+k/M*np.log1p(M*h/P);P_=P[f.argmin()];print(f'M={M}: argmin P={P_:.4f}  P(P+Mh)/(kappa h)={P_*(P_+M*h)/(k*h):.4f}  kappa/M={k/M:.4f}')
    H,K,_,_,D2,k=local(np.array(.55),np.array(.5));print('centre: H=%.3f K=%.3f kappa=%.3f'%(H,K,k))
    LL={100:4000,1000:3000,10000:800};jobs=[(ru,1,d,n,LL[n]) for d in(.2,.8) for n in LL for ru in('greedy','literal','turn')]+[('turn',c,.8,n,LL[n]) for n in LL for c in(.5,2)]
    t0=time.time()
    with Pool(6) as P:
        for a,*o in P.imap(run,sorted(jobs,key=lambda j:-j[3])): print(a[:4],'excess %.2f +- %.2f | departures cost %.2f, biggest |d| %.2f | 2H sqrt(kn) %.2f, J(p0,n) %.2f, median p0/P %.2f | median excess %.2f'%tuple(o),flush=True)
    print('sec',time.time()-t0)

# Follow-up: rule 'normal' prices only the direction greedy rows (1,K) never teach: p = |v|^4/(v' Lam^-1 v), v=(-K,1).
import sys,numpy as np,time
from multiprocessing import Pool
sys.path.insert(0,'/var/tmp/oab/bodyproof/lq/referee')
from referee_fluid_price import fix,table,local,J0,r
cA,cB=.55,.5
def run(a):
    rule,c,delta,n,L=a; rng=np.random.default_rng(11)
    A=cA+delta*(rng.random(L)-.5);B=cB+delta*(rng.random(L)-.5);W,Ks=table(A,B,min(n,200));wf,Kf,_=fix(A,B)
    lam=12/delta**2;a11=np.full(L,lam);a22=a11.copy();a12=np.zeros(L);t1=a11*cA;t2=a22*cB;x=np.zeros(L);R=np.zeros(L)
    b=np.geomspace(.01,3,24);base=np.concatenate([[0],b,-b])
    if rule=='gridgreedy':
        g=(np.arange(64)+.5)/64-.5;GA,GB=[z.ravel() for z in np.meshgrid(cA+delta*g,cB+delta*g)];GW,GK,_=fix(GA,GB);S1=np.zeros(L);S2=S1.copy();s11=S1.copy();s12=S1.copy();s22=S1.copy()
    for t in range(n):
        m=n-t;d=0
        if rule=='gridgreedy':
            lp=np.outer(S1,GA)+np.outer(S2,GB)-.5*(np.outer(s11,GA*GA)+2*np.outer(s12,GA*GB)+np.outer(s22,GB*GB));lp-=lp.max(1,keepdims=True);p=np.exp(lp);Kg=(p@(GW*GK))/(p@GW)
        else:
            det=a11*a22-a12**2;mA=np.clip((a22*t1-a12*t2)/det,cA-delta/2,cA+delta/2);mB=np.clip((a11*t2-a12*t1)/det,cB-delta/2,cB+delta/2)
            w,K,gA,gB,DK2,k=local(mA,mB);Kg=table(mA,mB,m)[1][m] if m<=40 else K
        if rule in('turn','normal') and m>1:
            kk=k*c*c;u0=Kg*x
            def score(D):
                u=u0[:,None]+D;l11=a11[:,None]+x[:,None]**2;l12=a12[:,None]+x[:,None]*u;l22=a22[:,None]+u*u;dt=l11*l22-l12**2
                if rule=='turn': p=DK2[:,None]*dt/(gA[:,None]**2*l22-2*gA[:,None]*gB[:,None]*l12+gB[:,None]**2*l11)
                else: Kc=K[:,None];p=(1+Kc*Kc)**2*dt/(Kc*Kc*l22+2*Kc*l12+l11)
                H=w[:,None];q=kk[:,None];return H*D*D+q*H/p+(J0(p,q,H,m-2) if m>2 else 0)
            sc=np.sqrt(np.sqrt(kk*m));D=sc[:,None]*base;S=score(D);S[:,0]-=1e-9*abs(S[:,0]);i=S.argmin(1);d=D[np.arange(L),i]
            D2=d[:,None]*np.linspace(.8,1.25,10);d=np.where(i==0,0,D2[np.arange(L),score(D2).argmin(1)])
        u=Kg*x+d;KT,WT=(Ks[m],W[m]) if m<=200 else (Kf,wf);R+=WT*(u-KT*x)**2;xn=A*x+B*u+rng.standard_normal(L)
        if rule=='gridgreedy': s11+=x*x;s12+=x*u;s22+=u*u;S1+=x*xn;S2+=u*xn
        else: a11+=x*x;a12+=x*u;a22+=u*u;t1+=x*xn;t2+=u*xn
        x=xn
    H,K,gA,gB,DK2,k=local(A,B);Sx=k/DK2;pn=(1+K*K)*lam
    tang=(H*(gA+K*gB)**2/(1+K*K)**2*np.log1p(n*Sx*(1+K*K)/lam)).mean() # tangent part, learnt free
    s=np.sqrt(k*n);return a,R,J0(pn,k,H,n).mean(),tang,(k*H*n/pn).mean(),np.median(pn/s),(2*H*s).mean()
if __name__=='__main__':
    LL={100:4000,1000:3000,10000:1500,100000:400};t0=time.time()
    jobs=[(ru,1,d,n,LL[n]) for d in(.2,.8) for n in LL for ru in('greedy','turn','normal')]+[('normal',c,.8,n,LL[n]) for n in(10000,100000) for c in(.5,2)]+[('gridgreedy',1,.8,n,400) for n in(100,1000)]+[('greedy',1,.8,n,400) for n in(100,1000)]
    with Pool(6) as P: res=P.map(run,sorted(jobs,key=lambda j:-j[3]),chunksize=1)
    G={a:o for a,*o in res}
    for a,o in G.items():
        R=o[0];g=G.get(('greedy',)+a[1:]) or G.get(('greedy',1)+a[2:]);df=R-g[0] if a[0]!='gridgreedy' else R-G[('greedy',1)+a[2:]][0]
        print(a,'excess %.2f+-%.2f  minus greedy (paired) %.2f+-%.2f | J(p_normal) %.2f + tangent %.2f | never buy %.2f | median p/P %.2f | 2Hsqrt(kn) %.2f'%(R.mean(),R.std()/len(R)**.5,df.mean(),df.std()/len(R)**.5,*o[1:]),flush=True)
    print('sec',time.time()-t0)

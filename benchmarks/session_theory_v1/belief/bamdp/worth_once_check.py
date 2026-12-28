"""act u=w+psi*xi (xi=+-1), pay theta*u-u^2/2, reading y=theta*u+s*nu, w=posterior mean, prior theta~N(0,1).
psi is written from the lesson pass over lived rows at the end of every block of L turns.
persist: one theta all life, whole tape repriced.  recur: a new theta (part of the body) every block, memory of it starts afresh."""
import numpy as np,sys,time
t0=time.time();n=600;L=100;K=40
def run(s,recur,label,eta,psi0=.3,seed=1,truth=False,fixed=None):
    g=np.random.default_rng(seed);TH=g.standard_normal((K,n));psi=np.full(n,psi0);loss=np.zeros(n);U=np.zeros((K*L,n));Y=U.copy();X=U.copy();PS=U.copy();trace=[];S=np.zeros(n);P=np.ones(n);stat=[]
    for k in range(K):
        th=TH[k if recur else 0]
        if recur:S=np.zeros(n);P=np.ones(n)
        if fixed=='zero':psi=np.zeros(n)
        for t in range(k*L,(k+1)*L):
            x=np.where(g.random(n)<.5,-1.,1.);w=S/P;u=w+psi*x;y=th*u+s*g.standard_normal(n);loss+=(u-th)**2/2
            U[t]=u;Y[t]=y;X[t]=x;S=S+u*y/s**2;P=P+u*u/s**2
        hat=th if truth else S/P
        lo=k*L if recur else 0;Sb,Pb=S.copy(),P.copy();pS=np.zeros(n);pP=np.zeros(n);one=np.zeros(n);les=np.zeros(n)
        for t in range((k+1)*L-1,lo-1,-1):
            u,y=U[t],Y[t];Sb=Sb-u*y/s**2;Pb=Pb-u*u/s**2;q1=hat-u;ql=pS*(y+u*hat)/s**2+pP*2*u/s**2     # dy/du=hat: today's physical slope
            one+=X[t]*q1;les+=X[t]*ql;q=q1+ql;pS=pS+q/Pb;pP=pP-q*Sb/Pb**2
        m=(k+1)*L-lo;one/=m;les/=m;stat.append((one,les))
        if label=='one':psi=np.clip(psi+eta*one,0,3)
        if label=='lesson':psi=np.clip(psi+eta*(one+les),0,3)
        trace.append(psi.mean())
    return loss,trace,stat
for s in(1.,5.,20.):
    for rec in(0,1):
        base=run(s,rec,'none',0,fixed='zero',psi0=0)[0];f=run(s,rec,'none',0);print('reading sd',s,'NEW PART EACH BLOCK' if rec else 'ONE UNKNOWN ALL LIFE','| never departs %.0f | psi fixed .3: %.0f'%(base.mean(),f[0].mean()))
        for e in(.1,1.):
            r=[run(s,rec,'one',e),run(s,rec,'lesson',e),run(s,rec,'lesson',e,truth=True)]
            print('    gain %.1f'%e,*['%s %.0f+-%.0f (psi after 1,5,40 blocks %.2f %.2f %.2f)'%(q,x[0].mean(),(x[0]-r[0][0]).std()/n**.5,x[1][0],x[1][4],x[1][39]) for q,x in zip(('one-step','lesson','lesson,true slope'),r)])
        o=np.array([x[0] for x in f[2]]);l=np.array([x[1] for x in f[2]])
        av=(lambda z,k:z[:k].mean(0)) if rec else (lambda z,k:z[k-1])
        print('    readability at psi=.3, mean/sd over lives after 100,1000,4000 rows: one-step',*['%.3f/%.3f'%(av(o,k).mean(),av(o,k).std()) for k in(1,10,40)],'| lesson',*['%.3f/%.3f'%(av(l,k).mean(),av(l,k).std()) for k in(1,10,40)],'t',round(time.time()-t0),flush=True)

# The rule of left.py, but the rest of the life is priced as it will go: act u now, then act on the guess and keep writing (guess taken as staying where it is; j equal readings = one of chance v/j). Score: - step^2 + sum over later turns of the fall in doubt against acting on the guess now too. One direction, lasting unknown b. No threshold, no search: closed form.
import numpy as np,sys
M=float(sys.argv[1]);Ns=[int(x) for x in sys.argv[2].split(',')];B=400
def v(u):x=np.clip(abs(u)-1,0,1);return M+(1-M)*x*x*(3-2*x)
gp=np.r_[np.logspace(-3,1.4,60)];grid=np.r_[-gp[::-1],0,gp]
def quad(n):
    if n<=12:return np.arange(n)*1.,np.ones(n)
    e=np.unique(np.round(np.r_[0,1,2,3,np.geomspace(4,n,10)]).astype(int));return (e[:-1]+e[1:]-1)/2.,np.diff(e)*1.
def run(kind,N):
    g=np.random.default_rng(1);th=g.normal(size=B);b=g.normal(size=B);m=np.zeros((B,2));J=np.tile(np.eye(2),(B,1,1));h=np.zeros((B,2));L=np.zeros(B);far=np.zeros(B)
    for t in range(1,N+1):
        n=N-t;c=m[:,:1];U=c+grid[None];e=(U-c)**2;vu=v(U);vm=v(c);a,k,q=J[:,0,0][:,None],J[:,0,1][:,None],J[:,1,1][:,None]
        def rest(U,vu):
            A,K_,Q=a+U*U/vu,k+U/vu,q+1/vu
            if kind=='once':return n*Q/(A*Q-K_*K_)
            s=0
            for j,w in zip(*quad(n)):A2,K2,Q2=A+j*c*c/vm,K_+j*c/vm,Q+j/vm;s=s+w*Q2/(A2*Q2-K2*K2)
            return s
        u=U[np.arange(B),(e+rest(U,vu)).argmin(1)] if n else c[:,0]
        L+=(u-th)**2;far+=abs(u-c[:,0])>.5;y=u*th+b+np.sqrt(v(u))*g.normal(size=B);f=np.stack([u,np.ones(B)],1);J=J+f[:,:,None]*f[:,None]/v(u)[:,None,None];h=h+f*(y/v(u))[:,None];m=np.linalg.solve(J,h[:,:,None])[:,:,0]
    print('noise square %g near | N %5d %-5s | loss %.2f +- %.2f = %.3f sqrt N | bold steps %.1f a life'%(M,N,kind,L.mean(),L.std()/B**.5,L.mean()/N**.5,far.mean()),flush=True)
for N in Ns:
    for k in('once','on'):run(k,N)

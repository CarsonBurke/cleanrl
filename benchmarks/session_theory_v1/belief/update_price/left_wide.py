# As calm.py with a rule that has no threshold: act = largest (turns left) x (fall in doubt) - (step off the guess)^2. Where chance hangs on the act. One direction, y = u th + b + sqrt(v(u)) noise, b unknown and lasting, pay y - u^2/2, v known: M near nought, 1 beyond |u| = 2 (smooth between 1 and 2). th ~ N(0,1), so most best acts lie in the noisy part. Rules on the same exact (th, b) memory: 'no length' = sqrt(fall)/(doubt + step^2); 'knows N' = fall/(doubt - tau + step^2) while doubt > tau = sqrt(1/N), then the guess. Leading floor over sqrt N: 2 (least chance anywhere) by Astra; small steps only: 2 E sqrt(v(th)).
import numpy as np,sys
M=float(sys.argv[1]);B=400
def v(u):x=np.clip(abs(u)-1,0,1);return M+(1-M)*x*x*(3-2*x)
gridp=np.r_[np.logspace(-3,1.4,80)];grid=np.r_[-gridp[::-1],0,gridp]
def run(kind,N):
    g=np.random.default_rng(1);th=g.normal(size=B);b=g.normal(size=B);m=np.zeros((B,2));P=np.tile(np.eye(2),(B,1,1));L=np.zeros(B);far=np.zeros(B);bold=np.zeros(B)
    for t in range(1,N+1):
        p,c,q=P[:,0,0],P[:,0,1],P[:,1,1];U=m[:,:1]+grid[None];s=v(U)+p[:,None]*U*U+2*c[:,None]*U+q[:,None];fall=(p[:,None]*U+c[:,None])**2/s;e=(U-m[:,:1])**2
        if kind=='no length':j=(np.sqrt(fall)/(p[:,None]+e)).argmax(1)
        elif kind=='turns left':j=((N-t)*fall-e).argmax(1)
        else:
            tau=N**-.5;r=np.maximum(p-tau,0);j=np.where(r>0,(fall/(r[:,None]+e+1e-15)).argmax(1),len(grid)//2)
        u=U[np.arange(B),j];st=(u-m[:,0])**2;L+=(u-th)**2;big=abs(u-m[:,0])>.5;far+=big;bold+=big*st
        y=u*th+b+np.sqrt(v(u))*g.normal(size=B);f=np.stack([u,np.ones(B)],1);Pf=np.einsum('bij,bj->bi',P,f);q_=v(u)+(f*Pf).sum(1);m=m+Pf*((y-(f*m).sum(1))/q_)[:,None];P=P-Pf[:,:,None]*Pf[:,None]/q_[:,None,None]
    print('noise square %g near, 1 far | N %5d %-9s | loss %.0f +- %.0f = %.2f sqrt N | bold steps (> .5) %.1f a life'%(M,N,kind,L.mean(),L.std()/B**.5,L.mean()/N**.5,far.mean()),flush=True)
z=np.random.default_rng(0).normal(size=200000);print('noise square %g near: small steps only at least %.2f sqrt N; floor 2 sqrt N (leading order)'%(M,2*np.sqrt(v(z)).mean()))
for N in(1000,4000,16000):
    for k in('turns left',):run(k,N)

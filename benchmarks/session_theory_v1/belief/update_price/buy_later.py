# Bounded acts: price the rest of the life with later BUYING in it, not only with free later writes.
# With the guess held at c and the pay at c known, precision X of the slope grows by I(u)=(u-c)^2/v(u) at cost (u-c)^2, and a turn costs that plus 1/X. This is a deterministic control problem; its worth
# V_n(X;c) follows exactly, backwards from the end, from the marginal worth lam of precision: act = argmax lam I - cost, lam grows by 1/X^2 a turn. No draws, no threshold.
# Rule 'plan': least (u-c)^2 + V_{n-1}(1/p after the write, c), p the true doubt with the pay error unknown.
import numpy as np,sys
from scipy.special import digamma
N,B,seed,s0=int(sys.argv[1]),int(sys.argv[2]),int(sys.argv[3]),float(sys.argv[4]);kinds=sys.argv[5].split(',')
def v(u):x=np.clip((abs(u)-.05)/.05,0,1);return 1+x*x*(3-2*x)
A=np.unique(np.r_[np.linspace(-1,1,81),np.linspace(-.1,.1,41)]);C=np.linspace(0,1,11);S=300
XT=np.geomspace(1/s0**2,3000,S)
def table():
    k=(A-C[:,None])**2;I=k/v(A);X=np.tile(XT,(len(C),1));lam=np.zeros_like(X);V=np.zeros_like(X);out=np.zeros((N+1,len(C),S,3),np.float32);out[0,...,0]=X
    for n in range(1,N+1):
        a=(lam[...,None]*I[:,None]-k[:,None]).argmax(-1);i=np.take_along_axis(I,a,1);kk=np.take_along_axis(k,a,1)
        X=X-i;X=np.where(X<3,np.nan,X);V=V+kk+1/X;lam=np.where(np.isnan(X),0,lam+1/X**2);out[n,...,0]=X;out[n,...,1]=V;out[n,...,2]=lam
    return out
def look(row,ci,x):                                           # row: C,S,3 ; ci: lives ; x: lives,K. Paths that left the range are dropped; outside the kept ones follow the marginal worth.
    r=np.zeros_like(x)
    for c in np.unique(ci):
        s=ci==c;e=row[c][~np.isnan(row[c,:,0])];e=e[np.argsort(e[:,0])];X,V,l=e.T;y=x[s];z=np.interp(y,X,V)
        r[s]=np.where(y<X[0],V[0]+l[0]*(X[0]-y),np.where(y>X[-1],V[-1]*X[-1]/y,z))
    return r
if 'plan' in kinds:
    T=table();g=np.random.default_rng(0);ci=np.rint(np.minimum(abs(s0*g.normal(size=20000)),1)*10).astype(int);w=np.bincount(ci,minlength=11)/20000
    f=np.array([look(T[N],np.array([c]),np.array([[1/s0**2]]))[0,0] for c in range(11)]);e=[np.nanmin(T[N,c,:,0]) for c in range(11)];print('least precision kept by place',np.round(e,1));print('N %d plan worth with the pay error known and the guess still: %.2f = %.3f sqrt N; by place %s'%(N,f@w,f@w/N**.5,np.round(f,0)),flush=True)
def run(kind):
    g=np.random.default_rng(seed);th=s0*g.normal(size=B);b=g.normal(size=B);a,k,q=np.full(B,1/s0**2),np.zeros(B),np.ones(B);h1=np.zeros(B);h2=np.zeros(B);L=np.zeros(B);calm=np.zeros(B)
    U=np.tile(A,(B,1));U=np.concatenate([U,np.zeros((B,1))],1)
    for t in range(1,N+1):
        n=N-t;m=(q*h1-k*h2)/(a*q-k*k);c=np.clip(m,-1,1);U[:,-1]=c
        if n==0:u=c
        else:
            vu=v(U);a1,k1,q1=a[:,None]+U*U/vu,k[:,None]+U/vu,q[:,None]+1/vu;D=a1*q1-k1*k1;p=q1/D;cost=(U-m[:,None])**2-((c-m)**2)[:,None]
            if kind=='plan':rest=look(T[n],np.rint(abs(c)*10).astype(int),1/p)
            else:
                rest=n*p
                if kind=='on':
                    cc=c[:,None];G=(q1*cc*cc-2*k1*cc+a1)/D;R=(q1*cc-k1)/D;r=v(cc)/G;rest=rest-R*R*(n/G-r/G*(digamma(n+r)-digamma(r)))
            u=U[np.arange(B),(cost+rest).argmin(1)]
        o=np.clip(th,-1,1);L+=(u-th)**2-(o-th)**2;calm+=(abs(u)<.06)&(abs(u-c)>.02);vv=v(u);y=u*th+b+np.sqrt(vv)*g.normal(size=B);a=a+u*u/vv;k=k+u/vv;q=q+1/vv;h1=h1+u*y/vv;h2=h2+y/vv
    np.save('/var/tmp/oab/leak/bl_L_%d_%d_%s.npy'%(N,seed,kind),L)
    print('N %d seed %d prior %g %-4s | loss %.2f +- %.2f = %.3f sqrt N | calm looks %.0f'%(N,seed,s0,kind,L.mean(),L.std()/B**.5,L.mean()/N**.5,calm.mean()),flush=True)
for k in kinds:run(k)

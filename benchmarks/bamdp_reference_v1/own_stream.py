"""One real life, K saved versions (fixed rules), one estimate v_j of the pay per episode for each, the largest is followed. Own evidence moves the estimate of the version followed;
the others are changed by `drift`. Pay is a coin with chance mu_j. All sums are means over lives, in episodes of pay."""
import numpy as np, sys
def life(K,N,learn,drift,z=0.,start=1.,L=400,seed=0,gap=.2,top=.7):
    rng=np.random.default_rng(seed);mu=np.full(K,top-gap);mu[0]=top;r_=np.arange(L)
    n=np.zeros((L,K));s=np.zeros((L,K));raw=np.full((L,K),float(start));off=np.zeros((L,K))
    lg=np.log(N);out=dict(regret=0.,cert=0.,own=0.,low=0.,over=0.,signed=0.)
    def claim(): return np.clip(raw+off,-9,9)
    v=claim();v0=v.max(1).copy()
    for t in range(N):
        left=N-t
        p=np.argmax(v+1e-9*rng.random((L,K)),1);x=(rng.random(L)<mu[p]).astype(float);vp=v[r_,p]
        out['regret']+=top-mu[p];out['over']+=vp-mu[p];out['low']+=np.maximum(top-vp,0);out['signed']+=(top-v[:,0])+(vp-mu[p]);out['cert']-=x
        n[r_,p]+=1;s[r_,p]+=x;old=raw[r_,p]
        if learn=='ucb': raw[r_,p]=np.minimum(1,s[r_,p]/n[r_,p]+np.sqrt(lg/(2*n[r_,p])))
        elif learn=='mean': raw[r_,p]=(start*1+s[r_,p])/(1+n[r_,p])
        elif learn=='step': raw[r_,p]=old+.05*(x-old)
        d=raw[r_,p]-old
        o=np.ones((L,K),bool);o[r_,p]=False
        off[r_,p]=0 if drift!='common' else off[r_,p]      # evidence corrects the one followed
        if drift=='fade0': tgt=0.;raw=np.where(o,raw+z*(tgt-raw),raw)
        elif drift=='fade1': raw=np.where(o,raw+z*(1-raw),raw)
        elif drift=='walk': off=np.where(o,off+z*rng.standard_normal((L,K)),off)
        elif drift=='leak': off=np.where(o,off+z*d[:,None],off)
        elif drift=='common': off=off+z*rng.standard_normal((L,1))
        w=claim();out['own']+=left*vp-x-(left-1)*w[r_,p];v=w
    out={k:np.mean(a) for k,a in out.items()};out['cert']+=np.mean(N*v0);out['settled']=np.mean(p==0)
    return out
def show(tag,o): print(f"{tag:46s} regret {o['regret']:8.1f} | promised-earned {o['cert']:8.1f} | own drops {o['own']:9.0f} | signed {o['signed']:8.1f} | low+ {o['low']:7.1f} over {o['over']:7.1f} | ends on best {o['settled']:.2f}",flush=True)
print('--- start and rule of learning, others held')
for N in (300,3000,30000):
    L=400 if N<30000 else 100
    for learn,start in (('ucb',1.),('mean',1.),('mean',.6),('mean',.3),('step',1.),('step',.6)):
        show(f'N={N} K=10 {learn} start {start}',life(10,N,learn,'hold',start=start,L=L))
print('--- price of a high start: K')
for K in (2,5,10,20,40): show(f'N=3000 K={K} ucb',life(K,3000,'ucb','hold'))
print('--- what happens to the others')
for d,zs in (('fade0',(1e-4,1e-3,1e-2)),('fade1',(1e-4,1e-3,1e-2)),('walk',(1e-4,1e-3,1e-2)),('leak',(.03,.1,.3,1.)),('common',(1e-3,1e-2))):
    for z in zs:
        for N in (3000,30000): show(f'N={N} K=10 ucb {d} {z}',life(10,N,'ucb',d,z,L=400 if N<30000 else 100))
print('--- noise free: price of a high start is one episode for each version')
# exact checks on small cases
rng=np.random.default_rng(5);bad=0;tight=9
def price(K,N,q,c,g):
    # q(H) chances; world 0: version 0 pays best, others c less; world i: version i pays g more than version 0. L0, Li by enumeration; the stream is the same until i is tried
    def rec(n,H,i):       # expected loss in world i (0..K-1)
        if n==0: return 0.
        a=q(H,i);tot=0
        for j in range(K):
            pay=(0 if j==0 else -c) if j!=i or i==0 else g
            best=0 if i==0 else g
            tot+=a[j]*(best-pay+rec(n-1,H+((j,pay),),i))
        return tot
    return rec(N,(),0),[rec(N,(),i) for i in range(1,K)]
for _ in range(300):
    K=int(rng.integers(2,5));N=int(rng.integers(1,5));c,g=rng.random(2)+.05;tab={}
    a0=rng.dirichlet(np.full(K,.3))
    def q(H,i):
        if H not in tab: tab[H]=rng.dirichlet(np.full(K,.3))
        return tab[H]
    l0,li=price(K,N,q,c,g);rhs=c*sum(1-l/(g*N) for l in li);bad+=l0<rhs-1e-9;tight=min(tight,(l0-rhs)/(c*(K-1)))
print('price bound violated',bad,'of 300; smallest slack over c(K-1)',round(tight,4))
# ledger on random finite processes: memory = history, outcomes 2, rules read the whole history
bad=0;worst=0
for _ in range(300):
    K=int(rng.integers(1,4));N=int(rng.integers(1,6));A=2;P={};R={};act={};E={}
    ch=lambda H,a:P.setdefault((H,a),rng.random());pay=lambda H,a,o:R.setdefault((H,a,o),rng.random())
    pol=lambda j,H:act.setdefault((j,H),int(rng.integers(A)))
    def J(j,n,H):
        if n==0: return 0.
        a=pol(j,H);c=ch(H,a);return sum(w*(pay(H,a,o)+J(j,n-1,H+((a,o),))) for o,w in ((0,1-c),(1,c)))
    est=lambda j,n,H:0. if n==0 else E.setdefault((j,n,H),rng.normal()*n)
    tot=[0.,0.,0.]
    def go(n,H,w):
        if n==0: return
        p=max(range(K),key=lambda j:est(j,n,H));a=pol(p,H);c=ch(H,a)
        for o,q in ((0,1-c),(1,c)):
            H2=H+((a,o),);r=pay(H,a,o);tot[0]+=w*q*r;tot[1]+=w*q*(est(p,n,H)-r-est(p,n-1,H2))
            tot[2]+=w*q*sum(est(j,n-1,H2)-J(j,n-1,H2)-est(j,n,H)+J(j,n,H) for j in range(K) if j!=p);go(n-1,H2,w*q)
    go(N,(),1.);ex=sum(est(j,N,())-J(j,N,()) for j in range(K))
    for i in range(K): bad+=tot[0]<est(i,N,())-tot[1]-1e-9
    worst=max(worst,abs(tot[1]-ex-tot[2]))
print('stream bound violated',bad,'; own drops = sum of start excess + rises of the others: largest error',worst)

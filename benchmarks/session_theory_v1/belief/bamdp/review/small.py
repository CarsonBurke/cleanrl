import numpy as np, math, functools
# 1. two worlds, safe/probe then bet: best agent that never probes, exact
def two(n):
    e=1/(4*n)
    @functools.lru_cache(None)
    def V(k,h): # h = (evidence for world 1) net wins; posterior odds ((1/2+e)/(1/2-e))^h
        if k==0: return 0.
        o=((.5+e)/(.5-e))**h;p=o/(1+o);b=max(p,1-p);w=b*(.5+e)+(1-b)*(.5-e);s=1 if p>=.5 else -1
        return (1-b)*2*e+w*V(k-1,h+s)+(1-w)*V(k-1,h-s)
    return V(n,0),2*e
for n in (1,4,16,64,256): a,b=two(n);print("no_probe n",n,"best non-prober",round(a,5),"prober",b,"ratio",round(a/b,3),"claimed >=",n/4)
# 2. shares_need_card: exact loss of equal shares, one episode
for K,d in ((1,.5),(3,.1),(50,.01),(50,1e-4)):
    L=(K+1)/(1/d+K/(1-d));print("shares K",K,"delta",d,"ratio",L/d,"bound (K+1)/(1+Kd/(1-d))",(K+1)/(1+K*d/(1-d)))
# 3. one feature, Gaussian weight, behaviours x: level rule vs Bayes optimum, tries, grid DP
gx,gw=np.polynomial.hermite_e.hermegauss(21);gw/=gw.sum()
def feat(X,s0,N,v=1.):
    X=np.array(X);hi,lo=X.max(),X.min();L=math.ceil(math.log2(N)) if N>1 else 0
    g=np.concatenate([-np.geomspace(1e-3,60,400)[::-1],[0],np.geomspace(1e-3,60,400)])
    def l(m,var): # E[max(hi W,lo W)] - x m
        s=np.sqrt(var);z=m/s;pdf=np.exp(-z*z/2)/math.sqrt(2*math.pi);cdf=.5*(1+np.vectorize(math.erf)(z/math.sqrt(2)))
        pos=m*cdf+s*pdf;return np.maximum(np.stack([hi*pos+lo*(m-pos)-x*m for x in X]),0)
    @functools.lru_cache(None)
    def V(n,prec,opt):
        if n==0: return np.zeros_like(g)
        P=1/s0+prec/v;var=1/P;c=l(g,var);nx=[]
        for x in X:
            nv=1/(P+x*x/v);sd=math.sqrt(max(var-nv,0));W=V(n-1,prec+x*x,opt);nx.append(sum(w*np.interp(g+sd*q,g,W) for q,w in zip(gx,gw)))
        t=c+np.array(nx)
        if opt: return t.min(0)
        low=c.min(0);p=np.array([2.**-i for i in range(L+1)]);p/=p.sum();out=0
        for i in range(L+1):
            ins=c<=2**i*low*(1+1e-12);k=np.argmax(np.where(ins,np.abs(X)[:,None],-1),0);out=out+p[i]*t[k,np.arange(len(g))]
        return out
    a,b=V(N,0.,False),V(N,0.,True);m=np.abs(g)<4*math.sqrt(s0);r=a[m]/b[m];k=r.argmax();return r[k],g[m][k],b[m][k],4*(L+1)
for X in ([1,-1],[1,-1,.1,0],[1,.99,0]):
    for s0 in (.01,1,100):
        for N in (1,4,12): print("feature d=1 X",X,"prior var",s0,"N",N,"max ratio %.3f at mean %.3g (opt %.3g) bound %d"%feat(X,s0,N))

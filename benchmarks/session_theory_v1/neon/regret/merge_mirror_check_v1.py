"""Exact sums (Gauss-Hermite) for Astra's body: reset m=c, two silent uses m <- g(A m), one report with logit g(m).
What merging mirror beliefs about A costs, with the Gaussian belief made Gaussian after every step or only after the report,
and what splitting the centred birth belief into its two halves saves. One weight, known reset and readout."""
import numpy as np
from math import pi
from scipy.special import erf
g=lambda x:erf(np.sqrt(pi)/2*x); sg=lambda x:1/(1+np.exp(-x))
x,w=np.polynomial.hermite_e.hermegauss(80); w=w/w.sum()
X,Y=np.meshgrid(x,x,indexing='ij'); WW=np.outer(w,w)
def cyc(mu,P,y=None,c=1.):              # belief on A = N(mu,P): reset m=c, two silent uses with projection, then g(m) read
    A=mu+np.sqrt(P)*x; m=g(A*c); M=w@m; V=w@(m-M)**2; C=w@((A-mu)*m)
    a=mu+np.sqrt(P)*X; mm=M+C/P*(a-mu)+np.sqrt(max(V-C*C/P,0))*Y; m2=g(a*mm); M2=(WW*m2).sum(); V2=(WW*(m2-M2)**2).sum(); C2=(WW*(a-mu)*m2).sum()
    a=mu+np.sqrt(P)*X; q=M2+C2/P*(a-mu)+np.sqrt(max(V2-C2*C2/P,0))*Y; p=sg(g(q)); pr=(WW*p).sum()
    if y is None: return pr,C2
    l=WW*(p if y else 1-p); l/=l.sum(); mu2=(l*a).sum(); return pr,mu2,(l*(a-mu2)**2).sum()
kl=lambda p,q:(p*np.log(p/q)+(1-p)*np.log((1-p)/(1-q)))/np.log(2)
v=1e-4
for a in (.3,.6,1.,2.):
    p,_=cyc(a,v); pm,_=cyc(-a,v); q,C=cyc(0,a*a+v); t=sg(g(g(a*g(a))))
    print(f'a={a}: +{p:.5f} -{pm:.5f} fixed A=a {t:.5f} | merged {q:.5f}, cov(A,m2)={C:.1e} | bits lost per 1000 cycles {1000*kl(p,q):.3f}')
a=1.; rng=np.random.default_rng(1)
for n in (2000,20000):
    mu,P=0.,a*a+v; mc,Pc=a,v; lm=lc=0; p0=cyc(a,v)[0]
    for i in range(n):
        y=rng.random()<cyc(mc,Pc)[0]; pr,mu,P=cyc(mu,P,y); pc,mc,Pc=cyc(mc,Pc,y); lm-=np.log2(pr if y else 1-pr); lc-=np.log2(pc if y else 1-pc)
    print(f'a=1, {n} cycles under the component: merged loses {lm-lc:.1f} bits; merged belief on A ends N({mu:.3f},{P:.3f}), component N({mc:.3f},{Pc:.1e})')
def dfr(mu,P,y=None):                  # both silent uses carried exactly at the points; Gaussian again only after the report
    A=mu+np.sqrt(P)*x; p=sg(g(g(A*g(A)))); pr=w@p
    if y is None: return pr
    l=w*(p if y else 1-p); l/=l.sum(); m=l@A; return pr,m,l@(A-m)**2
def lock(P): return cyc(0,P)[0]
print('two centred beliefs, forecast by variance:',{P:round(lock(P),5) for P in (.05,.1,.15,.2,.3)})
s=.1; p1,p2,pm=lock(s),lock(3*s),lock(2*s); print(f's=.1: children {p1:.5f} {p2:.5f} merged {pm:.5f} | bits per 1000 cycles, truth = first child {1000*kl(p1,pm):.4f}, second {1000*kl(p2,pm):.4f}')
n=20000
for a,life in ((1.,1),(1.,2),(.6,1),(2.,1)):
    rng=np.random.default_rng(life); p=sg(g(g(a*g(a)))); ys=rng.random(n)<p; mu,P=0.,1.; m2,P2=0.,1.; l1=l2=l0=0.
    for i,y in enumerate(ys):
        y=int(y); q,m2,P2=dfr(m2,P2,y); l2-=np.log2(q if y else 1-q); l0-=np.log2(p if y else 1-p)
    q=lock(1.); k=ys.sum(); l1=-(k*np.log2(q)+(n-k)*np.log2(1-q))
    print(f'true A={a} life {life}: after {n} cycles, bits over the truth: projected every step {l1-l0:.1f}, carried to the report {l2-l0:.1f}; its belief N({m2:.3f},{P2:.4f})')
n=20000; e=np.sqrt(2/pi); v=1-2/pi
for a in (.6,1.,2.):
  for life in (1,2):
    rng=np.random.default_rng(life); p=sg(g(g(a*g(a)))); ys=(rng.random(n)<p).astype(int); r={}
    for nm,f in (('projected',lambda m,P,y:cyc(m,P,y)),('carried',dfr)):      # both halves are mirror images here, so one stands for both
        m,P=e,v; b=0.
        for y in ys: q,m,P=f(m,P,y); b-=np.log2((q if y else 1-q)/(p if y else 1-p))
        r[nm]=(b,m,P)
    print(f'true A={a} life {life}: split at birth, bits over the truth after {n}:', '; '.join(f'{k} {b:.1f} (N({m:.3f},{P:.1e}))' for k,(b,m,P) in r.items()))

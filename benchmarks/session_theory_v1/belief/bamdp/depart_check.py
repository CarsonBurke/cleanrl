import numpy as np
from functools import lru_cache
r=np.random.default_rng(2); rho=np.linspace(-1,1,21); G=np.linspace(0,1,20001); err=vd=0; mono=True; strict=1; lim=0
for t in range(60):
    w0=r.dirichlet(np.ones(21)*r.choice([.05,.3,2])) if t else np.eye(21)[0]/2+np.eye(21)[20]/2
    H=8
    def post(p,q):
        w=w0*((1+rho)/2)**p*((1-rho)/2)**q; s=w.sum(); return w/s if s>0 else None
    @lru_cache(None)
    def V(h,p,q):                       # brute force over act size and sign, value-to-go, no formula
        if h==0: return 0.,0.
        w=post(p,q); m=w@rho; P=(1+m)/2
        a=V(h-1,p+1,q)[0] if P>1e-12 else 0.; b=V(h-1,p,q+1)[0] if P<1-1e-12 else 0.
        J=2*abs(m)*G-G**2+G*(P*a+(1-P)*b)+(1-G)*V(h-1,p,q)[0]; i=J.argmax(); return J[i],G[i]
    @lru_cache(None)
    def R(h,p,q):
        w=post(p,q); m=w@rho; P=(1+m)/2
        if h==1: return abs(m)
        a=R(h-1,p+1,q) if P>1e-12 else 0.; b=R(h-1,p,q+1) if P<1-1e-12 else 0.
        x=R(h-1,p,q); return x+(P*a*a+(1-P)*b*b-x*x)/2
    rs=[R(h,0,0) for h in range(1,H+1)]; al=np.sqrt(w0@rho**2)
    for h in range(1,H+1):
        v,g=V(h,0,0); err=max(err,abs(g-rs[h-1])); vd=max(vd,abs(v-V(h-1,0,0)[0]-rs[h-1]**2))
    mono&=all(np.diff(rs)>-1e-12) and rs[-1]<=al+1e-12
    if w0@rho**2-(w0@rho)**2>1e-6: strict=min(strict,rs[1]-rs[0])
    if t==0: print("rho=+-1: act sizes by places left",np.round(rs[:5],5),"formula",[1-2.**(1-2**(h-1)) for h in range(1,6)])
    if t in(1,2,3): print("prior mean %.2f, limit %.3f, sizes"%(w0@rho,al),np.round(rs,3))
print("act size err %.1e (grid 5e-5) value err %.1e monotone and under limit %s smallest departure beyond greedy %.1e"%(err,vd,mono,strict))

import numpy as np
from collections import defaultdict
from functools import lru_cache
r=np.random.default_rng(4); rho=np.linspace(-1,1,21); up,dn=(1+rho)/2,(1-rho)/2
def solve(w0,rho,H,z=1.,erase=False):
    up,dn=(1+rho)/2,(1-rho)/2
    def mom(p,q):
        w=w0*up**p*dn**q; s=w.sum(); w=w/s; return w@rho,w@rho**2
    @lru_cache(None)
    def R(h,p,q):
        m,_=mom(p,q); P=(1+m)/2
        if h==1: return abs(m)
        x=R(h-1,p,q); a=R(h-1,p+1,q) if P>1e-12 else 0.; b=R(h-1,p,q+1) if P<1-1e-12 else 0.
        return (1-z)*abs(m)+z*(x+(P*a*a+(1-P)*b*b-x*x)/2)
    @lru_cache(None)
    def V(h,p,q):
        if h==0: return 0.
        m,_=mom(p,q); P=(1+m)/2; x=V(h-1,p,q); a=V(h-1,p+1,q) if P>1e-12 else 0.; b=V(h-1,p,q+1) if P<1-1e-12 else 0.
        d=z*(P*a+(1-P)*b-x); g=np.clip(abs(m)+d/2,0,1); return 2*abs(m)*g-g*g+g*d+z*x+(1-z)*V(h-1,0,0)
    @lru_cache(None)
    def act(h,p,q):
        m,_=mom(p,q); P=(1+m)/2
        a=V(h-1,p+1,q) if P>1e-12 else 0.; b=V(h-1,p,q+1) if P<1-1e-12 else 0.
        G=np.linspace(0,1,20001); return G[(2*abs(m)*G-G*G+G*z*(P*a+(1-P)*b-V(h-1,p,q))).argmax()]
    return R,V,mom,act
s=np.sqrt(.5); print("r3, same two moments:",solve(np.array([.5,.5]),np.array([s,-s]),3)[0](3,0,0),19/72,"|",solve(np.array([1/3,2/3]),np.array([1,-.5]),3)[0](3,0,0),335/1152)
e=0
for t in range(40):
    w0=r.dirichlet(np.ones(21)*r.choice([.05,.3,2])); z=r.uniform(); R,V,mom,act=solve(w0,rho,6,z)
    for h in range(1,7):
        for p,q in((0,0),(1,0),(1,2)): e=max(e,abs(R(h,p,q)-act(h,p,q)))
print("announced erasure: act size formula against brute force %.1e (grid 5e-5)"%e)
def life(w0,T,cap,rule):  # rule(mh,ah,h,p,q)->u ; cap None = exact. returns loss to told rho, memory error, excess terms
    R,V,mom,_=solve(w0,rho,T); st={(0,0,0):1.}; loss=err=ex=0  # value: mass without the likelihood
    for t in range(T):
        h=T-t; tot=defaultdict(float); m1=defaultdict(float); m2=defaultdict(float)
        for (p,q,c),k in st.items():
            w=k*w0*up**p*dn**q; tot[c]+=w.sum(); m1[c]+=w@rho; m2[c]+=w@rho**2
        new=defaultdict(float)
        for (p,q,c),k in st.items():
            pr=k*(w0*up**p*dn**q).sum(); m,a2=mom(p,q); mh=m1[c]/tot[c]; ah=np.sqrt(m2[c]/tot[c]); u=rule(mh,ah,h,p,q); g=min(abs(u),1.)
            loss+=pr*(a2-2*u*m+u*u); err+=pr*((m-mh)**2+(np.sqrt(a2)-ah)**2); x=R(h,p,q); ex+=pr*((g-x)**2+(4*g*abs(m) if u*m<0 else 0))
            new[p,q,c]+=k*(1-g)
            for dp,dq,dc in((1,0,1),(0,1,-1)):
                n=c+dc if cap is None else int(np.clip(c+dc,-cap,cap)); new[p+dp,q+dq,n if cap is not None else (p+dp)*100+q+dq]+=k*g
        st={i:v for i,v in new.items() if v>1e-15}
    full=T*(w0@rho**2)-V(T,0,0); return loss,full,err,ex
rms=lambda mh,ah,h,p,q:(1 if mh>=0 else -1)*ah
w1=w2=0; e=0; best=[]
for t in range(60):
    w0=r.dirichlet(np.ones(21)*r.choice([.03,.1,.3,2])); T=int(r.choice([2,5,12]))
    l,f,_,x=life(w0,T,None,rms); w1=max(w1,l/f); e=max(e,abs(l-f-x))
    for cap in(1,2,4):
        l,f,er,x=life(w0,T,cap,rms); w2=max(w2,l/(2*f+2*er)); e=max(e,abs(l-f-x)); best.append((l/f))
print("excess identity err %.1e | exact memory, two-number rule: worst loss / best %.3f (claimed <=2) | small memory: worst loss / bound %.3f (claimed <=1); its loss / best: median %.2f worst %.2f"%(e,w1,w2,np.median(best),max(best)))

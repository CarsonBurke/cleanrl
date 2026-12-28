import numpy as np,math
exec(open(__file__.replace("root_write","act_write")).read().split("N=15000")[0]);N=15000
def G(a,qk):
    D=P(a+qk)-a;return D,np.sign(D)*np.sqrt(np.maximum(2*qk*D-D*D,0))
w=9.;rel=9.
for _ in range(N):
    H,K,q,f,s=case(int(g.integers(1,6)));n=np.where(abs(s)==1,q(s),0);vs=s+n/K
    v=g.normal(size=len(s))*g.choice([.5,2,20]);a=P(v);m=f(s)-f(a);_,G_=G(a,q(a)/K)
    x=((v-vs)**2).sum()-((v+G_-vs)**2).sum()-2*m/K;w=min(w,x)
    if m>1e-9:rel=min(rel,x*K/m+2)
print("random boxes: least drop - 2m/K %.1e, least drop/(m/K) %.3f"%(w,rel))
def step(kind,a,v,qh):
    D=[max(-1,min(1,x+y))-x for x,y in zip(a,qh)]
    if kind=="act":return D
    if kind=="raw":return [x+y-z for x,y,z in zip(a,qh,v)]
    return [math.copysign(math.sqrt(max(2*y*d-d*d,0)),d) if d else 0. for y,d in zip(qh,D)]
def rot(T,kind,marks,sd=0):
    e=np.random.default_rng(3).normal(size=(T,2))*sd;z=[0.,0.];L=0;out=[]
    for t in range(T):
        th=math.log(t+1);c,s=math.cos(th),math.sin(th);v=(c*z[0]-s*z[1],s*z[0]+c*z[1]);a=[max(-1,min(1,x)) for x in v]
        L+=sum((1-x)*(2-(1+x)/2) for x in a);D=step(kind,a,v,[2-x+e[t,i] for i,x in enumerate(a)])
        z=[z[0]+c*D[0]+s*D[1],z[1]-s*D[0]+c*D[1]]
        if t+1 in marks:out.append(round(L,2))
    return out
def alt(T,kind,sd):
    e=np.random.default_rng(5).normal(size=T)*sd;z=0.;L=[]
    for t in range(T):
        J=1. if t%2==0 else .5;v=J*z;a=max(-1.,min(1.,v));q=1.5-a;L.append((1-a)*(1.5-(1+a)/2));z+=J*step(kind,[a],[v],[q+e[t]])[0]
    return round(sum(L[:T//2]),2),round(sum(L[T//2:]),2)
M=(10**2,10**3,10**4,10**5,3*10**5)
for sd in(0,.3,1.):
    for k in("raw","act","root"):print("noise",sd,k,"rotation",rot(M[-1] if not sd else 10**4,k,M,sd),"| shared 1,1/2 halves of 20,000:",alt(20000,k,sd))

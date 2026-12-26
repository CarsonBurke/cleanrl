from math import *
from statistics import NormalDist
Phi,inv=NormalDist().cdf,NormalDist().inv_cdf
def bis(f,lo,hi):
    for _ in range(200):
        m=(lo+hi)/2
        if f(m): hi=m
        else: lo=m
    return hi
def cap(P,N,t): return sum(min(1,P*((i+1)//t)) for i in range(N))/N
def iid(P,N,t): return sum(1-(1-P)**((i+1)//t) for i in range(N))/N
print("needed P: N tau phi | needed | capped bound (few_draws_cap) = one good among K | independent wants")
for N,t in((250,5),(500,5),(500,10),(500,15),(750,5),(750,15),(1000,5),(1000,10),(1000,15)):
    print(N,t,"m=%.0f"%(N/t)," ".join("%.2f: %.4f %.4f %.4f;"%(f,2*f*t/(N+1),bis(lambda p:cap(p,N,t)>=f,0,1),bis(lambda p:iid(p,N,t)>=f,0,1)) for f in(.1,.25,.5,.75,.9)))
print("soon at 1.6/50:",1-(1-(1-1.6/50)**50)/1.6, "1/beta bound share", 1-1/1.6)
def wait(s,p,tau,N):
    W=[0]*(N+1)
    S=[s(j) for j in range(N+3)]
    for n in range(N):
        W[n+1]=sum(S[j+1] for j in range(n+1))+sum((S[j+1]-S[j+2])*((1-p) if tau<=j+1 else 1)*W[n-j] for j in range(n))
    return W[N]
print("wait N=750: exact share lost / bound")
for tau in(5,10,15):
  for p in(.02,.05,.1):
    N=750; a,b=5,15
    fr=lambda j:1/max(j,1); rg=lambda j:1 if j<=a else (a/j if j<=b else 0); cu=lambda j:1. if j<=tau else 0; mx=lambda j:1. if j<=b else 0
    print(tau,p,"cut %.2f/%.2f free %.2f/%.2f range %.2f/%.2f hold15 %.2f"%(wait(cu,p,tau,N)/N,tau/p/N,wait(fr,p,tau,N)/N,(1+log(N))*tau/p/N,wait(rg,p,tau,N)/N,(1+log(b/a))*tau/p/N,wait(mx,p,tau,N)/N))
print("tau uniform 5..15: sup F(n)/n =",max(min(1,(n-4)/11)/n for n in range(5,30)))
print("one_life at N=50, pay in [0,1], K=1/2 after centring, claims error-free or not; share = bound/N, best gamma, eta")
for n in(2,3,5,10,20):
  for s in(.5,.25,.1,0.):
    best=9e9
    for gi in range(1,1000):
        g=gi/1000; D=(1-g)*n+g; cond=g/D
        J=log(n); eu=sqrt(J/(50*D))/s if s else 9e9
        e=min(cond,eu); v=(J/e+e*D*50*s*s)/50+g*(1-1/n)
        if v<best: best=v;bg=g;bind=cond<eu
    # rate theorem hypotheses: smallest gamma
    print(n,s,"%.2f gamma %.2f cond binds %s"%(best,bg,bind), "smallest gamma for one_life_rate", next((g/1000 for g in range(1,1001) if s and sqrt(log(n)/(50*((1-g/1000)*n+g/1000)))/s*((1-g/1000)*n+g/1000)<=g/1000),None))
print("Gaussian tilt, mean shift sqrt(2J): rho for 2%")
for p0 in(.01,.001,.0001):
    a=inv(1-p0); print(p0,["%.3f"%((a-inv(.98))/sqrt(2*J)) for J in(4,8,16)],"at -.3:",["%.1e"%Phi(-(a+.3*sqrt(2*J))) for J in(4,8,16)])
print("insured, chance in 50 trials:",[(p0,g,round(1-(1-g*p0)**50,4),1/(g*p0)) for p0 in(.01,.001,.0001) for g in(.1,.3)])
def kl(q,p): return (q*log(q/p) if q else 0)+((1-q)*log((1-q)/(1-p)) if q<1 else 0)
def top(p,C): return 1 if kl(1,p)<=C else bis(lambda q:kl(q,p)>=C,p,1-1e-15)
print("leak: top chance for p, C:",[(p,C,round(top(p,C),3)) for p in(.02,.25,.5) for C in(.01,.1,.5,1,2)])
print("few_nats bound, p=.02:",[(C,round((C+1)/log(50),3),round(top(.02,C),3)) for C in(0,.1,.5,1,2,3,3.9)])
print("one_life_small: largest surprise e, loss share of the range at N=50")
for n in(2,5,10,20):
    out=[]
    for e0 in(1,.5,.3,.1,.03):
        b=9e9
        for gi in range(1,1000):
            g=gi/1000; D=(1-g)*n+g; e=min(g/(D*e0),sqrt(log(n)/(50*D))/(e0/2)); b=min(b,(log(n)/e+e*D*50*(e0/2)**2)/50+g*(1-1/n))
        out.append((e0,round(b,2)))
    print(n,out)
print("graded trials, K=1023 in order, tau=10, N=500: share", 1-sum(d*2**(d-1) for d in range(1,11))/1023/50+1/500, "needed would ask P >=", 2*.82*10/501, "has", 1/1023)

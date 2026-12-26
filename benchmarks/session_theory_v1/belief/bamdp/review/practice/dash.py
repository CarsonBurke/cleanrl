# plans_rate for wants that stay as they are: measured sum of broken promises, largest one, and the terms of the theorem
import math, random
def run(th,N,v,rng,ell=1.):
    K=len(th); n=[0]*K; s=[0.]*K; E=sum(x*x for x in th); room=K*math.log((K+N/v)/K); beta=math.sqrt(E+room+2*math.log(N))
    c=max(th); hope=lambda a:s[a]/(n[a]+v)+beta*math.sqrt(v/(v+n[a]))
    a=max(range(K),key=hope); U=hope(a); tau=0; base=0.; ld=0.; D=0; S=0.; got=0.
    for t in range(N):
        got+=th[a]; y=th[a]+rng.gauss(0,math.sqrt(v)); ld+=math.log((v+n[a]+1)/(v+n[a])); n[a]+=1; s[a]+=y
        if ld-base>=ell:
            d=min((t+1-tau)*c,(N-t-1)*(U-c)); S+=max(d,0); D=max(D,d); base=ld; tau=t+1; a=max(range(K),key=hope); U=hope(a)
    X=1; L=2*beta*math.sqrt(N*math.exp(ell)*(v+X)*room)
    return got/(c*N),S/(c*N),D,L/(c*N),room/ell*D/(c*N)
rng=random.Random(1)
print("K v N | ours/best | sum of broken promises/best | largest D | learning term/best | room/ell*D /best")
for th in ([.9,.5],[.9]+[.5]*9):
  for v in (.01,1.):
    for N in (100,1000,10**4,10**5,10**6):
        r=run(th,N,v,rng); print(len(th),v,N,"| %.2f | %.3f | %.0f | %.2f | %.2f"%r,flush=True)

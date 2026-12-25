import random, math
random.seed(3)
def life(N,al,u,lo,hi,resp,search,due=lambda t:True,agent=None):
    """agent None: practise iff due and debt+level<=al*hand*(left after)."""
    k=0;H=[];D=0.;got=0.;V=0.;log=[]
    for t in range(N):
        lev=max(hi[k],V); hand=V if hi[k]<=V else lo[k]
        p = (due(t) and D+lev<=al*hand*(N-t-1)) if agent is None else agent(t,H)
        if p:
            i=search(H); a=resp(t,H,i); D+=max(0,lev-a); got+=a; H.append((i,a)); V=max(V,a)
        elif hi[k]<=V: got+=V
        else: got+=u[k];k+=1
        log.append((p,V))
    return got,D,len(H),log
def least(K): return lambda H:min(range(K),key=lambda j:sum(h[0]==j for h in H))
# (a),(b) for random worlds and random growing (concave) earners
bad=0; w1=w2=9
for _ in range(20000):
    N=random.randint(1,40);K=random.randint(1,4);al=random.choice([.1,.3,1,3])*random.random()
    if random.random()<.4: u=[1.]*(N+3); lo=u;hi=u
    else:
        inc=sorted([random.random()**3 for _ in range(N+3)],reverse=True);x=random.random();v=[]
        for d in inc: v.append(x);x+=d
        u=v[2:]+[v[-1]]*2; lo=[v[k+1] for k in range(N+1)]; hi=[v[k+1]+N*(v[k+1]-v[k]) for k in range(N+1)]
        for k in range(N):
            for j in range(k,N): assert lo[k]-1e-9<=u[j]<=hi[k]+1e-9
    c={}
    def resp(t,H,i): return c.setdefault((t,tuple(h[0] for h in H),i),random.choice([0,0,0,random.random(),random.random()*5*u[0]]))
    got,D,n,log=life(N,al,u,lo,hi,resp,least(K),due=random.choice([lambda t:True,lambda t:t%3==0]))
    U=sum(u[:N]); assert D<=al*got+1e-9
    if U>0: w1=min(w1,(1+al)*got/U); assert (1+al)*got>=U-1e-9
    for T in range(N):
        G=log[T][1]
        if G>=max(hi[:N]) and G>0: r=(1+al)*got/(G*(N-T-1)) if N-T-1 else 9; w2=min(w2,r); assert r>=1-1e-9
print('careful ok; least (1+a)got/U',w1,' least (1+a)got/G(N-T)',w2)
# threshold: constant earner 1, K skills, own change 1, other change d, threshold Z, pay G when level reached and looked at
print('K s Z  N alpha: largest Z found by rule / Z no careful rule finds beyond / ignoring sharing')
for K,s in [(10,0),(10,.1),(10,.5),(10,1),(34,0),(34,.1),(34,.25),(34,1)]:
    N=2000;al=.25;best=0
    for Z in range(1,2000,1):
        ok=True
        for g in (0,K-1):
            def resp(t,H,i,g=g,Z=Z):
                own=sum(h[0]==g for h in H) if i==g else 0
                return 5. if i==g and own+s*(len(H)-own)>=Z else 0.
            # fast round robin
            T=None;n=int(al*N/(1+al)); own=0
            for q in range(n//K+1):
                t=q*K+g
                if t<n and q+s*(t-q)>=Z: T=t;break
            ok&=T is not None
        if not ok: break
        best=Z
    lim=al*N/(1+al)*(1+s*(K-1))/K
    print(K,s,best,round(lim,1),round(al*N/(1+al)/K,1))
# exact rule equals the fast version on small case
for _ in range(300):
    N=random.randint(5,120);K=random.randint(1,5);al=random.random();s=random.random();Z=random.randint(0,20);g=random.randrange(K)
    def resp(t,H,i):
        own=sum(h[0]==g for h in H); return 5. if i==g and own+s*(len(H)-own)>=Z else 0.
    got,D,n,log=life(N,al,[1.]*(N+1),[1.]*(N+1),[1.]*(N+1),resp,least(K))
    q=math.ceil(Z/(1+s*(K-1))-1e-12);T=(q+1)*K
    if T<=al*(N-T): assert (1+al)*got>=5*(N-T)-1e-9
    # lower bound for arbitrary (random) agents obeying (a) in the null world
    seed=random.random(); p=random.random()*al/(1+al)
    def ag(t,H): return random.Random(hash((seed,t))).random()<p
    def se(H): return random.Random(hash((seed,len(H)))).randrange(K)
    o=[1.]*(N+1); got0,_,n0,_=life(N,al,o,o,o,lambda t,H,i:0.,se,agent=ag)
    h=[se([0]*j) for j in range(n0)]; gg=min(range(K),key=lambda j:h.count(j))
    if (1+al)*got0>=N and n0*(1+s*(K-1))<K*Z:
        def r2(t,H,i): own=sum(x[0]==gg for x in H); return 1e3 if i==gg and own+s*(len(H)-own)>=Z else 0.
        assert life(N,al,o,o,o,r2,se,agent=ag)[0]==got0
print('thresholds ok')
# concave earner: share lost by n practice steps
m=9
for _ in range(5000):
    N=random.randint(2,30);inc=sorted([random.random()**4 for _ in range(N)],reverse=True);x=random.random()*random.choice([0,1]);v=[]
    for d in inc: v.append(x);x+=d
    for x_ in range(N+1):
        m=min(m,sum(v[:x_])*N*(N-1)-x_*(x_-1)*sum(v)); 
print('concave slack',m)
# looks: every step of life moves all skills; look every r steps
for _ in range(1500):
    N=random.randint(10,400);K=random.randint(1,4);r=random.randint(1,10);al=random.random();tau=random.randint(0,N);g=random.randrange(K);T=tau+2*r*K
    o=[1.]*(N+1)
    got,D,n,log=life(N,al,o,o,o,lambda t,H,i:5. if i==g and t>=tau else 0.,least(K),due=lambda t:t%r==0)
    if T<=N and T/r+1<=al*(N-T): assert (1+al)*got>=5*(N-T)-1e-9,(N,K,r,al,tau)
print('looks ok')

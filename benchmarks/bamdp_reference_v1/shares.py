import random, itertools, math
random.seed(1)
def comps(N,K):
    if K==1: yield (N,); return
    for a in range(N+1):
        for r in comps(N-a,K-1): yield (a,)+r
# 1. runs/shares: lanes made of runs; switch only when a run ends; pick argmin (S+b)/w
def shares(l,end,b,w,N):
    K=len(l); k=[0]*K; S=[0.]*K; cur=None
    for t in range(N):
        if cur is None: cur=min(range(K),key=lambda j:((S[j]+b[j])/w[j],random.random()))
        j=cur; S[j]+=l[j][k[j]]; e=end[j][k[j]]; k[j]+=1
        if e: cur=None
    return sum(S)
worst=0
for _ in range(4000):
    K=random.randint(1,4); N=random.randint(1,9); w=[random.random()+.05 for _ in range(K)]; s=sum(w); w=[x/s for x in w]
    l=[];end=[];b=[]
    for i in range(K):
        q=random.random(); li=[random.choice([0,0,1,random.random()]) for _ in range(N)]; ei=[random.random()<q for _ in range(N)]
        m=c=0
        for x,e in zip(li,ei):
            c+=x; m=max(m,c); c=0 if e else c
        l.append(li);end.append(ei);b.append(m)
    R=shares(l,end,b,w,N)
    for c in comps(N,K):
        D=max((sum(l[i][:c[i]])+b[i])/w[i] for i in range(K) if c[i])
        assert R<=D+1e-9,(R,D)
        if D>0: worst=max(worst,R/D)
print('shares ok, worst R/D',worst)
# 2. two groups with signals
def two(l,sig,N):
    K=len(l);k=[0]*K;U=[0.]*K;S=[0.]*K;s=[False]*K
    for t in range(N):
        g=[j for j in range(K) if s[j]]; u=[j for j in range(K) if not s[j]]
        if not g or (u and sum(U)<=sum(S)): j=min(u,key=lambda j:(U[j],random.random())); U[j]+=l[j][k[j]]
        else: j=min(g,key=lambda j:(S[j],random.random())); S[j]+=l[j][k[j]]
        s[j]|=sig[j][k[j]]; k[j]+=1
    return sum(U)+sum(S),sum(s)
worst=0
for _ in range(6000):
    K=random.randint(1,4); N=random.randint(1,10)
    l=[[random.choice([0,1,1,random.random()]) for _ in range(N)] for _ in range(K)]
    sig=[[random.random()<q for _ in range(N)] for q in [random.choice([0,.1,.5]) for _ in range(K)]]
    R,F=two(l,sig,N)
    for c in comps(N,K):
        L=sum(sum(l[i][:c[i]]) for i in range(K)); m=0
        for i in range(K):
            for k in range(c[i]):
                if not any(sig[i][:k]): m=max(m,sum(l[i][:k]))
        X=2*K*(m+1)+2*F*(L+1)+3
        assert R<=X; worst=max(worst,R/X)
print('signals ok, worst',worst)
# scale: one payer, all lose 1 till paid
print('K m M F  two-group  plain  lower=(K-F)m+F M  (worst over 300 draws of who signals/pays)')
for K,m,M,F in [(10,10,200,1),(10,10,200,3),(10,50,200,1),(20,10,500,1),(20,10,500,5),(10,200,200,10)]:
    N=2*K*M+10; a=b_=0
    for _ in range(300 if K*M<5000 else 60):
        A=random.sample(range(K),F); g=random.choice(A)
        class T(list):pass
        l=[[1]*N for _ in range(K)]; l[g]=[1]*M+[0]*(N-M); sig=[[j in A and k+1==m for k in range(N)] for j in range(K)]
        n=[0]*K
        a=max(a,two(l,sig,N)[0]); 
    b_=max(shares(l,[[True]*N]*K,[1]*K,[1/K]*K,N) for _ in range(5))
    print(K,m,M,F,a,b_,(K-F)*m+F*M,flush=True)
# 3. adaptive lower bound, exhaustive over deterministic rules is implicit in adversary: check on random rules
for _ in range(2000):
    K=random.randint(1,4);F=random.randint(1,K);m=random.randint(1,3);M=m+random.randint(0,3);N=random.randint(1,30); seed=random.random()
    def run(A,g):
        k=[0]*K;h=[];tot=0;when={}
        for t in range(N):
            i=random.Random(hash((seed,tuple(h)))).randrange(K); o=(i in A and k[i]>=m-1, not(i==g and k[i]>=M))
            h.append((i,o)); k[i]+=1; tot+=o[1]
            when.setdefault((i,k[i]),t)
        return tot,when
    _,w=run((),None); A=sorted(range(K),key=lambda i:w.get((i,m),10**9))[K-F:]
    _,w=run(A,None); g=max(A,key=lambda i:w.get((i,M),10**9))
    tot,_=run(A,g); assert tot>=min(N,(K-F)*m+F*M),(tot,K,F,m,M,N)
print('lower ok')

import random, itertools, math
random.seed(5)
# --- 1. any class of courses: optimism against sum of n_i
def alive(C,c,k,M): return any(d[:k]==c[:k] and any(d[:M+1]) for d in C)
def nn(C,c,M): return sum(alive(C,c,k,M) for k in range(M+1))
def play(C,w,T,R):
    H=[];
    for t in range(T):
        cnt=[H.count(i) for i in range(len(w))]
        i=R(C,w,cnt)
        if w[i][cnt[i]]==1: return t+1,cnt
        H.append(i)
    return None,[H.count(i) for i in range(len(w))]
def e(C,c,k):
    v=[d.index(1) for d in C if d[:k]==c[:k] and 1 in d]; return min(v) if v else 99
def opt(C,w,cnt): return min(range(len(w)),key=lambda i:(e(C,w[i],cnt[i]),random.random()))
gap=0;bad=0;tight=0
for _ in range(3000):
    L=random.randint(3,7); K=random.randint(1,4)
    # outcomes 0 nothing,1 pays,2 moved; world padded with last outcome
    C=[tuple(random.choice([0,0,2,2,1]) for _ in range(L)) for _ in range(random.randint(2,12))]
    C=[c+(0,)*200 for c in C]
    w=[random.choice(C) for _ in range(K)]
    pay=[c.index(1) for c in w if 1 in c]
    if not pay: continue
    M=min(pay); s=sum(nn(C,c,M) for c in w)
    T,_c=play(C,w,60,opt); assert T is not None and T<=s,(T,s); tight+=T==s
    # lower: world where nothing pays, any agent with fewer than sum n_i
    null=[c for c in C if 1 not in c]
    if not null: continue
    w0=[random.choice(null) for _ in range(K)]; M=random.randint(0,L-1); s=sum(nn(C,c,M) for c in w0)
    if s==0: continue
    seq=[random.randrange(K) for _ in range(s-1)]; cnt=[seq.count(i) for i in range(K)]
    assert any(cnt[i]<=M and alive(C,w0[i],cnt[i],M) for i in range(K))
print('classes ok, optimism at the bound',tight)
# concave: formula against brute force on integer courses
def conc(L,D):
    for x0 in range(D+1):
        for inc in itertools.product(range(D+1),repeat=L-1):
            if all(a>=b for a,b in zip(inc,inc[1:])):
                x=[x0]
                for d in inc:x.append(x[-1]+d)
                yield tuple(x)
CC=list(conc(5,3))
for c in CC:
    for Z in range(1,14):
        for M in range(1,5):
            for k in range(2,M+2):
                b=any(d[:k]==c[:k] and max(d[:M+1])>=Z for d in CC)
                f=c[k-1]+(M-k+1)*(c[k-1]-c[k-2])>=Z
                assert b==f,(c,Z,M,k,b,f)
print('concave formula ok',len(CC))
def nconc(x,Z,M):
    for k in range(2,M+2):
        if x(k-1)+(M-k+1)*(x(k-1)-x(k-2))<Z: return k
    return M+1
M=1000;K=34
for L in (.3,.5,.9):
    for tc in (10,50,200,1000):
        r=math.exp(-1/tc); q=nconc(lambda k:L*(1-r**(k+1)),1,M); print('saturating at',L,'time const',tc,'n=',q,' total',q*(K-1)+M+1,'against K M',K*(M+1))
print('linear then flat just before M: n=',nconc(lambda k:min(k,M-1)/M,1,M))
# --- prior by weights: least tries/w
for _ in range(2000):
    K=random.randint(2,8);F=random.randint(1,K-1);b=random.random()*.9+.05;M=random.randint(0,60)
    w=[b/F]*F+[(1-b)/(K-F)]*(K-F); g=random.randrange(K);c=[0]*K;t=0
    while True:
        i=min(range(K),key=lambda j:(c[j]/w[j],random.random())); t+=1
        if i==g and c[i]>=M: break
        c[i]+=1
    assert t<=M/w[g]+K+1e-6,(t,M/w[g]+K)
print('weights ok')
# --- 2. three streams, concave earner, find after n practices
wr=9;worst=9
for _ in range(20000):
    N=random.randint(1,200);v=[];x=random.random()*random.choice([0,1])
    for d in sorted([random.random()**4 for _ in range(N)],reverse=True): v.append(x);x+=d
    we=random.uniform(.1,.8);wp=random.uniform(.05,.9-we);W=[we,wp,1-we-wp];n=random.randint(0,N);G=random.random()*5*v[-1]
    c=[0]*3;got=0;tf=None;cT=None
    for t in range(N):
        if c[1]>=n and tf is None: tf=t
        j=min(range(3),key=lambda j:c[j]/W[j])
        if j==0: got+=v[c[0]]
        if j==2 and c[1]>=n: got+=G
        c[j]+=1
    x=c[0]; assert x>=we*(N-3)-1e-9
    assert x*(x-1)*sum(v)<=N*(N-1)*got+1e-6
    T=n/wp+3
    if T<=N: assert got>=G*(W[2]*(N-math.ceil(T)-3)-1)-1e-6
print('streams ok')
# best factor against both by share of practice, start time t0, two streams (earn/practise), then G; N=1000
N=1000
for name,ef in (('constant',lambda k:1.),('linear',lambda k:k/N),('root',lambda k:(k/N)**.5)):
    E=[0]
    for k in range(N):E.append(E[-1]+ef(k))
    row=[]
    for th in (.05,.15,.3):           # find after n<=th N
        n=int(th*N); best=None
        # practise first, stop at n if nothing found; earn first: same n late
        safe=E[N]/E[N-n]; row.append((th,'practise first safe %.2f find %.2f'%(safe,1.),'share so that done at N/2: find %.2f'%((N-n)/(N/2)),'late: starts N/2 find %.2f'%((N-n)/max(1e-9,N/2-n))))
    print(name,row)
# --- 3. three kinds of losing: when are n practices done, constant earner 1
def when(N,al,n,kind):
    got=0;D=0;p=0
    for t in range(N):
        ok={'back':D+1<=al*(N-t-1),'time':D+1<=al*got,'practice':N<=(1+al)*got}[kind]
        if ok: p+=1;D+=1
        else: got+=1
        if p==n: return t+1
    return None
for al in (.1,.25,1):
    for n in (50,90,200):
        print(al,n,{k:when(1000,al,n,k) for k in('back','time','practice')},'forms',n,n*(1+al)/al,1000/(1+al)+n)

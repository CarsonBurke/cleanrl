import numpy as np, sys
K=34; D=130; R=400
rng=np.random.default_rng(1)
def ramp(top,M,quiet=0):
    k=np.arange(1,D+1); return np.round(top*np.clip((k-quiet)/(M-quiet),0,1)/.02)*.02
def world(name):
    """gain tapes[tape,k], probabilities, pays?"""
    T=[];q=[];pay=[]
    p=1.5/K
    if name=='sign':      # dead ones show nothing, paying ones move from the start
        for M in range(80,101): T.append(ramp(1,M)); q.append(p/21); pay.append(1)
        T.append(np.zeros(D)); q.append(1-p); pay.append(0)
    if name=='alike':     # all move at the same speeds, most stall at .1-.5
        for M in range(80,101): T.append(ramp(1,M)); q.append(p/21); pay.append(1)
        for top in (.1,.2,.3,.4,.5):
            for M in range(80,101,4): T.append(ramp(top,top*M)); q.append((1-p)/30); pay.append(0)
    if name=='slow':      # quick starters stall at once, the paying one is quiet for 20
        for M in range(80,101): T.append(ramp(1,M,20)); q.append(p/21); pay.append(1)
        for top in (.1,.2,.3): T.append(np.full(D,top)); q.append((1-p)*.8/3); pay.append(0)
        T.append(np.zeros(D)); q.append((1-p)*.2); pay.append(0)
    return np.array(T),np.array(q),np.array(pay,bool)
def cells(T):
    n=len(T); C=np.zeros((n,D+1),int)
    for k in range(1,D+1):
        key={}
        for e in range(n): C[e,k]=key.setdefault((C[e,k-1],round(T[e,k-1],3)),len(key))
    return C
def prices(T,q,N,h=1):
    """least price at [tape,k]; h>1: thinks what is still to come takes h times fewer practices"""
    b=N/(N+1); X=np.linspace(0,1,401); n=len(T); C=cells(T)
    L=np.concatenate([np.ones((n,1)),1-T],1); best=np.minimum.accumulate(L,1)
    W=np.zeros((D+1,n,len(X))); P=np.zeros((n,D+1))
    for k in range(D,-1,-1):
        w=np.minimum(0,(best[:,k,None]-X)/(1-b))
        if k<D:
            k2=min(D,k+h); s=L[:,k2,None]-X+b*W[k2]
            m=C[:,k].max()+1; den=np.bincount(C[:,k],q,m)
            a=np.zeros((m,len(X))); np.add.at(a,C[:,k],q[:,None]*s); a/=den[:,None]
            w=np.minimum(w,a[C[:,k]])
        W[k]=w; ok=w>=-1e-9; P[:,k]=X[np.where(ok.all(1),len(X)-1,ok.argmin(1)-1)]
        P[:,k]=np.minimum(P[:,k],best[:,k])
    return P,best,L
def draw(q,pay,m):
    pi=np.flatnonzero(pay); no=np.flatnonzero(~pay); S=np.zeros((R,K),int)
    for w in range(R):
        S[w]=rng.choice(no,K,p=q[no]/q[no].sum()); S[w,rng.permutation(K)[:m]]=rng.choice(pi,m,p=q[pi]/q[pi].sum())
    return S
def index(P,L,S,N,lift=0,aware=False,quiet=0):
    w=np.arange(R); n=np.zeros((R,K)); seen=np.zeros((R,K),int); rec=np.ones((R,K)); tie=rng.random((R,K))*1e-6; tot=np.zeros(R)
    for t in range(N):
        eff=np.minimum(D,(n+lift*(n.sum(1,keepdims=True)-n))).astype(int)
        at=np.maximum(seen,eff) if aware else seen
        pr=np.minimum(P[S,at],rec); i=(pr+tie).argmin(1)
        live=pr[w,i]>=rec[w,i]-.003
        now=np.minimum(D,eff[w,i]+1); l=L[S[w,i],now]
        l=np.where(t<quiet,1.,l)
        tot+=np.where(live,rec[w,i],l); g=~live
        n[w[g],i[g]]+=1; seen[w[g],i[g]]=now[g]; rec[w[g],i[g]]=np.minimum(rec[w[g],i[g]],l[g])
    return tot
def turns(L,S,N,c):      # practise till c in a row bring no record, then the next; live by best when none is left
    out=[]
    for s in S:
        tot=0;t=0;b=1
        for e in s[rng.permutation(K)]:
            r=1;k=0;st=0
            while t<N and st<c and k<D:
                k+=1;l=L[e,k];tot+=l;t+=1
                if l<r-1e-9:r=l;st=0
                else:st+=1
            b=min(b,r)
            if b<=1e-9:break
        out.append(tot+(N-t)*b)
    return np.array(out)
def greedy(L,S,N,even=False,share=1.):  # least best loss so far / even spending for a share of the life, then live by the best
    out=[]
    for s in S:
        n=np.zeros(K,int);r=np.ones(K);tie=rng.random(K)*1e-6;tot=0
        for t in range(N):
            if r.min()<=1e-9 or t>=share*N: tot+=(N-t)*r.min();break
            i=(n+tie).argmin() if even else (r+tie+(0 if share==1 else 0)).argmin()
            n[i]=min(D,n[i]+1);l=L[s[i],n[i]];tot+=l;r[i]=min(r[i],l)
        out.append(tot)
    return np.array(out)
def halving(L,S,N,share):
    out=[]
    for s in S:
        A=list(rng.permutation(K));n=np.zeros(K,int);r=np.ones(K);tie=rng.random(K)*1e-6;tot=0;t=0;rounds=6;B=share*N/rounds
        while True:
            for _ in range(max(1,int(B//len(A)))):
                for i in A:
                    if t<N and r.min()>1e-9: n[i]=min(D,n[i]+1);l=L[s[i],n[i]];tot+=l;t+=1;r[i]=min(r[i],l)
            if len(A)==1:break
            A=sorted(A,key=lambda i:r[i]+tie[i])[:max(1,len(A)//2)]
        i=A[0]
        while t<N and n[i]<D and r.min()>1e-9: n[i]+=1;l=L[s[i],n[i]];tot+=l;t+=1;r[i]=min(r[i],l)
        out.append(tot+(N-t)*r.min())
    return np.array(out)
def luby(L,S,N):
    def lu(i):
        k=i.bit_length()
        return 1<<(k-1) if i==(1<<k)-1 else lu(i-(1<<(k-1))+1)
    out=[]
    for s in S:
        n=np.zeros(K,int);r=1.;tot=0;t=0;j=0;o=rng.permutation(K)
        while t<N and r>1e-9:   # bring the least practised skill with fewer than lu(j) up to lu(j)
            j+=1;m=min(D,lu(j));c=[i for i in o if n[i]<m]
            if not c: continue
            i=max(c,key=lambda i:n[i])
            while t<N and n[i]<m and r>1e-9: n[i]+=1;l=L[s[i],n[i]];tot+=l;t+=1;r=min(r,l)
        out.append(tot+(N-t)*r)
    return np.array(out)
f=lambda x:f'{x.mean():5.0f}±{x.std()/len(x)**.5:.0f}'
for name in ('sign','alike','slow'):
    T,q,pay=world(name)
    for N in (500,1000):
        q1=(1+1/N)**(N-1); P,best,L=prices(T,q,N)
        P2=prices(T,q,N,2)[0];P3=prices(T,q,N,3)[0]
        def odds(c):
            z=np.where(pay,q*c,q); z=np.where(pay,z,q*(1-z[pay].sum())/q[~pay].sum()); return prices(T,z,N)[0]
        for m in (1,2):
            S=draw(q,pay,m)
            told=np.array([min(L[e,1:].sum() for e in s[pay[s]]) for s in S])
            r=dict(told=told,price=index(P,L,S,N),fast2=index(P2,L,S,N),fast3=index(P3,L,S,N),odds5=index(odds(5),L,S,N),odds_fifth=index(odds(.2),L,S,N))
            for c in (3,10,25): r[f'turns{c}']=turns(L,S,N,c)
            r['leastlost']=greedy(L,S,N);r['even/2']=greedy(L,S,N,True,.5)
            r['halve/4']=halving(L,S,N,.25);r['halve/2']=halving(L,S,N,.5);r['luby']=luby(L,S,N)
            print(name,N,f'pay{m} bound at best x {1+q1:.2f}: needs best<{N/(1+q1):.0f} |',' '.join(f'{k} {f(v)}' for k,v in r.items()),flush=True)
            print('   lift:',' '.join(f'{lam}: blind {f(index(P,L,S,N,lam))} aware {f(index(P,L,S,N,lam,True))};' for lam in (.05,.2)),'quiet60 blind',f(index(P,L,S,N,0,False,60)),flush=True)

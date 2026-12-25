"""Checks of the combined rule: one test, a floor in turn, a memory that may believe anything (or a KDA on linear wants)."""
import numpy as np
rng=np.random.default_rng(1)
def slowing(N):
    k=rng.integers(0,5)
    if k==0: return np.full(N+2,rng.random())
    if k==1: d=np.sort(rng.random(N+1)**rng.integers(1,8))[::-1]*rng.random()/N
    elif k==2: d=np.r_[np.full(rng.integers(1,N+1),rng.random()),np.zeros(N+1)][:N+1]/N
    elif k==3: d=0.9**np.arange(N+1)*rng.random()
    else: d=np.full(N+1,rng.random()/N)
    return np.r_[0,np.cumsum(d)]+rng.random()*rng.integers(0,2)
def life(v,y,al,C,N,kap=0.,lose=None):
    """U: any episode away must pass; E: an exploring one must leave room for one more, and is also charged at the best find F."""
    n=u=x=0; G=P=D=F=0.; tr=[]; H=[]
    for t in range(N):
        hi=v[n+1]+(N-n-1)*(v[n+1]-v[n]); r2=max(0,N-t-2); e=1e-9
        U=(x+u+1)*hi<=C+P+al*(G+v[n+1]*(N-t-1))+e
        E=(x+u+2)*hi<=C+P+al*(G+v[n+1]*r2)+e and (x+2)*F<=C+D+al*(G+F*r2)+e
        if E: r=y(x); D+=r; P+=r; F=max(F,r-kap); x+=1; tr.append(2)
        elif U and F>=hi:
            r=F if lose is None else lose(F); P+=r; F=min(F,r); u+=1; tr.append(1)
        else: r=v[n+1]; n+=1; tr.append(0)
        G+=r; H.append((n,u,x))
    return G,n,u,x,tr
bad=[0]*6; w1=w3=0; nn=0; tight=1e9
for it in range(30000):
    N=int(rng.integers(4,300)); al=float(rng.choice([.05,.2,.5,1,3])); C=float(rng.choice([0,0,1,5]))
    v=slowing(N); b=int(rng.integers(1,4)); K=int(rng.integers(1,5))
    M=rng.integers(0,6,K); h=rng.random(K)*rng.choice([.3,1,3]); 
    if rng.random()<.5: h[1:]*=rng.random()*.3
    cnt=np.zeros(K,int); luck=rng.random()<.3
    pol=rng.integers(0,3); wrong=int(rng.integers(0,K))
    def y(x):
        i=(x//b)%K if (x+1)%b==0 else (wrong if pol==0 else int(rng.integers(0,K)) if pol==1 else int(np.argmin(h)))
        r=h[i]*(1 if cnt[i]>=M[i] else 0); cnt[i]+=1
        return r
    lose=(lambda F: F*(rng.random()<.7)) if luck else None
    G,n,u,x,tr=life(v,y,al,C,N,0.,lose)
    E=v[1:N+1].sum()
    if E>(1+al)*G+C+1e-9: bad[0]+=1
    for i in range(K):
        m=b*K*(M[i]+1)
        if not luck and 4*(1+al)*(m+1)<=al*N:
            nn+=1
            if x<m: bad[1]+=1
            if h[i]*(N/2-m)>(1+al)*G+C+1e-9: bad[2]+=1
            if h[i]>0: tight=min(tight,((1+al)*G+C)/(h[i]*N))
print('one test: worlds 30000, (iii) cases',nn,'violations safe/reach/pay',bad[:3],'least ((1+a)G+C)/(hN)',tight)
# how much more is reached than promised: least alpha N/((1+alpha) m) that fails
worst=0
for it in range(20000):
    N=int(rng.integers(20,400)); al=float(rng.choice([.05,.2,.5,1,3])); v=slowing(N)
    if v[1]<=0: continue
    G,n,u,x,tr=life(v,lambda x:0.,al,0,N)
    worst=max(worst,al*N/((1+al)*(x+2)))
print('silent wants: largest alpha N/((1+alpha)(x+2))',worst,'(4 is promised)')
# (ii): linear wants, KDA, floor data fed to the memory
viol=0; never=0; cases=0; kept=0; part=0; ratios=[]
for it in range(1500):
    N=int(rng.integers(20,200)); d=int(rng.integers(1,4)); K=int(rng.integers(2,12)); b=int(rng.integers(2,8)); al=float(rng.choice([.2,.5,1.])); C=float(rng.choice([0,3,20]))
    th=rng.random(d); f=rng.random((K,d))*(rng.random((K,d))<.6); f/=max(1e-9,(f@th).max()); st=rng.integers(0,max(1,N//4),K)*(rng.random(K)<.5)
    v=np.full(N+2,rng.random()*.8); H=N; fl=lambda x:(x+1)%b==0
    g=lambda u,a: f[a]*(u>=st[a])       # pays from episode st on: all move with time
    psi=np.zeros((H+1,K,d))
    for t in range(H-1,-1,-1): psi[t]=psi[t+1]+(0 if fl(t) else f*(t>=st)[:,None])
    V=psi@th; P=np.eye(d); S=np.zeros(d); vv=.1; ell=.5; beta=np.linalg.norm(th)
    snap=[(P.copy(),S.copy())]; tau=0; Ps,Ss=P,S; Y=[];g_=[];err=[];taus=[];ws=[]
    U=[]
    for x in range(H):
        cl=psi[x]@Ss+beta*np.sqrt(np.einsum('ij,jk,ik->i',psi[x],Ps,psi[x])); w=int(np.argmax(cl)); a=(x//b)%K if fl(x) else w
        ph=g(x,a); r=ph@th; Y.append(r); ws.append(w); taus.append(tau)
        U.append(psi[x+1][w]@Ss+beta*np.sqrt(psi[x+1][w]@Ps@psi[x+1][w]))
        err.append(0 if fl(x) else 2*beta*np.sqrt(ph@Ps@ph)); g_.append(0 if fl(x) else r)
        k=P@ph/(vv+ph@P@ph); S=S+k*(r-ph@S); P=P-np.outer(k,ph@P)
        if np.linalg.slogdet(Ps)[1]-np.linalg.slogdet(P)[1]>=ell: tau=x+1; Ps,Ss=P.copy(),S.copy()
    taus.append(tau); D=np.r_[0,np.cumsum(Y)]
    for a in range(K):
        c=max([(g(x,a)-g(x,ws[x]))@th for x in range(H) if not fl(x)]+[0]); br=[max(0.,min((x+1-taus[x])*c,U[x]-V[x+1,a])) for x in range(H)]
        tot=0.; L=0
        for x in range(H):
            # so_far at x+1
            lhs=V[0,a]-V[x+1,a]-sum(g_[:x+1]); s=sum(err[:x+1])+sum(br[t] for t in range(x) if taus[t+1]==t+1)+br[x]
            cases+=1; part+=lhs>s+1e-8; L=max(L,V[0,a]-V[x+1,a]-D[x+1])
        p=1.; hi=v[1]
        if all((x+2)*max(p,hi)<=C+(1+al)*(V[0,a]-V[x,a]-L)+al*v[1]*max(0,N-x-2) for x in range(H)):
            kept+=1; G,n,u,xx,tr=life(v,lambda x:Y[x],al,C,N)
            never+=xx<N; viol+=V[0,a]>G+L+1e-9
print('memory: partial accounts',cases,'violations',part,'; reached',kept,'left the wants',never,'pay below',viol)

# from which N does the bound for wants that stay as they are say anything? pay at most 1, |theta|<=1, |phi|<=1, prior 1, delta .05
def L(N,d,v,ell,know=1.):
    room=d*np.log(1+N*know/(d*v)); be=np.sqrt(1/know*know+room+2*np.log(20)); return 2*be*np.sqrt(N*np.exp(ell)*(v+know)*room)
for d in (1,2,4,16,64):
    for v in (1.,.1,.01):
        out=[]
        for frac in (1.,.1):
            N=2.
            while min(L(N,d,v,e) for e in (.05,.1,.3))>frac*N: N*=1.05
            out.append(f'{N:.3g}')
        print('d',d,'noise var',v,'N with bound < N, < N/10:',*out)

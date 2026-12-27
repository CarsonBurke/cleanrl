# States: price of an act = pay lost + worth of what it and all later landings tell, tr(Lam_t F), F = phi phi'/v, Lam_t = sum over later turns of P H P (P the doubt then, later looks in it).
# For a held guess and expected readings the life's cost, sum c + sum tr(H P_t), is convex in the law of (place, act, turn), and Lam is its slope: so an ordinary critic fed the pay  -c + tr(Lam_t F)  gives the best change, and its own advantage bounds how far from best a life is.
# Small known bodies only, to check that claim and see what each cheaper price of the rest costs. No draws of worlds.
import numpy as np,sys
def body(g,K,A,d,cs):
    T=g.dirichlet(np.full(K,.15),size=(K,A));f=g.normal(size=(K,A,d))*g.choice([.15,1.5],p=[.8,.2],size=(K,1,1));c=cs*g.exponential(size=(K,A));c-=c.min(1,keepdims=True);G=g.normal(size=(d,d));return T,f,c,G@G.T/d
def best(T,R,N):                                              # R: N,K,A pay -> greedy acts and worth
    V=np.zeros(R.shape[1]);pi=np.zeros(R.shape[:2],int)
    for t in range(N-1,-1,-1):Q=R[t]+T@V;pi[t]=Q.argmax(1);V=Q.max(1)
    return pi,V
def law(T,pi,N,K,A):
    x=np.zeros(K);x[0]=1;mu=np.zeros((N,K,A))
    for t in range(N):mu[t,np.arange(K),pi[t]]=x;x=np.einsum('ka,kaj->j',mu[t],T)
    return mu
def cost(mu,f,c,H,J0):
    F=np.einsum('tka,kai,kaj->tij',mu,f,f);J=J0+np.r_[np.zeros((1,)+F.shape[1:]),np.cumsum(F,0)[:-1]];P=np.linalg.inv(J);p=P@H@P;Lam=np.cumsum(p[::-1],0)[::-1]-p
    return (mu*c).sum()+np.einsum('tij,ji->',P,H),Lam
def solve(T,f,c,H,J0,N,it=400):
    K,A=c.shape;mu=law(T,best(T,np.tile(-c,(N,1,1)),N)[0],N,K,A);lo=-1e9
    first=cost(mu,f,c,H,J0)[0]
    for i in range(it):
        C,Lam=cost(mu,f,c,H,J0);R=np.einsum('tij,kai,kaj->tka',Lam,f,f)-c;pi,V=best(T,R,N);gap=V[0]-(mu*R).sum();lo=max(lo,C-gap)
        if C-lo<1e-3*C:break
        nu=law(T,pi,N,K,A);a,b=0.,1.
        for _ in range(12):
            x,y=a+(b-a)*.382,a+(b-a)*.618
            if cost(mu+x*(nu-mu),f,c,H,J0)[0]<cost(mu+y*(nu-mu),f,c,H,J0)[0]:b=y
            else:a=x
        mu=mu+(a+b)/2*(nu-mu)
    return first,C,lo,i
def forward(T,f,c,H,J0,N,kind):                               # price made only of what is held now
    K,A=c.shape;x=np.zeros(K);x[0]=1;J=J0.copy();tot=0
    for t in range(N):
        P=np.linalg.inv(J);tot+=np.trace(P@H);n=N-t-1;p=P@H@P
        w=np.arange(n,-1,-1.);
        if kind=='act':R=np.tile(-c,(n+1,1,1));R[0]+=n*np.einsum('ij,kai,kaj->ka',p,f,f)     # only this turn's own reading
        else:R=w[:,None,None]*np.einsum('ij,kai,kaj->ka',p,f,f)-c                             # all later landings, doubt held as it is now
        pi=best(T,R,n+1)[0][0];m=np.zeros((K,A));m[np.arange(K),pi]=x;tot+=(m*c).sum();J=J+np.einsum('ka,kai,kaj->ij',m,f,f);x=np.einsum('ka,kaj->j',m,T)
    return tot
g=np.random.default_rng(int(sys.argv[1]));N=int(sys.argv[2])
for r in range(3):
    T,f,c,H=body(g,8,3,4,float(sys.argv[3]));J0=np.eye(4);a,C,lo,i=solve(T,f,c,H,J0,N);b=forward(T,f,c,H,J0,N,'act');e=forward(T,f,c,H,J0,N,'land')
    print('N %d dear %s | best life %.2f, proven floor %.2f (%d rounds) | no worth for telling %.2f | own reading only %.2f | later landings, doubt held as now %.2f'%(N,sys.argv[3],C,lo,i,a/C,b/C,e/C),flush=True)

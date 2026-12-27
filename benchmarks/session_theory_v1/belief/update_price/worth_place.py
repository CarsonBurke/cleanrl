# worth_state.py with the cost of being wrong hanging on place, H_s. The critic's pay is then -c - tr(H_s P_t) + tr(Lam_t F), Lam_t = sum_later P (E H_s) P. No longer convex: how far apart are the lives no change improves?
import numpy as np,sys
src=open(__file__.rsplit('/',1)[0]+'/worth_state.py').read();exec(src[:src.index('def solve')])
def cost(mu,f,c,H,J0):                                        # H: K,d,d
    F=np.einsum('tka,kai,kaj->tij',mu,f,f);J=J0+np.r_[np.zeros((1,)+F.shape[1:]),np.cumsum(F,0)[:-1]];P=np.linalg.inv(J);Ht=np.einsum('tka,kij->tij',mu,H);p=P@Ht@P;Lam=np.cumsum(p[::-1],0)[::-1]-p
    return (mu*c).sum()+np.einsum('tij,tji->',P,Ht),Lam,P
def price(Lam,P,f,c,H):return np.einsum('tij,kai,kaj->tka',Lam,f,f)-c-np.einsum('tij,kji->tk',P,H)[:,:,None]
def descend(T,f,c,H,J0,mu,it=150):
    N,K,A=mu.shape
    for i in range(it):
        C,Lam,P=cost(mu,f,c,H,J0);R=price(Lam,P,f,c,H);pi,V=best(T,R,N);gap=V[0]-(mu*R).sum()
        if gap<1e-3*C:break
        nu=law(T,pi,N,K,A);z=np.r_[0,np.geomspace(1e-3,1,14)];v=[cost(mu+x*(nu-mu),f,c,H,J0)[0] for x in z];k=int(np.argmin(v))
        if k==0:break
        mu=mu+z[k]*(nu-mu)
    return C,gap/C
def forward(T,f,c,H,J0,N,kind):
    K,A=c.shape;x=np.zeros(K);x[0]=1;J=J0.copy();tot=0;Hb=H.mean(0)
    for t in range(N):
        P=np.linalg.inv(J);n=N-t-1;w=np.arange(n,-1,-1.)[:,None,None];e=np.einsum('kij,ji->k',H,P)[None,:,None]
        if kind!='none' and t:Hb=Hl                           # where one has lived lately stands for where one will live
        tell=np.einsum('ij,kai,kaj->ka',P@Hb@P,f,f);R=np.tile(-c,(n+1,1,1))-(e if kind in('both','cost') else 0)+(w*tell if kind in('both','tell') else 0)
        pi=best(T,R,n+1)[0];m=np.zeros((K,A));m[np.arange(K),pi[0]]=x;tot+=(m*c).sum()+(x*e[0,:,0]).sum();J=J+np.einsum('ka,kai,kaj->ij',m,f,f)
        z=x.copy();Hl=np.zeros_like(Hb)                       # H along the plan just made
        for s in range(n+1):Hl+=np.einsum('k,kij->ij',z,H)/(n+1);z=z@T[np.arange(K),pi[s]]
        x=np.einsum('ka,kaj->j',m,T)
    return tot
g=np.random.default_rng(int(sys.argv[1]));N=int(sys.argv[2]);K,A,d=8,3,4
for r in range(3):
    T,f,c,_=body(g,K,A,d,float(sys.argv[3]));G=g.normal(size=(K,d,2))*g.choice([.3,1.5],size=(K,1,1));H=G@G.transpose(0,2,1);J0=np.eye(d)
    res=[]
    for s in range(8):
        R=np.tile(-c,(N,1,1)) if s==0 else np.tile(g.normal(size=(K,A))*3-c+g.normal(size=(K,1))*3,(N,1,1));res.append(descend(T,f,c,H,J0,law(T,best(T,R,N)[0],N,K,A)))
    C=np.array([a for a,_ in res]);b=C.min();fw={k:forward(T,f,c,H,J0,N,k)/b for k in('none','cost','tell','both')}
    print('N %d dear %s | best found %.1f, eight starts end at (over best) %s, gap left <= %.1e | '%(N,sys.argv[3],b,np.round(np.sort(C/b),2),max(a for _,a in res))+' '.join('%s %.2f'%z for z in fw.items()),flush=True)

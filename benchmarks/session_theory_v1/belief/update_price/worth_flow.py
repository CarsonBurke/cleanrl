# worth_place.py lived forward, with the doubt's coming fall carried along: the plan (law of later places and acts) is kept from turn to turn and bettered k times a turn by the critic's pay -c - tr(H_s P_t) + tr(Lam_t F). k small = forecast and acts flow together.
import numpy as np,sys
src=open(__file__.rsplit('/',1)[0]+'/worth_place.py').read();exec(src[:src.index("g=np.random.default_rng(int")])
def flow(T,f,c,H,J0,N,k):
    K,A=c.shape;x=np.zeros(K);x[0]=1;J=J0.copy();tot=0;al=None
    for t in range(N):
        n=N-t
        def lawof(al):                                        # al: n,K,A chances of acts
            z=x.copy();mu=np.zeros((n,K,A))
            for s in range(n):mu[s]=z[:,None]*al[s];z=np.einsum('ka,kaj->j',mu[s],T)
            return mu
        if al is None:al=np.eye(A)[best(T,np.tile(-c,(n,1,1)),n)[0]]
        for i in range(k if t else 10*k):
            mu=lawof(al);C,Lam,P=cost(mu,f,c,H,J);R=price(Lam,P,f,c,H);new=np.eye(A)[best(T,R,n)[0]];bz=(C,al)
            for e in(1.,.4,.15,.05,.015):
                a2=al+e*(new-al);C2=cost(lawof(a2),f,c,H,J)[0]
                if C2<bz[0]:bz=(C2,a2)
            al=bz[1]
        m=x[:,None]*al[0];P=np.linalg.inv(J);tot+=(m*c).sum()+np.einsum('k,kij,ji',x,H,P);J=J+np.einsum('ka,kai,kaj->ij',m,f,f);x=np.einsum('ka,kaj->j',m,T);al=al[1:]
    return tot
g=np.random.default_rng(int(sys.argv[1]));N=60;K,A,d=8,3,4
for r in range(3):
    T,f,c,_=body(g,K,A,d,float(sys.argv[2]));G=g.normal(size=(K,d,2))*g.choice([.3,1.5],size=(K,1,1));H=G@G.transpose(0,2,1);J0=np.eye(d)
    for s in range(8):g.normal(size=(K,A)),g.normal(size=(K,1))
    b,gap=min(descend(T,f,c,H,J0,law(T,best(T,np.tile(-c,(N,1,1)),N)[0],N,K,A),300) for _ in range(1))
    print('N %d dear %s | best %.1f gap %.0e | doubt held %.2f | carried: once a turn %.2f, three times %.2f'%(N,sys.argv[2],b,gap,forward(T,f,c,H,J0,N,'both')/b,flow(T,f,c,H,J0,N,1)/b,flow(T,f,c,H,J0,N,3)/b),flush=True)

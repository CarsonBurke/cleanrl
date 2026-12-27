import numpy as np
print('information formula: brute / formula')
for al,rh in((.97,.97),(.97,.9),(.9,.97)):
    o=[]
    for per in(1000,100,20):
        N=20000+1000*20;t=np.arange(N);d=np.cos(2*np.pi*t/per);z=np.zeros(N);c=0
        for k in range(N):c=al*c+(1-al)*d[k];z[k]=c
        q=z[1:]-rh*z[:-1];w=2*np.pi/per
        f=(1-al)**2*abs(1-rh*np.exp(-1j*w))**2/abs(1-al*np.exp(-1j*w))**2
        o.append((q[-20000:]**2).mean()/(d[-20000:]**2).mean()/f)
    print(al,rh,np.round(o,6))
print('identity, open-loop moves, exact expectation; then feedback, Monte Carlo')
rng=np.random.default_rng(1)
def setup(n,N,al,rh,s,h):
    I=np.eye(n);A=al*I;B=(1-al)*I;F=(al-rh)/s*I;L=(1-al)/s*I
    G=rng.normal(size=(n,n));P=G@G.T/n;H=[h*(I+.3*np.diag(rng.random(n))) for _ in range(N)]
    X=np.zeros((2*n,2*n));C=[None]*(N+3);C[N+1]=C[N+2]=np.zeros((n,n));K=[None]*(N+1);R=[None]*(N+1)
    Phi=X
    for t in range(N,0,-1):
        Ct=C[t+1];Bt=(1-al**(N-t+1))*I;W=P@Ct@P
        # quad in (m,z,d)
        T=np.zeros((2*n,3*n));T[:n,:n]=I;T[n:,n:2*n]=A;T[n:,2*n:]=B
        Q=T.T@Phi@T;J=np.hstack([np.zeros((n,n)),F,L]);Q+=J.T@W@J
        Q[:n,2*n:]+=Bt;Q[2*n:,:n]+=Bt;Q[2*n:,2*n:]-=H[t-1]
        R[t]=-Q[2*n:,2*n:];K[t]=np.linalg.solve(R[t],Q[2*n:,:2*n]);Phi=Q[:2*n,:2*n]+K[t].T@R[t]@K[t];C[t]=Phi[:n,:n]
    return P,H,C,K,R,Phi,A,B,F,L
n,N=3,12
for al,rh,h in((.8,.5,6),(.5,.8,6),(.9,.9,3)):
    P,H,C,K,R,Phi,A,B,F,L=setup(n,N,al,rh,1.,h)
    piv=min(np.linalg.eigvalsh(r).min() for r in R[1:]);z=rng.normal(size=n)*.3;z0=z
    lhs=0;S=np.linalg.inv(P);Ps=P;Am=np.zeros((n,n));rhs=np.trace(np.zeros(1).reshape(1,1))+np.r_[np.zeros(n),z]@Phi@np.r_[np.zeros(n),z]
    for t in range(1,N+1):
        d=rng.normal(size=n)*.7;Km,Kz=K[t][:,:n],K[t][:,n:];e=d-Kz@z
        lhs-=d@H[t-1]@d;rhs-=e@R[t]@e+np.trace(Km.T@R[t]@Km@(P-Ps))
        q=F@z+L@d;z=A@z+B@d;Am+=np.outer(q,q);Ps=np.linalg.inv(S+Am)
        rhs-=np.trace((C[t+1]-C[t+2])@(P@Am@P-(P-Ps)))
    # feedback d=K+nonlinear bit
    M=200000;Lc=np.linalg.cholesky(P);g=rng.normal(size=(M,n))@Lc.T;Z=np.tile(z0,(M,1));m=np.zeros((M,n));PP=np.tile(P,(M,1,1));AA=np.zeros((M,n,n));l=np.zeros(M);r=np.full(M,rhs*0+np.r_[np.zeros(n),z0]@Phi@np.r_[np.zeros(n),z0])
    for t in range(1,N+1):
        k=np.hstack([m,Z])@K[t].T;d=k+.4*np.tanh(m[:,::-1])+.2
        Bt=1-al**(N-t+1);l+=2*Bt*(m*d).sum(1)-np.einsum('ij,jk,ik->i',d,H[t-1],d)
        e=d-k;r-=np.einsum('ij,jk,ik->i',e,R[t],e)
        q=Z@F+d@L;Z=Z@A+d@B;Pq=np.einsum('ijk,ik->ij',PP,q);v=1+(q*Pq).sum(1)
        y=(q*g).sum(1)+rng.normal(size=M);m=m+Pq*((y-(q*m).sum(1))/v)[:,None];PP=PP-Pq[:,:,None]*Pq[:,None,:]/v[:,None,None]
        AA+=q[:,:,None]*q[:,None,:];D=P@AA@P-(P-PP);r-=np.einsum('jk,ikj->i',C[t+1]-C[t+2],D)
    df=l-r
    print(al,rh,'min pivot %.3f'%piv,'open loop %.8f %.8f'%(lhs,rhs),'| feedback %.4f %.4f diff %.4f +- %.4f'%(l.mean(),r.mean(),df.mean(),df.std()/M**.5))

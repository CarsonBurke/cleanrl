"""Uniform belief over the operator-norm ball of linear bodies (no landing noise): worth to all orders, and the write of one row."""
import numpy as np
g=np.random.default_rng(2);r=3;k=r+1;m=r+k+1;n=10**6
A=g.normal(size=(r,r));A*=.6/np.linalg.norm(A,2);b=g.normal(size=r)
Lc=np.linalg.cholesky((lambda Q:Q@Q.T/r+.3*np.eye(r))(g.normal(size=(r,r))))
Ls=np.linalg.cholesky((lambda Q:Q@Q.T/k+.3*np.eye(k))(g.normal(size=(k,k))))
def draw(n,d):                                   # first d rows, k columns, of a Haar orthogonal (d+k+1)-matrix
    G=g.normal(size=(n,d,d+k+1));return np.linalg.solve(np.linalg.cholesky(G@G.transpose(0,2,1)),G[:,:,:k])
def worth(S,Sig,N,m,K=128,rho=.8):
    s,T=Sig[1:,0],Sig[1:,1:];I=np.eye(r);out=np.zeros((K,r),complex)
    for i,z in enumerate(rho*np.exp(2j*np.pi*np.arange(K)/K)):
        R=np.linalg.inv(I-z*A);U=R@S@R.T;q=s+z*T@R@b;W=U;f=R@b;w=1.
        for j in range((N-2)//2+1):
            w/=m+2*j;f=f+z**(2*j+1)*w*W@q;W=U@(2*(j+1)*T@W+np.trace(T@W)*I)
        out[i]=f
    c=np.fft.fft(out,axis=0)/K/rho**np.arange(K)[:,None];return c[:N].sum(0).real
u=draw(n,r);print('uniform on the ball: max norm',np.linalg.norm(u[:20000],2,axis=(1,2)).max().round(4))
for c in(.4,.8):
    L=c**.5*Lc;X=np.einsum('ij,njk,lk->nil',L,u,Ls)
    for N in(5,20):
        t=np.zeros((n,r))
        for _ in range(N):t=b+X[:,:,0]+np.einsum('nij,nj->ni',A+X[:,:,1:],t)
        print(c,N,'sim',t.mean(0).round(4),'+-',(t.std(0).max()/n**.5).round(4),'formula',worth(L@L.T,Ls@Ls.T,N,m).round(4),'pair-order only',worth(L@L.T,Ls@Ls.T,3,m).round(4))
# reference independent of the Haar route: rejection from the cube, for the ball itself
B=g.uniform(-1,1,size=(4*10**6,2,2));B=B[np.linalg.norm(B,2,axis=(1,2))<=1]
y=(B[:,0]**2).sum(1);v=(np.arange(10**5)+.5)/10**5;p=(1-v)**.5;p/=p.sum()
print('2x2 by rejection: h cdf',[(y<a).mean().round(4) for a in(.1,.3,.6)],'law',[p[v<a].sum().round(4) for a in(.1,.3,.6)],'E U11^2',(B[:,0,0]**2).mean().round(4),'law',1/5)
w0=np.array([.6,.3]);nr=np.linalg.norm(B[:,0]-w0,axis=1)<.05;c=np.einsum('ni,nj->ij',B[nr,1],B[nr,1])/nr.sum()
print('row write: kept',nr.sum(),'cov of the other row',c.round(4).tolist(),'law',((np.eye(2)-np.outer(w0,w0))/4).round(4).tolist())

"""Uniform-in-an-ellipsoid belief over a noiseless linear body: worth to all orders, and the write of one row."""
import numpy as np
g=np.random.default_rng(1);r=3;k=r+1;m=r*k;n=2*10**6
A=g.normal(size=(r,r));A*=.6/np.linalg.norm(A,2);b=g.normal(size=r)
Lc=np.linalg.cholesky((lambda Q:Q@Q.T/r+.3*np.eye(r))(g.normal(size=(r,r))))   # shape over features
Ls=np.linalg.cholesky((lambda Q:Q@Q.T/k+.3*np.eye(k))(g.normal(size=(k,k))))   # shape over (pay, landing)
def ball(n,m): x=g.normal(size=(n,m));return x*(g.random(n)**(1/m)/np.linalg.norm(x,axis=1))[:,None]
def worth(S,Sig,N,uniform,K=128,rho=.8):
    s,T=Sig[1:,0],Sig[1:,1:];I=np.eye(r);out=np.zeros((K,r),complex)
    for i,z in enumerate(rho*np.exp(2j*np.pi*np.arange(K)/K)):
        R=np.linalg.inv(I-z*A);U=R@S@R.T;q=s+z*T@R@b;W=U;f=R@b;w=1.
        for j in range((N-2)//2+1):
            if uniform:w/=m+2*j+2
            f=f+z**(2*j+1)*w*W@q;W=U@(2*(j+1)*T@W+np.trace(T@W)*I)
        out[i]=f
    c=np.fft.fft(out,axis=0)/K/rho**np.arange(K)[:,None];return c[:N].sum(0).real
u=ball(n,m).reshape(n,r,k)
for c in(1.,2.5):
    L=c**.5*Lc;X=np.einsum('ij,njk,lk->nil',L,u,Ls)
    for N in(5,20):
        t=np.zeros((n,r))
        for _ in range(N):t=b+X[:,:,0]+np.einsum('nij,nj->ni',A+X[:,:,1:],t)
        print(c,N,'sim',t.mean(0).round(4),'+-',(t.std(0).max()/n**.5).round(4),'formula',worth(L@L.T,Ls@Ls.T,N,True).round(4))
# one noiseless row x: keep bodies whose output is near the seen one, compare with the closed write
C=Lc@Lc.T;x=g.normal(size=r);S=x@C@x;X=np.einsum('ij,njk,lk->nil',Lc,u,Ls)
e=np.einsum('i,nik->nk',x,X);w=np.linalg.solve(Ls,e.T).T/S**.5;w0=np.array([.5,-.3,.2,.1]);h=w0@w0
near=np.linalg.norm(w-w0,axis=1)<.12;e0=Ls@w0*S**.5
M=np.outer(C@x,e0)/S;C1=(1-h)*(C-np.outer(C@x,C@x)/S);m1=m-k
D=X[near]-np.einsum('i,nk->nik',C@x/S,e[near]);cov=np.einsum('nik,njk->ij',np.einsum('nik,kl->nil',D,np.linalg.inv(Ls).T),np.einsum('nik,kl->nil',D,np.linalg.inv(Ls).T))/near.sum()/k
print('kept',near.sum(),'mean err',np.abs(X[near].mean(0)-M).max().round(4),'\ncov sim',cov.round(4).tolist(),'\ncov law',(C1/(m1+2)).round(4).tolist())
q=[(np.sum(w**2,1)<v).mean() for v in(.1,.3,.6)]
from math import gamma
v=(np.arange(200000)+.5)/200000;p=v**(k/2-1)*(1-v)**((m-k)/2);p/=p.sum();print('h cdf sim',np.round(q,4),'law',[p[v<a].sum().round(4) for a in(.1,.3,.6)])

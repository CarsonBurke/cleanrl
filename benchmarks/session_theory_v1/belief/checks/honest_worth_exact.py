import numpy as np, math
exec(open("benchmarks/session_theory_v1/belief/checks/honest_worth_pair.py").read().split("for c in")[0].replace("n=10**6","n=2*10**6"))
I=np.eye(r)
def exact(S,N,K=128,rho=.8):
    J=(N-2)//2;out=np.zeros((K,r),complex)
    for i,z in enumerate(rho*np.exp(2j*np.pi*np.arange(K)/K)):
        R=np.linalg.inv(I-z*A);U=R@S@R.T;u=R@b;q=s+z*T@u;M=2*U@T
        P=[I.astype(complex)]
        for _ in range(J+1):P.append(P[-1]@M)
        lt=[0]+[np.trace(P[k])/(2*k) for k in range(1,J+2)]     # log det^-1/2 series
        d=[1.+0j]
        for k in range(1,J+1): d.append(sum(m*lt[m]*d[k-m] for m in range(1,k+1))/k)
        f=u.copy();Uq=U@q;v=[P[k]@Uq for k in range(J+1)]
        for j in range(J+1): f=f+z**(2*j+1)*math.factorial(j)*sum(d[j-k]*v[k] for k in range(j+1))
        out[i]=f
    c=np.fft.fft(out,axis=0)/K/rho**np.arange(K)[:,None];return c[:N].sum(0).real
for c in(.004,.016,.03):
    S=c*S0;X=Z*c**.5
    for N in(5,20):
        t=np.zeros((n,r));v=np.zeros(r);p=np.zeros(r);m=np.zeros(r)
        for _ in range(N): v,p=b+A@v+S@p,s+A.T@p+T@v;m=b+A@m;t=b+X[:,:,0]+np.einsum('nij,nj->ni',A+X[:,:,1:],t)
        print(c,N,"sim",np.round(t.mean(0),4),"+-",np.round(t.std(0).max()/n**.5,4),"| exact",np.round(exact(S,N),4),"| pair",np.round(v,4),"| mean body",np.round(m,4))

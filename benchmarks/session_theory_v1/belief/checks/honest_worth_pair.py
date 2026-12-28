import numpy as np
g=np.random.default_rng(3);r=4;n=10**6
A=g.normal(size=(r,r));A*=.9/max(abs(np.linalg.eigvals(A)));b=g.normal(size=r)
q=g.normal(size=(r,r));S0=q@q.T/r;w=g.normal(size=(r+1,r+1));Sg=w@w.T/(r+1);s=Sg[1:,0];T=Sg[1:,1:]
Z=np.einsum('ij,njk,lk->nil',np.linalg.cholesky(S0),g.normal(size=(n,r,r+1)),np.linalg.cholesky(Sg))
for c in(.001,.004,.016):
    S=c*S0;X=Z*c**.5;bb=b+X[:,:,0];AA=A+X[:,:,1:]
    v=np.zeros(r);p=np.zeros(r);m=np.zeros(r);t=np.zeros((n,r));mt=np.zeros((n,r))
    for j in range(1,21):
        v,p=b+A@v+S@p,s+A.T@p+T@v; m=b+A@m
        t=bb+np.einsum('nij,nj->ni',AA,t)
        if j in(5,20):
            d=t-m  # truth minus plug-in, per coordinate
            print(f"c={c} n={j:2d} |honest-plugin|={np.linalg.norm(d.mean(0)):.4f} |honest-pair|={np.linalg.norm(t.mean(0)-v):.4f} mc_err={np.linalg.norm(d.std(0))/n**.5:.4f}  spread of worth={np.linalg.norm(t.std(0)):.3f}")
    B=np.block([[A,S],[T,A.T]]);print("   block radius",round(max(abs(np.linalg.eigvals(B))),3),"plain",round(max(abs(np.linalg.eigvals(A))),3))

"""How fast act-slopes shared by n places are learnt from exact value rows, the level at each place unknown."""
import numpy as np
g=np.random.default_rng(0)
for m in(1,6):
    for gam in(0.,.9,.99,1.):
        for n in(50,1000):
            v=[]
            for _ in range(60):
                D=g.normal(size=(n,m));E=np.zeros((n,m));a=np.zeros(m)
                for i in range(n-1,-1,-1):a=D[i]+gam*a;E[i]=a
                v.append(np.trace(np.linalg.inv(E.T@E))/m)
            f=(m+n*(1-gam))/n**2
            print(f'm={m} gamma={gam} n={n}: variance {np.mean(v):.2e}  law {f:.2e}  ratio {np.mean(v)/f:.2f}  one-row-one-look {1/n:.1e}')

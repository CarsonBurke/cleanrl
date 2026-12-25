"""How many episodes the greedy list of choose_list takes, by random and spiky features. n behaviours, T steps, d features."""
import numpy as np, sys
rng=np.random.default_rng(3)
def spanner(X,d):
    # local search for a largest-volume subset (factor 1.0 swaps)
    import itertools
    U=X; B=[]; R=X.copy()
    for _ in range(d):
        i=int(np.argmax((R**2).sum(1))); B.append(i); q=R[i]/np.linalg.norm(R[i]); R=R-np.outer(R@q,q)
    while True:
        C=X@np.linalg.inv(X[B]); m=np.abs(C); i,j=np.unravel_index(m.argmax(),m.shape)
        if m[i,j]<=1+1e-9: return B,C
        B[j]=i
def count(F,d,T,n):
    X=F.reshape(n*T,d); B,C=spanner(X,d); C=C.reshape(n,T,d); Q=np.eye(d); L=0
    while True:
        P=np.linalg.inv(Q); t=np.einsum('nhi,ij,nhj->n',C,P,C); b=int(t.argmax())
        if t[b]<=1: return d+L
        Q+=C[b].T@C[b]; L+=1
def bound(d,T):
    L=0
    while d*np.log2(1+(L+1)*T)>=L+1: L+=1
    return d+L
for d,T,n in [(4,10,500),(8,10,500),(8,100,300),(16,100,300),(16,1000,100)]:
    r=[]
    for kind in range(3):
        F=rng.normal(size=(n,T,d))
        if kind==1: F*=10**rng.uniform(-3,0,size=(n,1,1))
        if kind==2: F*=(rng.random((n,T,1))<1.5/T)*10**rng.uniform(-2,0,size=(n,1,d))
        r.append(count(F,d,T,n))
    print(f"d {d} T {T}: greedy list normal {r[0]}, uneven sizes {r[1]}, rare features {r[2]}; bound {bound(d,T)}; T d^2 = {T*d*d}",flush=True)

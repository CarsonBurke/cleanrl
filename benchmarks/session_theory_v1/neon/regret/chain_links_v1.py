"""Item 315: first cause of a k-link noisy chain, sought from the final pay or by one-turn fits passed back. Exact small body, no learning run."""
import numpy as np
rng=np.random.default_rng(5)
def one(k,b,r,n):
    pi=[rng.permutation(b) for _ in range(k)];jk=rng.integers(b)
    S=[rng.integers(0,2,(n,b))*2-1]
    for t in range(k):S.append(S[-1][:,pi[t]]*np.where(rng.random((n,b))<(1+r)/2,1,-1))
    j=[0]*(k+1);j[k]=jk
    for t in range(k-1,-1,-1):j[t]=pi[t][j[t+1]]
    Y=S[k][:,jk];direct=np.argmax(S[0].T@Y)==j[0]
    # worth fitted backward by one-turn least squares on all wires (rows only, no stages, linear in the shown signs)
    V=Y.astype(float)
    for t in range(k-1,-1,-1):
        w,*_=np.linalg.lstsq(S[t+1].astype(float),V,rcond=None) if t==k-1 else (w,)
        V=S[t+1]@w;w,*_=np.linalg.lstsq(S[t].astype(float),V,rcond=None)
    return direct,np.argmax(w)==j[0]
for k in (2,4,8,12):
    for n in (100,400,1600):
        a=np.mean([one(k,16,.5,n) for _ in range(100)],0);print(f"k {k} lives {n}: first cause found from final pay {a[0]:.2f}, link by link {a[1]:.2f}   (r^k {.5**k:.4f})",flush=True)

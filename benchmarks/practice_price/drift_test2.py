import sys; sys.path.insert(0,"/var/tmp/infogain/check"); from price_replay2 import *
# raw stretch pay = want effect + a*own + b*life + c*before + d*before/L ; steps-weighted; other 33 wants, after 100k; bootstrap over wants
for run in ("v1","v3_full","v4","v5","v7","v8"):
    R,_=records(run); X=[]
    for k in range(34):
        r=R[k]; r=r[r[:,3]>100000]
        if k==1 or len(r)<6: continue
        Z=np.c_[r[:,0],r[:,3]/1e5,r[:,5],r[:,5]/r[:,1]/10,r[:,2]]; w=r[:,1]; Z=(Z-(w[:,None]*Z).sum(0)/w.sum())*np.sqrt(w)[:,None]; X.append(Z)
    f=lambda A,c:np.linalg.lstsq(A[:,c],A[:,4],rcond=None)[0]; rng=np.random.default_rng(0)
    for name,c in (("no control",[0,1]),("control speed before",[0,1,2,3])):
        A=np.concatenate(X); b=np.array([f(np.concatenate([X[i] for i in rng.integers(len(X),size=len(X))]),c) for _ in range(1000)]); m=f(A,c); q=np.percentile(b,[5,95],0)
        print(f"{run:8s}{name:22s} wants {len(X):2d} stretches {len(A):4d} | per own practice {m[0]:+.2f} [{q[0,0]:+.2f} {q[1,0]:+.2f}] | per 100k of life {m[1]:+.2f} [{q[0,1]:+.2f} {q[1,1]:+.2f}]"+(f" | before {m[2]:+.2f} short {m[3]:+.2f}" if len(c)>2 else ""))
    # stretches entered from a standstill (episode start): the cleanest control

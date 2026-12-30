# Astra's score G = sum_t c_t * range(Q - T*Q at time t), c_t = 2^t or 1, on random finite lives with known row means and full coverage.
# Descent: fix the greedy act at each landing (upper bound on G, tight at the present weights), solve the LP, repeat. Rival: exact least squares
# re-solve (evaluate greedy, uniform row weights). argv: err (error of the class against Q*, relative), m (steps of a life), d,
# u: rows are visited with frequencies 10^(-u*uniform); only least squares looks at frequencies
import numpy as np, sys
from scipy.optimize import linprog
err=float(sys.argv[1]); m=int(sys.argv[2]); d=int(sys.argv[3]); u=float(sys.argv[4]); nS,nA=6,3; r=np.random.default_rng(1)
def life():
    P=r.dirichlet(.3*np.ones(nS),(m,nS,nA)); R=r.standard_normal((m,nS,nA)); Q=np.zeros((m,nS,nA)); V=np.zeros(nS)
    for t in range(m-1,-1,-1): Q[t]=R[t]+P[t]@V; V=Q[t].max(1)
    F=r.standard_normal((m,nS,nA,d)); F[...,0]=Q/Q.std()                      # Q* in the class
    if err: F[...,0]+=err*r.standard_normal(Q.shape)
    return P,R,F,10**(-u*r.random((m,nS*nA)))
def pay(P,R,q):
    V=np.zeros(nS); W=np.zeros(nS); rnd=np.zeros(nS)
    for t in range(m-1,-1,-1):
        a=q[t].argmax(1); i=np.arange(nS); W=R[t][i,a]+P[t][i,a]@W; V=(R[t]+P[t]@V).max(1); rnd=(R[t]+P[t]@rnd).mean(1)
    return (V-W).mean()/(V-rnd).mean()
def score(P,R,q,c):
    return sum(c[t]*np.ptp(q[t]-R[t]-(P[t]@q[t+1].max(1) if t<m-1 else 0)) for t in range(m))
def step(P,R,F,w,c):
    q=F@w; nv=d+2*m+(m-1)*nS; A=[];b=[]
    for t in range(m):
        X=F[t].reshape(-1,d); k=len(X)
        U=np.zeros((k,nv)); U[:,:d]=X; U[:,d+t]=-1                               # Q - r - E Q'(greedy) <= U
        L=np.zeros((k,nv)); L[:,:d]=-X; L[:,d+m+t]=1                             # Q - r - E v' >= L
        if t<m-1:
            a=q[t+1].argmax(1); U[:,:d]-=P[t].reshape(k,nS)@F[t+1][np.arange(nS),a]; j=d+2*m+t*nS; L[:,j:j+nS]=P[t].reshape(k,nS)
            for s in range(nS):
                Z=np.zeros((nA,nv)); Z[:,:d]=F[t+1][s]; Z[:,j+s]=-1; A.append(Z); b.append(np.zeros(nA))
        A+= [U,L]; b+=[R[t].ravel(),-R[t].ravel()]
    co=np.r_[np.zeros(d),c,-c,np.zeros((m-1)*nS)]
    o=linprog(co,np.vstack(A),np.concatenate(b),bounds=(None,None),method='highs'); return o.x[:d] if o.status==0 else w
def lsq(P,R,F,w,H):
    q=F@w; A=np.zeros((d,d)); b=np.zeros(d)
    for t in range(m):
        X=F[t].reshape(-1,d); Y=X.copy()
        if t<m-1: Y-=P[t].reshape(-1,nS)@F[t+1][np.arange(nS),q[t+1].argmax(1)]
        A+=(X.T*H[t])@Y; b+=(X.T*H[t])@R[t].ravel()
    return np.linalg.lstsq(A,b,rcond=None)[0]
res={k:[] for k in('2^t','flat','least squares')}; left={k:0 for k in res}; its=[]
K=30
for _ in range(K):
    P,R,F,H=life(); w0=r.standard_normal(d)
    for k in res:
        w=w0.copy(); c=2.**np.arange(m) if k=='2^t' else np.ones(m)
        if k=='least squares':
            for i in range(60): w=lsq(P,R,F,w,H)
        else:
            g=score(P,R,F@w,c)
            for i in range(60):
                w1=step(P,R,F,w,c); g1=score(P,R,F@w1,c)
                if g1>g-1e-7*max(1,g): break
                w,g=w1,g1
            if g>1e-5: left[k]+=1
            if k=='2^t': its.append(i)
        res[k].append(pay(P,R,F@w))
print(f'err {err} m {m} d {d} uneven {u}, share of (best - random) pay lost, {K} lives:',' | '.join(f'{k}: median {np.median(v):.3f} worst {np.max(v):.3f} >1%: {np.mean(np.array(v)>.01):.2f} score left {left[k]}' for k,v in res.items()),'| steps',np.median(its),flush=True)

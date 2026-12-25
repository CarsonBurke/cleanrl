"""Exact library sizes in small cases. K skills. Skill i loses 1 for its first c_i practices and 0 afterwards (c_i may be infinite). c_i independent, prior not told to the agent.
Before the first free practice every agent sees only losses, so an agent is a sequence in K^N. After it, it stays with that skill.
A library covers a prior at factor C if one member has expected loss <= C * least + add. Priors: a finite set, so the size found is a lower bound for all priors."""
import numpy as np, itertools, sys
from scipy.optimize import milp, LinearConstraint, Bounds, linprog
from scipy.sparse import csr_matrix, hstack
K,N,nrand=map(int,sys.argv[1:4]); rng=np.random.default_rng(7)
seqs=np.array(list(itertools.product(range(K),repeat=N)))
cnt=np.zeros((len(seqs),N,K),int)  # practices before episode t
for t in range(1,N): cnt[:,t]=cnt[:,t-1]; cnt[np.arange(len(seqs)),t,seqs[:,t-1]]+=1
# expected loss = sum_t P(no free practice in episodes 0..t) ; free by t iff c_i <= max count at which i was practised = (practices of i up to and with t) - 1
upto=cnt+(seqs[:,:,None]==np.arange(K))  # practices up to and with t
def losses(F):  # F[p,i,n]=P(c_i >= n), n=0..N ; P(not free after n practices)=P(c_i >= n) as counts 0..n-1 were tried
    out=np.ones((F.shape[0],len(seqs),N))
    for i in range(K): out*=F[:,i][:,upto[:,:,i]]
    return out.sum(2)
def laws():
    g=[0,.1,.5,.9,1.] if K==2 else [0,.1,.5,1.]
    L=[]
    pts=list(range(N))
    for a,b in itertools.combinations(pts,2):
        for p in g:
            for q in g:
                w=np.zeros(N+1); w[a]=p; w[b]=(1-p)*q; w[N]=(1-p)*(1-q); L.append(w)
    return np.unique(np.round(np.array(L),6),axis=0)
La=laws(); idx=np.array(list(itertools.product(range(len(La)),repeat=K)))
if len(idx)>60000: idx=idx[rng.choice(len(idx),60000,replace=False)]
W=La[idx]
R=rng.dirichlet(np.full(N+1,.15),size=(nrand,K)); W=np.concatenate([W,R])
# certain skills: skill i needs c, others never
cert=[]
for i in range(K):
    for c in range(N): 
        w=np.zeros((K,N+1)); w[:,N]=1; w[i]=0; w[i,c]=1; cert.append(w)
W=np.concatenate([W,np.array(cert)])
F=np.concatenate([np.ones(W.shape[:2]+(1,)),1-np.cumsum(W,2)[:,:,:N]],2).clip(0,1)
L=np.concatenate([losses(F[i:i+2000]) for i in range(0,len(F),2000)])
opt=L.min(1)
def size(C,add):
    ok=L<=C*opt[:,None]+add+1e-9
    ok=np.unique(ok,axis=0); 
    # keep minimal rows only
    order=np.argsort(ok.sum(1)); keep=[]
    for r in order:
        v=ok[r]
        if len(keep)<4000 and not any((k<=v).all() for k in keep): keep.append(v)
    A=csr_matrix(np.array(keep,float))
    s=milp(np.ones(len(seqs)),constraints=LinearConstraint(A,1,np.inf),integrality=1,bounds=Bounds(0,1),options=dict(time_limit=120))
    return (int(round(s.fun)) if s.fun is not None else None, s.status, len(keep))
print("K",K,"N",N,"agents",len(seqs),"priors",len(W))
for add in (0,K-1):
    for C in (1,1.1,1.25,1.5,2,2.5,3):
        n,st,k=size(C,add); print(f"  add {add} factor {C}: library {n} {'exact for these priors' if st==0 else 'time limit'}",flush=True)
# one agent: least worst factor (loss-add)/opt, without and with lots, additive K-1
m=opt>1e-9; X=((L-(K-1))/np.where(m,opt,1)[:,None])[m]
det=X.max(0).min()
best=np.argsort(-X.min(1))
keep=np.unique(np.round(X,9),axis=0)
if len(keep)>20000: keep=keep[np.argsort(-keep.mean(1))[:20000]]
A=np.hstack([keep,-np.ones((len(keep),1))]); r=linprog(np.r_[np.zeros(len(seqs)),1],A_ub=A,b_ub=np.zeros(len(keep)),A_eq=np.r_[np.ones(len(seqs)),0][None],b_eq=[1],bounds=[(0,None)]*len(seqs)+[(None,None)])
print(f"  one agent, additive {K-1}: worst factor {det:.4f} without lots, {r.fun:.4f} with lots (on these priors)")

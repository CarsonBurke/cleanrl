# Actor and worth on one objective, both moving a little every step (row means known, everything covered, table actor in logits).
#   J(Q,pi) = mean Q(row) + mean over places of Q(place,pi) + 2*mean(h)*max_row (r + E Q(next,pi) - Q)      worth down, actor up.
# argv 4: weight of the place term in the ACTOR step only (1 = exact gradient of J; the first version used 10). argv 5: 0-4, two of ten lives.
# Actor step size fixed at 3, logits kept above -40.
# Plain averaged subgradient on Q (rate c/sqrt(t)), gradient on the logits. argv: err, m, seed-block. Reports loss of the greedy act of the
# averaged worth and of the actor itself, against exact least-squares re-solving with uneven counts, same worlds as span_descent_check_v1.
import numpy as np, sys
err=float(sys.argv[1]); m=int(sys.argv[2]); d=8; nS,nA=6,3; r=np.random.default_rng(1); T=60000; use=sys.argv[3]=='1'; k0=float(sys.argv[4]); blk=int(sys.argv[5])
def life():
    P=r.dirichlet(.3*np.ones(nS),(m,nS,nA)); R=r.standard_normal((m,nS,nA)); Q=np.zeros((m,nS,nA)); V=np.zeros(nS)
    for t in range(m-1,-1,-1): Q[t]=R[t]+P[t]@V; V=Q[t].max(1)
    F=r.standard_normal((m,nS,nA,d)); F[...,0]=Q/Q.std()
    if err: F[...,0]+=err*r.standard_normal(Q.shape)
    return P,R,F
def pay(P,R,p):
    V=W=U=np.zeros(nS)
    for t in range(m-1,-1,-1):
        W=(p[t]*(R[t]+P[t]@W)).sum(1); U=(R[t]+P[t]@U).mean(1); V=(R[t]+P[t]@V).max(1)
    return (V-W).mean()/(V-U).mean()
out=[]
for life_no in range(10):
    P,R,F=life(); w=r.standard_normal(d)
    if life_no%5!=blk: continue
    g=np.zeros((m,nS,nA)); avg=0*w; H=(m+1)/2; tot=0; X=F.reshape(m,nS*nA,d)
    for t in range(T):
        p=np.exp(g-g.max(-1,keepdims=True)); p/=p.sum(-1,keepdims=True); Q=F@w
        Qp=(p*Q).sum(-1); ex=R-Q; ex[:-1]+=np.einsum('tsak,tk->tsa',P[:-1],Qp[1:])
        j=np.unravel_index(ex.argmax(),ex.shape); Fp=(p[...,None]*F).sum(2)
        gw=F.mean((0,1,2))+use*Fp.mean((0,1)); land=np.zeros((m,nS))
        if j[0]<m-1: land[j[0]+1]=P[j]
        k=(1+use)*H; gw=gw+k*(land.ravel()@Fp.reshape(-1,d)-F[j])
        w=w-.3/np.sqrt(t+1)*gw/np.linalg.norm(gw); g=np.maximum(g+3*p*(Q-Qp[...,None])*(use*k0/(m*nS)+k*land[...,None]),-40+0*g)
        if t>T//2: avg=avg+w; tot+=1
    q=F@(avg/tot); gr=np.eye(nA)[q.argmax(-1)]; out.append((pay(P,R,gr),pay(P,R,p)))
for a in out: print(err,m,int(use),k0,'%.4f %.4f'%a,flush=True)

"""rule that reckons with the last loss seen (campaign_seen_four), on surprises: true loss vs Bayes, and the bound 4(opt + sum b)"""
import random,sys
from solve import *
from t3 import surprise
def run(w,y,g,b,D,N,e=True):
    K=len(y);M=len(w)
    f=[[[b[i]]*M]+[list(g[i][min(k,D)]) for k in range(D+1)] for i in range(K)]   # cap D+1
    y2=[[y[i][min(k,D)] for k in range(D+2)] for i in range(K)]
    s=tape(w,y2,f,D+1); t=tape(w,y,g,D); opt=t.bayes(t.start,N)
    tot=0; P={}
    for o in range(M):
        H=((0,)*K,tuple(range(M))); A=None
        for t_ in range(N):
            n=N-t_; a=None if A is None else A.get((H,n))
            if a is None:
                if (H,n) not in P: P[H,n]=s.price(H,n,e)[1]
                A=P[H,n]; a=A['root']
            c,m=H;k=c[a]; tot+=w[o]*g[a][min(k,D)][o]
            H=(c[:a]+(min(k+1,D+1),)+c[a+1:],tuple(q for q in m if y2[a][k][q]==y2[a][k][o]))
    return tot,opt
if __name__=='__main__':
    for J in (1,2,3,4,5):
        w,y,g=surprise(J); 
        # what is shown must tell the loss: show the loss itself as well
        y=[[[(y[i][k][o],g[i][k][o]) for o in range(J+1)] for k in range(2)] for i in range(J+1)]
        b=[max(max(r) for r in g[i]) for i in range(J+1)]; N=16*2**J
        t,o=run(w,y,g,b,1,N); print('surprise',J,N,'last-seen rule/bayes',float(t/o),'bound/bayes',float(4*(o+sum(b))/o),flush=True)
    r=random.Random(5); W=0;Wb=0
    for it in range(1500):
        K,M,D,N=r.randint(2,4),r.randint(3,7),r.randint(1,2),r.randint(2,8)
        w=[Fr(r.choice([1,2,3,5])) for _ in range(M)]; s=sum(w); w=[a/s for a in w]
        g=[[[Fr(r.choice([0,0,1,2,4])) for _ in range(M)] for _ in range(D+1)] for _ in range(K)]
        y=g; b=[max(max(q) for q in g[i]) for i in range(K)]
        t,o=run(w,y,g,b,D,N); assert t<=4*(o+sum(b))
        if o>0: W=max(W,t/o)
        if o+sum(b)>0: Wb=max(Wb,t/(o+sum(b)))
    print('random surprises: worst rule/bayes',float(W),'worst rule/(bayes+sum b)',float(Wb))

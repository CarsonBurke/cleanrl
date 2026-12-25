import random
from t5 import run
from solve import *
r=random.Random(5); W=0;Wb=0
for it in range(1500):
    K,M,D,N=r.randint(2,4),r.randint(3,6),r.randint(1,2),r.randint(2,7)
    w=[Fr(r.choice([1,2,3,5])) for _ in range(M)]; s=sum(w); w=[a/s for a in w]
    g=[[[Fr(r.choice([0,0,1,2,4])) for _ in range(M)] for _ in range(D+1)] for _ in range(K)]
    b=[max(max(q) for q in g[i]) for i in range(K)]
    t,o=run(w,g,g,b,D,N); assert o<=t<=4*(o+sum(b))
    if o>0: W=max(W,t/o)
    if o+sum(b)>0: Wb=max(Wb,t/(o+sum(b)))
    if it%300==299: print(it+1,'worst rule/bayes',float(W),'worst rule/(bayes+sum b)',float(Wb),flush=True)

"""hill climb for the worst ratio of the price rule with foreseen losses"""
import random,sys,time
from t1 import *
def fl(I): 
    w,y,f=I; return [float(a) for a in w],y,[[[float(v) for v in F] for F in g] for g in f]
def table(I,D):
    w,y,f=I;K=len(y);M=len(w); T=[]
    for i in range(K):
        for k in range(D+1):
            cl={}
            for o in range(M): cl.setdefault(tuple(y[i][j][o] for j in range(k)),[]).append(o)
            for v in cl.values(): T.append((i,k,v))
    return T
seed=int(sys.argv[1]); r=random.Random(seed); t0=time.time(); best=(0,)
while time.time()-t0<float(sys.argv[2]):
    K,M,D,N=r.randint(2,5),r.randint(4,9),r.randint(1,2),r.randint(4,40)
    I=inst(r,K,M,D); cur=None; stale=0
    while stale<250 and time.time()-t0<float(sys.argv[2]):
        w,y,f=I; w=list(w); y=[[list(a) for a in b] for b in y]; f=[[list(a) for a in b] for b in f]
        u=r.random()
        if u<.4: o=r.randrange(M); w[o]*=Fr(r.choice([1,2,3,1]),r.choice([1,2,3,4])); t=sum(w); w=[Fr(a/t).limit_denominator(10**4) for a in w]; t=sum(w); w=[a/t for a in w]
        elif u<.7:
            i,k,v=r.choice(table((w,y,f),D)); a=f[i][k][v[0]]; a=r.choice([Fr(0),a*2,a/2,a+1,a*Fr(5,4),a*Fr(4,5)]); a=min(Fr(a).limit_denominator(1000),Fr(1000))
            for o in v: f[i][k][o]=a
        else:
            i,k,o=r.randrange(K),r.randrange(D),r.randrange(M); y[i][k][o]^=1
            for kk in range(k+1,D+1):
                cl={}
                for o in range(M): cl.setdefault(tuple(y[i][j][o] for j in range(kk)),[]).append(o)
                for v in cl.values():
                    for o in v: f[i][kk][o]=f[i][kk][v[0]]
        if min(w)<=0: continue
        J=(w,y,f); q=0
        for e in (True,False):
            b,g,_=ratio(J,N,D,e)
            if b>0 and g/b>q: q=g/b
        if cur is None or q>=cur:
            stale=stale+1 if cur is not None and q==cur else 0
            cur,I=q,J
        else: stale+=1
    if cur>best[0]: best=(cur,(K,M,D,N)); print(seed,float(cur),(K,M,D,N),I if float(cur)>1.6 else '',flush=True)

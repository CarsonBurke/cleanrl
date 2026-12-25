"""restart: gambles that spoil the weights. Skill i works in the world w.p. p[i] (hidden, independent). A practice of i from fresh weights loses l[i]; if it works the weights 'hold' i (then i is free),
if not they are spoiled to level i: any practice then loses a[i] and shows nothing. Reset costs e, knowledge stays. ratio rule/(opt+e), resets by the rule, resets by the best."""
import random,sys,copy
from solve import *
from t8 import count
def fam(p,l,a,e):
    K=len(p)
    def step(s,i):
        w,k=s; fee=Fr(0)
        if i>=K: i-=K; w='f'; fee=e
        if isinstance(w,int) and w>=0 and w!=i or w=='f' or w==i:
            if w==i: return fee,[(Fr(1),(i,k))]
            up=lambda v:k[:i]+(v,)+k[i+1:]
            if k[i]==1: return fee+l[i],[(Fr(1),(i,k))]
            if k[i]==0: return fee+l[i],[(Fr(1),(~i,k))]
            return fee+l[i],[(q,x) for q,x in((p[i],(i,up(1))),(1-p[i],(~i,up(0)))) if q>0]
        return fee+a[~w],[(Fr(1),(w,k))]
    return Solver(('f',(2,)*K),2*K,step)
def sc(z):
    p,l,a,e,N=z; s=fam(p,l,a,e); o=s.bayes(s.start,N); g=max(s.greedy(s.start,N,b) for b in(True,False)); assert o<=g<=4*(o+e); return (g/(o+e) if o+e>0 else Fr(0)),g,o
def new(r):
    K=r.randint(2,4)
    return [Fr(r.randint(1,8),8) for _ in range(K)],[Fr(r.choice([0,1,2,4,8]),2) for _ in range(K)],[Fr(r.choice([0,1,2,4,8]),2) for _ in range(K)],Fr(r.choice([1,2,4,8]),4),r.randint(3,12)
def mut(z,r):
    p,l,a,e,N=copy.deepcopy(z); i=r.randrange(len(p)); u=r.random()
    if u<.35: p[i]=Fr(min(16,max(0,int(p[i]*16)+r.choice([-3,-1,1,3]))),16)
    elif u<.6: l[i]=max(Fr(0),l[i]+Fr(r.choice([-4,-1,1,4]),4))
    elif u<.8: a[i]=max(Fr(0),a[i]+Fr(r.choice([-4,-1,1,4]),4))
    elif u<.9: e=max(Fr(1,8),e+Fr(r.choice([-4,-1,1,4]),8))
    else: N=min(16,max(2,N+r.choice([-2,-1,1,2])))
    return p,l,a,e,N
if __name__=='__main__':
    r=random.Random(int(sys.argv[1])); W=0
    for _ in range(300): W=max(W,sc(new(r))[0])
    print('random 300: worst rule/(opt+e)',float(W),flush=True)
    for k in range(5):
        z=max((new(r) for _ in range(20)),key=lambda z:sc(z)[0]); v=sc(z)[0]
        for _ in range(500):
            y=mut(z,r); t=sc(y)[0]
            if t>=v: z,v=y,t
        p,l,a,e,N=z; s=fam(*z[:4]); K=len(p); _,g,o=sc(z)
        print('climb',k,'rule/(opt+e)',round(float(v),4),'rule/opt',float(g/o) if o else 'inf','resets',float(count(s,s.start,N,True,lambda i:int(i>=K))),'z',[str(x) for x in p],[str(x) for x in l],[str(x) for x in a],str(e),N,flush=True)
    # many tries: K gambles p=1/4, small loss, spoiled weights lose 1 per episode
    for K in (2,4,6,8):
        for e in (Fr(1,4),Fr(1),Fr(4)):
            N=24; s=fam([Fr(1,4)]*(K-1)+[Fr(1)],[Fr(1,4)]*(K-1)+[Fr(6)],[Fr(1)]*K,e); o=s.bayes(s.start,N); g=s.greedy(s.start,N)
            print('many K',K,'e',float(e),'N',N,'rule',float(g),'opt',float(o),'rule/opt',round(float(g/o),3),'resets',round(float(count(s,s.start,N,True,lambda i:int(i>=K))),3),flush=True)

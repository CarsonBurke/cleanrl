# the agent of every_prior itself: learner with P0=1,S0=0,ell=1,beta=sureness, rule with C=0, floor b=20
import math, random
def life(theta,N,al,e,rng,b=20):
    K=len(theta); n=[0]*K; s=[0.]*K; ld=0.; 
    beta=math.sqrt(K+K*math.log((K+N)/K)+2*math.log(N))
    got=paid=0.; seen=0
    def pick():
        return max(range(K),key=lambda a: s[a]/(1+n[a])+beta/math.sqrt(1+n[a]))
    p=pick(); base=0.
    for t in range(N):
        if (seen+2)*e <= paid+al*(got+e*max(N-t-2,0)):
            fl=(seen+1)%b==0
            a=(seen//b)%K if fl else p
            y=1. if rng.random()<=theta[a] else 0.
            ld+=math.log(1+1/(1+n[a])); n[a]+=1; s[a]+=y; seen+=1; paid+=y; got+=y
            if ld-base>=1: base=ld; p=pick()
        else: got+=e
    return got,seen
rng=random.Random(1); al,e=.5,.5
priors={'uniform':lambda K:[rng.random() for _ in range(K)],
 'one of K pays .9, rest .1':lambda K:(lambda g:[.9 if a==g else .1 for a in range(K)])(rng.randrange(K)),
 'none better than e: uniform[0,.4]':lambda K:[.4*rng.random() for _ in range(K)]}
print("prior K N | told/N ours/N told/ours | time exploring")
for name,f in priors.items():
  for K in (3,10):
    for N,R in ((300,100),(1000,60),(3000,30),(10000,20),(100000,6)):
        T=G=S=0.
        for _ in range(R):
            th=f(K); g,s=life(th,N,al,e,rng); T+=max(max(th),e)*N; G+=g; S+=s
        print(name,K,N,"| %.3f %.3f %.2f | %.2f"%(T/R/N,G/R/N,T/G,S/R/N),flush=True)

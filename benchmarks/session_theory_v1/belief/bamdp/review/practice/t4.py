"""The Lean instance: three skills, common hidden ease (3/4 or 1/4), success shown; loss 0 after two own successes, else 2 after a failure, else 1.
state per skill (min(successes,2), last failed), and successes/failures overall."""
import sys
from solve import *
def make(K,hi,lo,need=2,harm=2):
    pg=Fr(1,2)
    def step(s,i):
        sk,S,F=s; a,bad=sk[i]
        l=0 if a>=need else (harm if bad else 1)
        if a>=need: 
            pass
        g=hi**S*(1-hi)**F; b=lo**S*(1-lo)**F; p=(g*hi+b*lo)/(g+b)
        def nx(ok): return (sk[:i]+((min(a+ok,need),0 if ok else 1) if a+ok<need else (need,0),)+sk[i+1:],S+ok,F+1-ok)
        if a>=need: return Fr(0),[(Fr(1),s)]   # free for ever: what it shows no longer matters
        return Fr(l),[(p,nx(1)),(1-p,nx(0))]
    return Solver((((0,0),)*K,0,0),K,step)
for K,hi,lo,need,harm in [(3,Fr(3,4),Fr(1,4),2,2),(3,Fr(9,10),Fr(1,10),2,4),(2,Fr(3,4),Fr(1,4),3,4)]:
  for N in (2,4,8,12,16):
    s=make(K,hi,lo,need,harm); b=s.bayes(s.start,N); g=[s.greedy(s.start,N,e) for e in (True,False)]
    one=sum(1 for _ in [0]); print(K,hi,lo,need,harm,'N',N,'bayes',round(float(b),4),'price rule/bayes',[round(float(x/b),4) for x in g],flush=True)

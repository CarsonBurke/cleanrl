# how many practices that pay nothing the test allows an earner that starts at nothing. u(k) = U (1 - exp(-k/tau)), lo = u, hi = h U (h = 1: the final level is known exactly).
import numpy as np
def life(N,tau,h,al,new,free=0.):
    u=lambda k: 1-np.exp(-k/tau)
    own=0;debt=0.;got=0.;n=0;first=None;last=None;U=u(N) ; hi=h*U
    for t in range(N):
        lo=u(own+1); left=N-t-1
        if h<0: hi=lo+N*(lo-u(own))   # Incumbent.rising: known only from the last rise
        rhs=al*((got if new else 0)+lo*left)
        if debt+hi<=rhs+1e-12:
            debt+=hi;n+=1; first=t if first is None else first; last=t
        else: got+=u(own+1); own+=1
    alone=sum(u(k+1) for k in range(N))
    return n/N,(first if first is not None else N)/N,(last or 0)/N,got/alone
for al in (.25,.5,1.):
  print("alpha",al,"flat earner: share",al/(1+al))
  for tf in (.05,.2,.5,1.):
    for h in (1.,2.,-1.):
      o=life(4000,tf*4000,h,al,False); k=life(4000,tf*4000,h,al,True)
      print("  tau/N %.2f hi/final %.1f | present test: share %.3f first %.3f last %.3f pay/alone %.2f | test with pay already made: share %.3f first %.3f last %.3f pay/alone %.2f"%((tf,h)+o+k))

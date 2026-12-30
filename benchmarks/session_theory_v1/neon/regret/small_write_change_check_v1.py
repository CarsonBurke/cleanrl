# 481: flag starts up; survives a minus with chance al, a plus never. Reader best for the present writes. Gain per next ending after k signs,
# summed k=1..N-1. Sharp pay (1, 0, safe 3/4) by exact masses against Astra's formula; squared-error pay likewise.
import numpy as np
for q in(.8,.5,.1):
  for N in(6,):
    row=[]
    for al in(.001,.01,.1,.5,1.):
        sh=sq=f1=f2=0
        for k in range(1,N):
            A=q/2;x=(1-q)*2.**-k;u=al**k; live=u*(A+x); lm=u*(A+x/2)               # live mass, and live & next minus
            dead=1-live; dm=.5-lm; best=lambda m,t:max(m,t-m,.75*t)
            sh+=best(lm,live)+best(dm,dead)-.75; f1+=(u*max(A-x,0)+max(u*(3*A+x)-1,0))/4
            sq+=live*(lm/live-.5)**2+dead*(dm/dead-.5)**2; f2+=u*A*A/(4*(A+x)*(1-u*(A+x)))
        assert abs(sh-f1)<1e-12 and abs(sq-f2)<1e-12; row.append('al %.3f: sharp/al %.2e, squared/al %.4f'%(al,sh/al,sq/al))
    print('q',q,'N',N,' | '.join(row))

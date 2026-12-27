# Why the fourth whole rule adds the critic's own slope back. One act, true pay -(c/2)(a-best)^2, critic claims -(h/2)(a-k)^2, k learns slowly at rate e; memory: random-walk filter on (best - now), mean act moves to its best guess each turn, spread s fixed.
# plain: error d = truth - claim. mended: d + claim's slope at the mean act times (a - mean).
import numpy as np
h=1.;s=.1;tau=1.;q=1e-6;T=200_000;B=256
for c in(1.,.5,2.,3.):
    for e in(0.,1e-4):
        o=[]
        for mend in(0,1):
            r=np.random.RandomState(1);best=r.normal(0,.1,B);k=np.zeros(B);m=np.zeros(B);P=.01
            for t in range(T):
                u=s*r.standard_normal(B);x=h*u;gq=-h*(m-k)
                d=(-c*(m-best)-gq)*u+tau*r.standard_normal(B)          # odd part: slope of truth less slope of claim
                if mend:d=d+gq*u
                S=tau**2+s*s*h*h*P;m=m+P*x*d/S;P=P-P*P*s*s*h*h/S+q;k=k+e*(best-k)
                if not mend and np.abs(m).max()>1e3:break
            o.append('%s off by %.3g'%(('plain','mended')[mend],np.sqrt(np.mean((m-best)**2))))
        print('true bend / claimed %.1f, critic learns at %.0e | '%(c,e),' | '.join(o),flush=True)

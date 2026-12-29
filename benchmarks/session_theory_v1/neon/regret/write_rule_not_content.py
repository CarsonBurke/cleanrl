"""Item 223. A (variance v) shown once, B (variance 1) through X=B+noise (variance s2) each turn; state one number.
Greedy cut each turn keeps A for ever. Rule m=A+b*sum X: explained(b^2) is a ratio of two lines, so monotone; better end from t>v s2/(1-v).
Ascend b by the exact slope of explained variance summed over ages 1..H only, then charge the rule for a life of n turns."""
import numpy as np
def ex(q,t,v,s): return (v*v+q*t*t)/(v+q*(t*t+t*s))
g=np.random.default_rng(1)
for v,s in((.25,4.),(.01,100.),(.25,40.)):
    q,t=.3,5; A=g.normal(0,v**.5,10**6); B=g.normal(size=10**6); m=A+q**.5*(t*B+g.normal(0,(t*s)**.5,10**6))
    print(f"v={v} s2={s}: explained at t=5, formula {ex(q,t,v,s):.4f}, drawn {sum((np.mean(m*z)**2) for z in(A,B))/np.mean(m*m):.4f}; single age turns at {v*s/(1-v):.2f}")
    n=np.arange(1,1001); full=v+n/(n+s); print(f"   life 1,000: greedy keeps A, excess {(full-v).sum():.0f}; sum of X {(full-n/(n+s)).sum():.0f}")
    for H in(1,2,3,5,20,40):
        t=np.arange(1,H+1); l=np.log(1e-6)
        for _ in range(20000):
            q=np.exp(l); d=v+q*(t*t+t*s); l=np.clip(l+.5*np.sign((q*(t*t*v-v*v*(t*t+t*s))/d**2).sum())*.01,-14,14)
        print(f"   learnt from ages 1..{H}: b^2={np.exp(l):.2g}  life excess {(full-ex(np.exp(l),n,v,s)).sum():.0f}")

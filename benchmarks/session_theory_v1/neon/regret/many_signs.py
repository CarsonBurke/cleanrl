# d unknown signs, k episodes, delta = s/(2 sqrt k). (a) only the episode's total is seen: r = sum a_j H_j delta + s*noise.
# (b) each sign's own pay is seen, noise s/sqrt d each, delta_b = s/(2 sqrt(d k)). Loss an episode after, against the told body, in units of s/sqrt k.
# Told: (a) genie floor .3085 d ; (b) exactly .3085 sqrt d.
import numpy as np
g=np.random.default_rng(1); s=1.; n=1500
for d in (1,4,16,64):
    k=256; de=s/2/k**.5; la=lb=0
    for _ in range(n):
        H=g.choice([-1,1],d); a=g.choice([-1,1],(k,d))
        r=(a*H).sum(1)*de+s*g.normal(size=k)
        # ridge = posterior mean under a normal prior with variance de^2
        h=np.linalg.solve(a.T@a+np.eye(d)*s*s/de**2,a.T@r)
        la+=2*de*(np.sign(h)!=H).sum()
        db=s/2/(d*k)**.5; m=H*db+s/d**.5*g.normal(size=d)/k**.5
        lb+=2*db*(np.sign(m)!=H).sum()
    u=s/k**.5; print(d,"total only %.2f (floor %.2f)"%(la/n/u,.3085*d),"| own pay seen %.2f (told %.2f)"%(lb/n/u,.3085*d**.5))

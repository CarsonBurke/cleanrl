# the term `jumps` for one followed want whose skill makes a random walk: pay of episode t is s_t * th (feature phi=s_t, theta scalar=1), stay value (N-t) s_t th.
# jump_t = (N-t-1) * step noise. jumps = sum 2 beta width_stale(jump) (mean of the signed part is 0). d features: here 1; beta given.
import numpy as np
def run(N,sig,sd,beta,ell=.1,p=1.,seed=0):
    rng=np.random.default_rng(seed); v=sd**2; s=.5; prec=1/p; Sp=prec; w=0; luck=[];ph=[];main=0
    for t in range(N):
        d=sig*rng.standard_normal(); j=(N-t-1)*d; w+=2*beta*abs(j)/np.sqrt(Sp); main+=2*beta*abs(s)/np.sqrt(Sp)
        luck.append(beta*j/np.sqrt(Sp)*np.sign(s))
        prec+=s*s/v; 
        if np.log(prec/Sp)>=ell: Sp=prec; ph.append(t)
        s=np.clip(s+d,0,1)
    b=[0]+[x+1 for x in ph if x+1<N]; seg=np.add.reduceat(luck,b)
    return w,main,sum(luck),np.maximum(0,-seg[:-1]).sum() if len(seg)>1 else 0,len(ph)
for N in (1000,10000):
  for sd in (.1,.3):
    for sig in (.001,.003,.01,.03):
      r=np.array([run(N,sig,sd,6.,seed=i) for i in range(40)]); m=r.mean(0); s=r.std(0)
      print(f"N={N} pay noise {sd} growth noise/episode {sig}: jumps/(N c) {m[0]/N:.2f} | luck instead: sd of its sum {s[2]/N:.3f} N, lost once per phase {m[3]/N:.3f} N, phases {m[4]:.0f}")

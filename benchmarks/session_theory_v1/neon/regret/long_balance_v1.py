"""347: is the world changing at all?  One number followed through luck (x=1, luck 1), change d a row.  Excess squared error over a reader told d and the luck, summed over a life.
short: 343's S,J,U read as if certain.  long: Astra's three more numbers (running average, Q, L) and its belief (7) averaged over what d may be, LongBalance.lean.  point: the same statistic D read as if certain.
Guess before running: at d=0 short grows about T^.75, long and point like log T; at steady change all three like log T; long under short everywhere at 30000."""
import numpy as np
T,n0=30000,2000; g=np.random.default_rng(1)
G=np.concatenate([[0],np.geomspace(1e-9,1,61)])                                            # grid for the belief's integral, as shares of s
wq=np.zeros(62); wq[1:-1]=(G[2:]-G[:-2])/2; wq[0]=G[1]/2; wq[-1]=(G[-1]-G[-2])/2
import sys
for d in [float(sys.argv[1])]:
    n=n0; th=g.normal(size=n); ks=("told","short","point","long"); m={k:np.zeros(n) for k in ks}; p={k:np.ones(n) for k in ks}; R={k:np.zeros(n) for k in ks}; out=[]
    S=np.zeros(n);J=np.zeros(n);old=np.zeros(n);v=np.zeros(n);av=np.zeros(n);Q=np.zeros(n);L=np.zeros(n); sd=np.zeros(n); sr=np.ones(n); pd=sd.copy(); pr=sr.copy()
    for t in range(1,T+1):
        y=th+g.normal(size=n)
        if t<=3 or True:
            for k,dd,r in (("told",d,1.),("short",sd,sr),("point",pd,pr)):
                q=p[k]+(dd if t>1 else 0); K=q/(q+r); m[k]=m[k]+K*(y-m[k]); p[k]=q*r/(q+r)
            if t<=2: q=p["long"]; K=q/(q+1); p["long"]=q/(q+1)
            else:
                ds=s[:,None]*G; lw=-ds/np.maximum(Dl,1e-12)[:,None]-(t-1)*(ds-b[:,None])**2/(4*s[:,None]**2); w=np.exp(lw-lw.max(1,keepdims=True))*wq; w/=w.sum(1,keepdims=True)
                r=(s[:,None]-ds)/2+1e-12; q=p["long"][:,None]+ds; kk=q/(q+r); K=(w*kk).sum(1); p["long"]=(w*kk*r).sum(1)
            m["long"]=m["long"]+K*(y-m["long"])
        for k in ks: R[k]+=(m[k]-th)**2
        de=y-old; old=y; S+=de**2; J+=de*v; v=de                                              # x=1: the projection is the last answer
        a=(y-av)/t; o2=(t-1)*t*(2*t-1)/6; Q=Q-2*a*L+a*a*o2; L=L-a*o2; av=av+a                      # B_t=0 closes the new term
        s=S/t; b=(S+2*J)/t; Dl=180*Q/((t*t-1)*(2*t*t+7)) if t>1 else np.ones(n)
        sr=np.clip(-J/t,.01*s,s/2); sd=np.maximum(s-2*sr,0); pd=np.minimum(Dl,s); pr=np.maximum((s-pd)/2,.01*s)
        if t in (300,3000,30000): out.append(" ".join(f"{k} {(R[k]-R['told']).mean():.2f}±{(R[k]-R['told']).std()/n**.5:.2f}" for k in ks[1:]))
        th=th+d**.5*g.normal(size=n)
    print(f"d {d}: told {R['told'].mean():.1f} | "+" | ".join(out),flush=True)

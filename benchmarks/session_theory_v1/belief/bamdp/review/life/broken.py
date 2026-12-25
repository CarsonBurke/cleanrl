# the rule of BamdpLifeList in a static world with noise: true loss, main term, sum of broken promises.
import numpy as np, sys
def run(N,q,sd,p,ell,seed,beta_fixed=None):
    K=len(q); rng=np.random.default_rng(seed); v=sd**2
    n=np.zeros(K); s=np.zeros(K)           # orthogonal features: independent posteriors, prior mean m0
    m0=.5; prec0=1/p; c=max(q)-min(q); a=int(np.argmax(q))
    room=K*np.log(1+N*p/(K*v)); beta=np.sqrt(((q-m0)**2).sum()/p+room+2*np.log(20)) if beta_fixed is None else beta_fixed
    prec=np.full(K,prec0); mean=np.full(K,m0); 
    Sp=prec.copy(); Sm=mean.copy(); ld=0.; tau=0; loss=0; br=0; main=0; phases=0; b2=0
    t=0
    idx=Sm+beta/np.sqrt(Sp); w=int(np.argmax(idx))
    # within a phase the followed want is constant (static wants), so whole phases are simulated at once
    while t<N:
        # episodes until log det falls by ell: log(prec_w'/Sp_w) >= ell
        need=int(np.ceil((np.exp(ell)-1)*Sp[w]*v)); need=max(need,1); m=min(need,N-t)
        y=q[w]*m+sd*np.sqrt(m)*rng.standard_normal()
        newp=prec[w]+m/v; mean[w]=(mean[w]*prec[w]+y/v)/newp; prec[w]=newp
        loss+=m*(q[a]-q[w]); main+=2*beta*m/np.sqrt(Sp[w])
        t+=m
        if m==need:
            phases+=1
            U=(N-t)*(Sm[w]+beta/np.sqrt(Sp[w])); V=(N-t)*q[a]
            br+=min(m*c,U-V)
            Sp=prec.copy(); Sm=mean.copy(); idx=Sm+beta/np.sqrt(Sp); w=int(np.argmax(idx))
    return loss,main,br,phases,beta
worlds={"3 wants .9 .85 0":[.9,.85,0.],"16 wants, .9, 14 x .8, 0":[.9]+[.8]*14+[0.]}
for name,q in worlds.items():
  q=np.array(q)
  for ell in (.1,.7):
    print(name,"ell",ell); prev=None
    for N in (10**3,10**4,10**5,10**6,10**7):
        r=np.array([run(N,q,.3,.25,ell,s) for s in range(40)]); m=r.mean(0); se=r.std(0,ddof=1)/40**.5
        ex="" if prev is None else "  growth exponents loss %.2f main %.2f broken %.2f"%tuple(np.log10(m[:3]/prev[:3]))
        print("  N=%8d loss %9.0f (%.0f) main %10.0f broken %10.0f (%.0f) phases %5.0f beta %.1f  N c = %.0f"%(N,m[0],se[0],m[1],m[2],se[2],m[3],m[4],N*(q.max()-q.min()))+ex); prev=m

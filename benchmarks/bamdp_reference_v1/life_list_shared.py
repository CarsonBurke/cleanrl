"""One life of N episodes. A want w in a continuum (grid of K). Learner state c in R^p moves with every practice: c += rate*(f(w)-c*0)+shared; seen.
pay = theta.phi(w,c) + noise, phi=[f(w), f(w)*c]. psi(w,c,n)= sum of phi along 'stay with w' (law of c known).
Rule: largest psi.th + beta |psi|_P. live: memory taken up every episode; phase: when det P halved, and staying meanwhile re-ranked with the frozen memory."""
import numpy as np, sys
p=4
def f(w): return np.stack([np.ones_like(w)*.5,np.cos(np.pi*w)*.5,np.sin(np.pi*w)*.5,np.cos(2*np.pi*w)*.5],-1)
def path(F,c,n,own,sh):
    """sum over s<n of phi along staying: c_s = c + s*(own*F+sh), capped at 1 -> closed form by cumulative loop on coarse; here linear growth then cap"""
    # c: (p,), F: (K,p); per coordinate c_s=min(1,c+s*g), g>=0
    g=own*np.abs(F)+sh; k=np.where(g>0,np.clip(np.ceil((1-c)/np.maximum(g,1e-12)),0,n),n)
    S=k*c+g*k*(k-1)/2+(n-k)*1.0
    return np.concatenate([n*F,F*S],-1)
def life(N,K,own,sh,mode,rng,beta=1.0,noise=.3,state=True,th=None,s0=.3):
    W=np.linspace(0,1,K); F=f(W); d=2*p; use=slice(None) if state else slice(0,p)
    P=np.eye(d)[use][:,use]*s0; mu=np.zeros(P.shape[0]); Pf,muf=P,mu; ld=0.; ldf=0.
    c=np.zeros(p); pay=0; V0=path(F,c,N,own,sh)@th; ell=0; J=0; T=0; brk=0; rev=[]; prev=None; claim=None; sw=0
    for t in range(N):
        n=N-t; Psi=path(F,c,n,own,sh); X=Psi[:,use]
        A,m=(P,mu) if mode!='phase' else (Pf,muf)
        U=X@m+beta*np.sqrt(np.einsum('ij,jk,ik->i',X,A,X)) if mode!='greedy' else X@m
        i=int(np.argmax(U)); sw+= prev is not None and i!=prev; prev=i
        if t==0: claim=U[i]
        c2=np.minimum(1,c+own*np.abs(F[i])+sh); phi=np.concatenate([F[i],F[i]*c]); r=phi@th; pay+=r
        x=phi[use]; y=r+noise*rng.standard_normal()
        ell+=beta*2*np.sqrt(x@A@x); Px=P@x; s=noise**2+x@Px
        mu=mu+Px*(y-x@mu)/s; P=P-np.outer(Px,Px)/s; ld+=np.log(s/noise**2); T+=1; c=c2
        if mode=='phase' and ld-ldf>np.log(2):
            if n>1:
                X=path(F,c,n-1,own,sh); Y=X[:,use]; over=(Y@muf+beta*np.sqrt(np.einsum('ij,jk,ik->i',Y,Pf,Y))).max()-(X@th).max(); brk+=min(T*1.0,max(0,over))
            Pf,muf,ldf=P,mu,ld; J+=1; T=0
    return dict(loss=V0.max()-pay,claim=claim-V0.max(),ell=ell,J=J,broken=brk,ld=ld,sw=sw)
if __name__=='__main__':
    def show(tag,R):
        print(tag,' '.join(f'{k}={np.mean([r[k] for r in R]):.1f}' for k in R[0]),f"se={np.std([r['loss'] for r in R])/len(R)**.5:.1f}",flush=True)
    def go(tag,N,K,own,sh,mode,reps=24,**kw):
        R=[]
        for s in range(reps):
            g=np.random.default_rng(s); th=g.standard_normal(2*p)*.3**.5; R.append(life(N,K,own,sh,mode,g,th=th,**kw))
        show(tag,R)
    for own,sh in ((0,0),(0,.002),(.004,0),(.002,.001)):
        for mode in ('greedy','live','phase'):
            go(f'own={own} shared={sh} N=1000 K=300 {mode}:',1000,300,own,sh,mode)
        go(f'own={own} shared={sh} N=1000 K=300 live, state left out:',1000,300,own,sh,'live',state=False)
    for K in (10,100,1000,4000): go(f'K={K} N=1000 own=.002 shared=.001 live:',1000,K,.002,.001,'live')
    for N in (250,1000,4000): 
        for mode in('live','phase'): go(f'N={N} K=300 own,shared fixed {mode}:',N,300,.002,.001,mode)

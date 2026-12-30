"""Neon's smallest body (SelfClosureExchangeRate): is a slot that foretells almost nothing worth keeping because it lets lives be pooled?
s1,s2 swap with carry q0=.6, s3 fresh; 2 slots of 3.  Wanted answers V = [k u1; eps u2; v3 e3], u1 the useful mix of s1,s2, u2 the rest.
 close : keep s1,s2 (u2 foretells only eps) ; other : keep u1,s3 (s3 foretells v3 >= eps, the best pair by forecast alone).
pooled/two/whole: one-step, two-step and whole-return equations on the kept pair.  Score |V_hat - V|^2 - eps^2 (0 = as good as the best pair can be when v3=eps)."""
import numpy as np
G,p,eps,n,T=.99,.6,.1,1000,100000; rng=np.random.default_rng(1); q=G*p; C=np.array([[0,p,0],[p,0,0],[0,0,0.]]); sd=np.array([(1-p*p)**.5]*2+[1])
u1=np.array([1,q,0])/(1+q*q)**.5; u2=np.array([-q,1,0])/(1+q*q)**.5; e3=np.eye(3)[2]
for mult in (1.0,2.0):
    v3=eps*mult; V=np.stack([(1+q*q)**.5/(1-q*q)*u1,eps*u2,v3*e3]); R=V@(np.eye(3)-G*C)
    F={"close":np.eye(3)[:,:2],"other":np.stack([u1,e3],1)}; s=rng.normal(size=(n,3)); e=0*s; A={k:np.zeros((n,3,3)) for k in("pooled","two","whole")}; B={k:np.zeros((n,3,3)) for k in A}; o=s*0; oy=s*0
    for t in range(1,T+1):
        s2=s@C.T+sd*rng.normal(size=(n,3)); y=s@R.T; e=G*e+s; d=s-G*s2
        A["pooled"]+=s[:,:,None]*d[:,None]; B["pooled"]+=s[:,:,None]*y[:,None]; A["whole"]+=e[:,:,None]*d[:,None]; B["whole"]+=e[:,:,None]*y[:,None]
        if t>1: A["two"]+=o[:,:,None]*(o-G*G*s2)[:,None]; B["two"]+=o[:,:,None]*(oy+G*y)[:,None]
        o,oy,s=s,y,s2
        if t in (1000,10000,T):
            for k,U in F.items():
                r=[]
                for a in A:
                    X=np.linalg.solve(U.T@A[a]@U,U.T@B[a]).transpose(0,2,1)@U.T; x=((X-V)**2).sum((1,2))-eps**2; r.append(f"{a} mean {x.mean():.5f} median {np.median(x):.5f}")
                print(f"v3/eps {mult:g} rows {t} keep {k}: "+" | ".join(r),flush=True)

"""Item 226. Fixed unknown theta~N(0,I_d), rows z=theta+N(0,s2 I). Memory: ONE sum m+=v_t.z, read v_t m/t. Loss (theta-read)'Q(theta-read).
known: v=top direction of Q. learnt: v_t=top direction of the mean of uses q q' seen so far (q~N(0,Q), one a turn, seen after the write).
late T0: v wrong (at right angles) until T0, right after. reread: today's v_t applied to all rows (needs full memory).
Bound: extra error of the sum at age T <= E|z|^2 (sum_s |v_s-v|)^2/T^2, so |v_s-v|~s^-.5 costs a log and a late find about T0.
Guess before the run: learnt-known grows by equal steps per 4x life; reread a constant factor better; late in proportion to T0."""
import numpy as np, sys
s2=float(sys.argv[1]); T=16000; R=300; d=5; g=np.random.default_rng(1); lam=np.array([1.,.3,.2,.1,.05]); Q=np.diag(lam)
th=g.standard_normal((R,d)); e=np.zeros((R,d)); e[:,0]=1; o=np.zeros((R,d)); o[:,1]=1
names=['learnt','reread']+[f'late {k}' for k in(50,200,800)]; m={n:np.zeros(R) for n in names+['known']}; c={n:np.zeros(R) for n in names}; U=np.zeros((R,d,d)); v=e.copy()
v=g.standard_normal((R,d)); v/=np.linalg.norm(v,axis=1,keepdims=True); Z=np.zeros((R,d))
def loss(v,m): x=th-v*m[:,None]; return (x*x*lam).sum(1)
for t in range(1,T+1):
    z=th+s2**.5*g.standard_normal((R,d)); Z+=z; m['known']+=z[:,0]; base=loss(e,m['known']/t)
    m['learnt']+=(v*z).sum(1); c['learnt']+=loss(v,m['learnt']/t)-base; c['reread']+=loss(v,(v*Z).sum(1)/t)-base
    for k in(50,200,800):
        w=o if t<=k else e; m[f'late {k}']+=(w*z).sum(1); c[f'late {k}']+=loss(w,m[f'late {k}']/t)-base
    q=g.standard_normal((R,d))*lam**.5; U+=q[:,:,None]*q[:,None,:]
    if t<200 or t%max(1,t//200)==0: n=np.linalg.eigh(U)[1][:,:,-1]; v=n*np.where((n*v).sum(1)<0,-1,1)[:,None]
    if t in(250,1000,4000,16000): print(f"noise {s2:g} T={t:6d}: "+' | '.join(f"{n} {c[n].mean():7.1f}+-{c[n].std()/R**.5:.1f}" for n in names),flush=True)

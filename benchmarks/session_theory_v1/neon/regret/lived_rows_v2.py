"""344, v2: answers scaled by their spread over PAST rows only (v1 used the whole life, a leak found by Astra); scored in the same units as v1.
344: the memory rule on real lived rows.  A learning HalfCheetah agent's saved stream, 16 lives side by side, 6000 turns each.  Forecast only, one pass, nothing trained elsewhere.
Input: 17 state numbers, 6 act numbers, 1.  Answers: the change of each state number, and pay (18).  Each is scored by miss^2 over its own spread; 1 = no better than its mean.
rule r: kept mean, r slots, 339's drop, d and luck learnt (343), one certainty per answer.  shared r: one certainty for all 18, d/luck pooled.  full: all of A, same learnt d and luck.
steps: fixed delta step; 'one' = best single step in hindsight, 'each' = best step picked for every answer and life in hindsight.
Guess before running: real rows have strongly unequal, correlated inputs, so slots matter more than on made-up bodies: rule 6 beats 'each', rule 0 loses to it; shared close to own; full best.
Usage: lived_rows_v2.py r"""
import sys, numpy as np
r=int(sys.argv[1]); T=6000; f=np.load("benchmarks/sepclip_stream_ac_v1/mechanism_diagnostic_records.npz"); X,Ac,Rw=(f[k].astype(float) for k in ("x","native","reward")); end=(f["term"]+f["trunc"])>0
E=X.shape[1]; inp=np.zeros((T,E,24)); an=np.zeros((T,E,18))
for e in range(E):
    i=np.flatnonzero(~end[:-1,e])[:T]; inp[:,e]=np.concatenate([X[i,e],Ac[i,e],np.ones((T,1))],1); an[:,e]=np.concatenate([X[i+1,e]-X[i,e],Rw[i,e,None]],1)
fin=an.std(0); raw=an/fin; mu=raw.mean(0); n1=np.arange(1,T+1)[:,None,None]; run=np.sqrt(np.maximum(np.cumsum(an**2,0)/n1-(np.cumsum(an,0)/n1)**2,0)); run=np.concatenate([np.ones((1,E,18)),run[:-1]]); run[1]=1; run=np.maximum(run,1e-6); an=an/run; un=run/fin; M,G=24,18; K=M-r; dot=lambda p,q:(p*q).sum(-1); I=np.eye(M)
et=(.001,.003,.01,.03,.1,.3,1); st=np.zeros((len(et),E,G,M)); ks=(f"rule{r}",f"shared{r}")+(("full",) if r==0 else ()); m={k:np.zeros((E,G,M)) for k in ks}
c={k:np.zeros((E,G,M)) for k in ks}; v={k:np.zeros((E,G,M)) for k in ks}; S={k:np.zeros((E,G)) for k in ks}; J={k:np.zeros((E,G)) for k in ks}; V=np.zeros((E,1)); a={ks[0]:np.ones((E,G)),ks[1]:np.ones((E,1))}; B={ks[0]:np.zeros((E,G,r,M)),ks[1]:np.zeros((E,1,r,M))}
C=np.tile(I,(E,G,1,1)); halves=lambda t: t>=T//2; L={k:np.zeros((2,E,G)) for k in ks}; Ls=np.zeros((2,len(et),E,G)); L0=np.zeros((2,E,G))
for t in range(T):
    x=inp[t][:,None]; y=an[t]; h=int(halves(t)); nx=dot(x,x); q=1/np.sqrt(nx); z=x*q[...,None]; V+=q*q; L0[h]+=(raw[t]-mu)**2
    ms=y-dot(st,x[None]); Ls[h]+=(ms*un[t])**2; st+=(np.array(et)[:,None,None]/(1+np.array(et)[:,None,None]*nx)*ms)[...,None]*x
    for k in ks:
        miss=y-dot(x,m[k]); L[k][h]+=(miss*un[t])**2; de=q*miss-dot(z,c[k]); zv=dot(z,v[k]); S[k]+=de**2; J[k]+=de*zv
        s2=np.clip(-J[k]/V,.01*S[k]/V,S[k]/(2*V))+1e-12; d=np.maximum(S[k]-2*s2*V,0)/(M*(t+1)); v[k]+=z*(de-zv)[...,None]
        if k=="full":
            u=np.einsum('egij,ej->egi',C,x[:,0]); g=u/(s2+dot(u,x))[...,None]; C=C-g[...,None]*u[...,None,:]+d[...,None,None]*I; dm=g*miss[...,None]
        else:
            if k==ks[1]: d=(d/s2).mean(1,keepdims=True); s2=np.ones((E,1))
            N=np.concatenate([B[k],np.broadcast_to(x,(E,B[k].shape[1],M))[:,:,None]/np.sqrt(s2)[...,None,None]],2); w,Q=np.linalg.eigh(N@N.swapaxes(2,3)); w=np.maximum(w,0); R=Q.swapaxes(2,3)@N; al=a[k]
            Rx=(R@np.broadcast_to(x,(E,R.shape[1],M))[...,None])[...,0]; g=x/al[...,None]-((Rx/(al[...,None]*(al[...,None]+w)))[...,None]*R).sum(2); dm=(g/s2[...,None])*miss[...,None]
            s=w[...,0]; lam=al[...,None]+w[...,1:]; an_=al+al*s/(K*al+(K-1)*s); a[k]=an_/(1+d*an_); lam=lam/(1+d[...,None]*lam); B[k]=R[:,:,1:]*np.sqrt(np.maximum(lam-a[k][...,None],0)/np.maximum(w[...,1:],1e-12))[...,None]
        m[k]=m[k]+dm; c[k]+=z*de[...,None]-dm
n=lambda l:l/L0; rep=lambda l:" ".join(f"{h}: {n(l)[i].mean():.3f}±{n(l)[i].mean(1).std()/4:.3f} (pay {n(l)[i,:,17].mean():.3f})" for i,h in enumerate(("first half","second half")))
for k in ks: print(f"{k:9}",rep(L[k]))
tot=(Ls/L0[:,None]).mean(0).mean((1,2)); b=int(tot.argmin()); print("step one ",et[b],rep(Ls[:,b])); o=(Ls/L0[:,None]).mean(0).argmin(0); print("step each",rep(np.take_along_axis(Ls,o[None,None],1)[:,0]),flush=True)

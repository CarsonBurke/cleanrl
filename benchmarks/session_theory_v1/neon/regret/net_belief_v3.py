"""345, v3: answers are not scaled at all, so nothing about the future or the spread is handed over; also prints the median life.  v2 blew up in a few lives (spread guessed from two rows).
v2: answers scaled by their spread over PAST rows only (v1 used the whole life, a leak found by Astra); scored in the same units as v1.
345: the memory rule as the update of every weight of a net, on 344's real lived rows (16 lives, 6000 turns, one pass, forecast only).
f(x) = W0 x/sqrt(24) + W2 tanh(W1 x/sqrt(24))/sqrt(H).  All weights are the belief's mean m (kept whole); a turn is 18 rows, the slopes of the 18 answers in the weights.
A = a I + B'B with r slots, 339's drop for 18 directions at once, change d and luck s2 learnt by 343's balances with the whole turn as one projection.  Nothing tuned; one luck for all answers.
Low-rank Kalman training of nets is known (e.g. Chang and others 2023); what is tried here is the drop and the learnt scales.  adam / nstep: best fixed rate in hindsight.
Guess before running: the net beats every linear forecast (.114 in the second half) clearly, r=64 beats the best Adam by over 10%, r=0 loses to Adam; learnt d comes out above 0 since bent slopes look like change.
Seen: guess held except r=0, which came near the best Adam.  Usage: net_belief_v3.py H r | net_belief_v3.py H adam|nstep rate [adam b1]"""
import sys, numpy as np, torch
H=int(sys.argv[1]); mode=sys.argv[2]; T=6000; f=np.load("benchmarks/sepclip_stream_ac_v1/mechanism_diagnostic_records.npz"); X,Ac,Rw=(f[k].astype(float) for k in ("x","native","reward")); end=(f["term"]+f["trunc"])>0
E,D,G=X.shape[1],24,18; inp=np.zeros((T,E,D)); an=np.zeros((T,E,G))
for e in range(E):
    i=np.flatnonzero(~end[:-1,e])[:T]; inp[:,e]=np.concatenate([X[i,e],Ac[i,e],np.ones((T,1))],1); an[:,e]=np.concatenate([X[i+1,e]-X[i,e],Rw[i,e,None]],1)
n1=np.arange(1,T+1)[:,None,None]; run=np.sqrt(np.maximum(np.cumsum(an**2,0)/n1-(np.cumsum(an,0)/n1)**2,0)); run=np.concatenate([np.ones((1,E,G)),run[:-1]]); run[1]=1; run=np.ones_like(run); fin=an.std(0); dv=torch.device("cuda"); tt=lambda q:torch.as_tensor(q,device=dv,dtype=torch.float64); mu=tt(an.mean(0)); inp,an,run,fin=tt(inp)/D**.5,tt(an),tt(run),tt(fin); raw=an; an=an/run; torch.manual_seed(1)
P=G*D+H*D+G*H; m=torch.zeros(E,P,device=dv,dtype=torch.float64); m[:,G*D:G*D+H*D]=torch.randn(H*D,device=dv,dtype=torch.float64); eyeG=torch.eye(G,device=dv,dtype=torch.float64)
def fj(m,x):
    W0=m[:,:G*D].view(E,G,D); y=(W0@x[...,None])[...,0]; Js=[torch.einsum('gk,ei->egki',eyeG,x).reshape(E,G,G*D)]
    if H:
        W1=m[:,G*D:G*D+H*D].view(E,H,D); W2=m[:,G*D+H*D:].view(E,G,H); h=torch.tanh((W1@x[...,None])[...,0]); y=y+(W2@h[...,None])[...,0]/H**.5
        Js+=[((W2*(1-h*h)[:,None])[...,None]*x[:,None,None]/H**.5).reshape(E,G,H*D),torch.einsum('gk,ei->egki',eyeG,h/H**.5).reshape(E,G,G*H)]
    return y,torch.cat(Js,2)
L=torch.zeros(2,E,G,device=dv,dtype=torch.float64); L0=L.clone()
if mode in("adam","nstep"): lr=float(sys.argv[3]); m1=torch.zeros_like(m); m2=torch.zeros_like(m)
else:
    r=int(mode); K=P-r; B=torch.zeros(E,r,P,device=dv,dtype=torch.float64); a=torch.ones(E,device=dv,dtype=torch.float64); c=torch.zeros_like(m); v=c.clone(); S=torch.zeros_like(a); Jt=S.clone(); U=S.clone(); s2=torch.ones_like(a); d=torch.zeros_like(a)
for t in range(T):
    x=inp[t]; y,J=fj(m,x); miss=an[t]-y; hf=int(t>=T//2); L[hf]+=(miss*run[t]/fin)**2; L0[hf]+=((raw[t]-mu)/fin)**2; g=(J*miss[...,None]).sum(1)
    if mode=="adam": b1=float(sys.argv[4]) if len(sys.argv)>4 else .9; m1=b1*m1+(1-b1)*g; m2=.999*m2+.001*g*g; m=m+lr*m1/(1-b1**(t+1))/((m2/(1-.999**(t+1))).sqrt()+1e-8); continue
    if mode=="nstep": m=m+lr*g/(1+lr*(J*J).sum((1,2))/G)[:,None]; continue
    N_=torch.cat([B,J/s2.sqrt()[:,None,None]],1); w,Q=torch.linalg.eigh(N_@N_.mT); w=w.clamp(min=0); R=Q.mT@N_; al=a[:,None]
    Rg=(R@g[...,None])[...,0]/(al*(al+w)); dm=(g/al-(Rg[:,None]@R)[:,0])/s2[:,None]
    low,top=w[:,:G],w[:,G:]; var=((K-G)/a+(1/(al+low)).sum(1))/K; lam=1/(1/(al+top)+d[:,None]); a=1/(var+d); B=R[:,G:]*((lam-a[:,None]).clamp(min=0)/top.clamp(min=1e-12)).sqrt()[...,None]
    Lc=torch.linalg.cholesky(J@J.mT+1e-9*eyeG); so=lambda q:torch.linalg.solve_triangular(Lc,q,upper=False)
    Z=so(J); de=so(miss[...,None])[...,0]-(Z@c[...,None])[...,0]; zv=(Z@v[...,None])[...,0]; S=S+(de**2).sum(1); Jt=Jt+(de*zv).sum(1); U=U+(so(eyeG.expand(E,G,G))**2).sum((1,2))
    s2=torch.minimum(torch.maximum(-Jt/U,.01*S/U),S/(2*U)); d=(S-2*s2*U).clamp(min=0)/(P*(t+1)); v=v+(Z.mT@(de-zv)[...,None])[...,0]; c=c+(Z.mT@de[...,None])[...,0]-dm; m=m+dm
q=L/L0; print(f"H {H} {' '.join(sys.argv[2:])}:"," ".join(f"{k} half {q[i].mean():.4f}±{q[i].mean(1).std()/4:.4f} (median {q[i].mean(1).median():.4f}, pay {q[i][:,17].mean():.3f})" for i,k in enumerate(("first","second"))),"" if mode in("adam","nstep") else f"| change {d.median():.2g} luck {s2.median():.2g} certainty a {a.median():.3g}",flush=True)

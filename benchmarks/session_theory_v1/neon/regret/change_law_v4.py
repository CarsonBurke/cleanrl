"""365: one set of versions (8 memories, not 363's 40).  Each version carries its OWN expected number of past rate changes, so later forecasts that favour a version also revise the count (Astra's transported count; known as online EM).
cnt_j <- (1-a_j) cnt_j + a_j (average count + 1), a_j the share of version j that comes from everyone; h = average count / rows, born at h0 with one row's weight.
tr  : transported count          own : 362's count of this row's guess
Guess before running: from birth .01 tr is within 15% of 363 after jumps and near bank without change; from birth .5 it is still trapped, since versions blended every other row stay alike.
Usage: change_law_v4.py d J jumps h0"""
import sys, numpy as np
d0,J,nj=float(sys.argv[1]),float(sys.argv[2]),int(sys.argv[3]); h0=float(sys.argv[4]); M,n,T=20,48,3000; g=np.random.default_rng(1); I=np.eye(M,dtype=np.float64); JT={(q+1)*T//(nj+1)-1 for q in range(nj)}
D=np.concatenate([[0.],10.**np.linspace(-6,0,7)]); G=len(D); Hz=np.array([0.]); H=len(Hz); hh=np.tile(Hz,n)[:,None]
def soft(l): w=np.exp(l-l.max(-1,keepdims=True)); return w/w.sum(-1,keepdims=True)
th=g.normal(size=(n,M)); ks=("told","toldJ","tr","own"); L={k:np.zeros((n,3)) for k in ks}; m1={k:np.zeros((n,M)) for k in ks[:2]}; C1={k:np.tile(I,(n,1,1)) for k in ks[:2]}
V={k:[np.zeros((n*H,G,M)),np.tile(I,(n*H,G,1,1)),np.full((n*H,G),1/G),np.zeros((n,H)),np.full((n,G),h0)] for k in("tr","own")}
for t in range(T):
    seg=0 if t<300 else 1 if t<T//2 else 2; x=g.normal(size=(n,M)); y=(x*th).sum(1)+g.normal(size=n)
    for k in m1:
        L[k][:,seg]+=((th-m1[k])**2).sum(1)/2; c=np.einsum('nij,nj->ni',C1[k],x)+d0*x; s=(c*x).sum(1)+1; q=c/s[:,None]; m1[k]+=q*(y-(x*m1[k]).sum(1))[:,None]; C1[k]+=d0*I-q[:,:,None]*c[:,None]
    X=np.repeat(x,H,0); Y=np.repeat(y,H)
    for k,v in V.items():
        vm,vC,w,o,q0=v; hh=((w*q0).sum(1)/(t+1))[:,None]; mg=np.matmul(w[:,None],vm)[:,0]; mh=mg.reshape(n,H,M); L[k][:,seg]+=((th-(soft(o)[:,:,None]*mh).sum(1))**2).sum(1)/2
        u=vm-mg[:,None]; Cg=np.matmul(w[:,None],vC.reshape(n*H,G,M*M)).reshape(n*H,M,M)
        if 1: Cg=Cg+np.matmul((w[:,:,None]*u).transpose(0,2,1),u)
        pj=(1-hh)*w+hh/G; a=hh/G/np.maximum(pj,1e-300); mm=vm-a[:,:,None]*u; Cm=(1-a)[:,:,None,None]*vC+a[:,:,None,None]*Cg[:,None]
        if 1: Cm+=((a*(1-a))[:,:,None]*u)[:,:,:,None]*u[:,:,None]
        c=np.matmul(Cm,X[:,None,:,None])[...,0]+D[None,:,None]*X[:,None]; s=np.matmul(c,X[:,:,None])[...,0]+1; e=Y[:,None]-np.matmul(mm,X[:,:,None])[...,0]
        l=np.log(pj+1e-300)-.5*np.log(s)-e**2/2/s; b=l.max(1,keepdims=True); z=np.exp(l-b); S=z.sum(1,keepdims=True); v[3]=o+(b+np.log(S)).reshape(n,H); v[2]=z/S; qb=(w*q0).sum(1,keepdims=True); v[4]=(1-a)*q0+a*(qb+1) if k=="tr" else np.repeat(qb+(v[2]*a).sum(1,keepdims=True),G,1)
        Cm-=c[:,:,:,None]*(c/s[:,:,None])[:,:,None]; Cm+=D[None,:,None,None]*I; v[0]=mm+c*(e/s)[:,:,None]; v[1]=Cm
    if J and t in JT: th=th+J*g.normal(size=(n,M)); C1["toldJ"]+=J*J*I
    if d0: th=th+d0**.5*g.normal(size=(n,M))
print(f"d {d0} jump {J}x{nj} birth {h0}: "+" | ".join(f"{nm} "+"  ".join(f"{k} {L[k][:,i].mean():.1f}" for k in ks) for i,nm in enumerate(("0-300","300-1500","1500-3000")))+" | changes counted "+"  ".join(f"{k} {(V[k][2]*V[k][4]).sum(1).mean():.2f}" for k in V),flush=True)

"""Time scale of the bonus. Arm of bonus_critic.py. (1) edge of the exact rule for horizon H against 2 log(1 + H rho / kappa). (2) rule made for horizon H used for N episodes.
(3) critic = least loss over a few campaigns played out under the belief: follow the bonus rule with one of a few kappas. d = 0 by construction; what it claims too much is measured."""
import numpy as np
from scipy.special import betainc
lam=.6;NM=4096
n=[np.arange(c+1.) for c in range(NM+1)];mean=[(1+n[c])/(2+c) for c in range(NM+1)]
def losses(a,b):
    F=betainc(a,b,lam);F1=betainc(a+1,b,lam);m=a/(a+b);return np.maximum(lam*F-m*F1,0),np.maximum(m*(1-F1)-lam*(1-F),0)
CA,CS=zip(*[losses(1+n[c],1+c-n[c]) for c in range(NM+1)])
rho=[1/(c+3.) for c in range(NM+1)];sd=[np.sqrt(mean[c]*(1-mean[c])/(c+3)) for c in range(NM+1)]
def least(H):
    g=1-1/H;V=np.minimum(CS[NM],CA[NM])*H;A=[None]*(NM+1);A[NM]=CA[NM]<CS[NM];E={}
    for c in range(NM-1,-1,-1):
        arm=CA[c]+g*(mean[c]*V[1:]+(1-mean[c])*V[:-1]);st=CS[c]*H;A[c]=arm<st
        z=(lam-mean[c])/sd[c];adv=st-arm;j=np.where(A[c])[0]
        if len(j) and j[0]>0:
            i=j[0];f=adv[i]/(adv[i]-adv[i-1]);E[c]=z[i]+f*(z[i-1]-z[i])
        V=np.minimum(arm,st)
    return A,E,V[0]
def lossN(A,N):
    o=np.ones(1);L=0.;rate=0.
    for c in range(N):
        st=o*~A[c];ar=o*A[c];rate+=(st*CS[c]).sum();L+=rate+(ar*CA[c]).sum()
        new=np.zeros(c+2);new[1:]+=ar*mean[c];new[:-1]+=ar*(1-mean[c]);o=new
    return L
def opt(N):
    V=np.zeros(N+1)
    for c in range(N-1,-1,-1): V=np.minimum(CA[c]+mean[c]*V[1:]+(1-mean[c])*V[:-1],CS[c]*(N-c))
    return V[0]
Hs=[2**k for k in (4,6,8,10,12)];P={}
print('(1) edge z^2 of the exact rule; kappa that makes 2 log(1+H rho/kappa) equal to it; Chernoff-Ray 2 log s - log log s - log 16 pi')
for H in Hs:
    A,E,V0=least(H);P[H]=(A,V0);row=[]
    for s in (1,4,16,64,256):
        c=int(round(H/s))-3
        if c in E and c>=3 and c<NM-H//8:
            zz=E[c]**2 if E[c]>0 else 0.;kp=s/np.expm1(zz/2) if zz>0 else np.inf
            cr=2*np.log(s)-np.log(np.log(s))-np.log(16*np.pi) if s>=16 else np.nan
            row.append(f"s={s}: z2 {zz:5.2f} kappa {kp:6.1f} CR {cr:5.2f}")
    print(f"H={H:5d} V0 {V0:.3f}",' | '.join(row),flush=True)
print('doubling:',[f"{P[Hs[i+1]][1]/P[Hs[i]][1]:.2f} for x4" for i in range(4)])
O={N:opt(N) for N in Hs}
print('(2) loss over optimum. rows: horizon of the rule, columns: N =',Hs)
for H in Hs: print(f"exact H={H:5d}",' '.join(f"{lossN(P[H][0],N)/O[N]:7.2f}" for N in Hs),flush=True)
for kap in (1,16):
    for H in Hs:
        A=[CA[c]-np.sqrt(2*np.log1p(H*rho[c]/kap))*sd[c]<CS[c] for c in range(NM+1)]
        print(f"lai/{kap:<2d} H={H:5d}",' '.join(f"{lossN(A,N)/O[N]:7.2f}" for N in Hs),flush=True)
print('(3) least loss over campaigns: settle at once, or bonus rule with kappa in the list and settle for good when it stops')
for ks in ((1,),(16,),(4,16,64),(1,4,16,64,256)):
    for H in Hs:
        g=1-1/H;Ws=[]
        now=[np.minimum(CS[c],CA[c])*H for c in range(NM+1)];best=[x.copy() for x in now];arm=[CA[c]<CS[c] for c in range(NM+1)]
        for kap in ks:
            W=now[NM]
            for c in range(NM-1,-1,-1):
                go=CA[c]-np.sqrt(2*np.log1p(H*rho[c]/kap))*sd[c]<CS[c]
                W=np.where(go,CA[c]+g*(mean[c]*W[1:]+(1-mean[c])*W[:-1]),now[c])
                q=W<best[c]-1e-12;best[c]=np.where(q,W,best[c]);arm[c]=np.where(q,go,arm[c])
        print(f"kappas {str(ks):20s} H=N={H:5d}: V0/L0 {best[0][0]/P[H][1]:5.3f} loss/optimum {lossN(arm,H)/O[H]:5.3f}",flush=True)

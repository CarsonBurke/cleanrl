"""Item 219. Signs x in {-1,1}^D, neighbours correlated rho (chain); mark y=+-1 with mean w.x, w=.5 on bit 0, .3 on bit 1 or bit D/2; tries fair.
count   : Astra. S_j+=x_j y, read [L/(D-1+L)] S/(m+1), L = Jeffreys coin against the fair coin. Proof needs rho=0.
residual: lead. S_j+=u_j+x_j(y-mu), read [L/(D-1+L)] S/(m+1), L=(1+m)^-.5 exp(S^2/(2(m+1))).
dense   : exact Gaussian belief (D^2 numbers), born at variance 1/D, noise 1. projection: c=.02 (scales as in 218).
Cost: sum over all questions of 4(q-m)^2, forecasts clipped to [-1,1].
Guess before the run: rho 0 count=residual; rho .6,.9 count linear in M; residual slow at .6, clearly growing at .9."""
import numpy as np, sys
from math import lgamma
rho=float(sys.argv[1]); far=int(sys.argv[2]); D=30; M=32000; R=24; g=np.random.default_rng(1); A=np.array([.2,.4,.6,.8,.999])
k=D//2 if far else 1; lg=np.array([lgamma(i+.5) for i in range(M+2)]); lf=np.array([lgamma(i+1) for i in range(M+2)])
S=np.zeros((R,D)); T=np.zeros((R,D)); m=np.zeros(R,int); H=np.stack([np.eye(D)/D]*R); b=np.zeros((R,D)); P=np.full((R,D*5),1/(D*5)); c={n:np.zeros(R) for n in('count','residual','dense','projection')}
gate=lambda l:1/(1+np.exp(np.clip(np.log(D-1)-l,-500,500)))
for i in range(1,M+1):
    s=g.choice([-1.,1.],(R,D)); fl=np.where(g.random((R,D))<(1+rho)/2,1.,-1.); fl[:,0]=s[:,0]; x=np.cumprod(fl,1)
    t=.5*x[:,0]+.3*x[:,k]; y=np.where(g.random(R)<(1+t)/2,1.,-1.); tr=g.random(R)<.5; mm=m[:,None]
    n=((mm+S)/2).round().astype(int); l=mm*np.log(2)+lg[n]+lg[mm-n]-lf[mm]-np.log(np.pi); u=gate(l)*S/(mm+1)
    v=gate(T*T/(2*(mm+1))-.5*np.log(1+mm))*T/(mm+1); z=(x[:,:,None]*A).reshape(R,-1)
    F={'count':(u*x).sum(1),'residual':(v*x).sum(1),'dense':(b*x).sum(1),'projection':(P*z).sum(1)}
    for a in F: c[a]+=(np.clip(F[a],-1,1)-t)**2
    S+=x*(y*tr)[:,None]; T+=(v+x*(y-F['residual'])[:,None])*tr[:,None]; m+=tr
    Hx=np.einsum('rij,rj->ri',H,x); K=Hx/(1+(x*Hx).sum(1))[:,None]*tr[:,None]; b+=K*(y-F['dense'])[:,None]; H-=K[:,:,None]*Hx[:,None,:]
    f=1+.02*((y-F['projection'])*tr)[:,None]*(z-F['projection'][:,None]); P*=f*f; P/=P.sum(1,keepdims=True)
    if i in(2000,8000,M): print(f"rho={rho} far={far} M={i:6d}: "+' | '.join(f"{a} {c[a].mean():7.1f}+-{c[a].std()/R**.5:.1f}" for a in c),flush=True)

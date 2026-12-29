"""Item 221. Independent checks of Neon's claims: 203's bound on 210's body, regret under critic lag, shrinkage of the
centred-window label, numerical radius of a resetting chain, off-policy blow-up claim (search over 3-state chains, 1 feature)."""
import numpy as np
g=np.random.default_rng(1)
for M in(100,400):
    R=200000 if M==100 else 50000; X=g.random((R,M))<.5; W=g.random((R,M))<.3; D=np.zeros(R); n=np.zeros(R); k=np.zeros(R)
    for m in range(M):
        ph=(k+1)/(n+2); D+=X[:,m]*(1+.5*(M-m-1)/(n+3))*(.3-ph); n+=X[:,m]; k+=X[:,m]*W[:,m]
    print(f"203 on 210, M={M}: Var D {D.var():.0f}  E D^2 {(D**2).mean():.0f}")
for u,tau in((.3,2.),(1.,1.),(.1,5.)):
    x,h,dt,I=1.,0.,1e-3,0.
    for _ in range(400000): I+=x*x*dt; x,h=x+u*h*dt,h+(-x-h)/tau*dt
    print(f"lag: int x^2 {I:.4f}  formula {1/(2*u)+tau/2:.4f}")
E=g.standard_normal((4000,100)); K=11
P=np.pad(E,((0,0),(K//2,K//2)),'edge'); mov=np.stack([P[:,i:i+K].mean(1) for i in range(100)],1); print("white noise, 100-sum SD raw %.2f, after removing 11-window mean %.2f"%(E.sum(1).std(),(E-mov).sum(1).std()))
def stat(P): w,v=np.linalg.eig(P.T); d=np.real(v[:,np.argmax(w.real)]); return d/d.sum()
def radius(P,d):
    s=np.sqrt(d); B=(s[:,None]*P/s[None]); Q=np.linalg.svd(np.eye(len(d))-np.outer(s,s))[0][:,:-1]; B=Q.T@B@Q
    return max(np.linalg.eigvalsh((np.exp(1j*t)*B+np.exp(-1j*t)*B.T)/2)[-1] for t in np.linspace(0,np.pi*2,721)),np.linalg.svd(B)[1][0]
P=np.zeros((4,4)); P[0,1]=P[1,2]=P[2,3]=1; P[3,3]=P[3,0]=.5; print("chain: numerical radius %.3f, top singular %.3f"%radius(P,stat(P)))
best=None; mu=np.array([.8,.05,.15])
for _ in range(200000):
    P=g.dirichlet([.2]*3,3)+1e-3; P/=P.sum(1,keepdims=True); f=g.standard_normal(3); f-=mu@f; f/=np.sqrt(mu@f**2)
    v=1-mu@(f*(P@f))
    if best is None or v<best[0]: best=(v,P,f)
print("off policy, mu=[.8,.05,.15]: smallest G-C %.3f (below 0 = diverges); stationary law"%best[0],np.round(stat(best[1]),2))

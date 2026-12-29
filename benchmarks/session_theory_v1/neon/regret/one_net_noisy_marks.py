"""Item 218. One net, D fair bits, one bit J matters, mark Y flipped with chance e; half the questions are tried (marked).
Every rule gets the same features a*x_i, a in {.2,.4,.6,.8,.999}, so the truth m=(1+(1-2e)x_J)/2 is one feature exactly.
projection: q=(1+sum u^2 z)/2, |u|=1, Euclidean step c on (q-Y)^2 then renormalise (Astra; c=1 has a proof at e=0).
log score: q=sum p_j q_j, q_j=(1+z_j)/2, natural-gradient step of size 1 on -log q(Y): p_j <- p_j q_j(Y)/q(Y).
Cost: sum over ALL questions of 4(q-m)^2 (no knowledge at e: M(1-2e)^2).
Guess fixed before the run: log score about flat in M at every e; projection grows with M when e>0, even at its best c."""
import numpy as np, sys, time
A=np.array([.2,.4,.6,.8,.999]); C=np.array([1.,.5,.25,.1,.05,.02])
def run(D,M,e,R=24,seed=1):
    g=np.random.default_rng(seed); K=D*len(A); a=1-2*e if e else .999
    P=np.full((len(C),R,K),1/K); L=np.full((R,K),1/K); cp=np.zeros((len(C),R)); cl=np.zeros(R); at={}
    for i in range(1,M+1):
        x=g.choice([-1.,1.],(R,D)); z=(x[:,:,None]*A).reshape(R,K); m=a*x[:,0]
        y=np.where(g.random(R)<(1+m)/2,1.,-1.); tr=g.random(R)<.5
        mu=np.einsum('crk,rk->cr',P,z); cp+=(mu-m)**2; ml=(L*z).sum(1); cl+=(ml-m)**2
        f=1+C[:,None,None]*((y-mu)*tr)[:,:,None]*(z-mu[:,:,None]); P*=f*f; P/=P.sum(2,keepdims=True)
        L*=1+(y*tr)[:,None]*z; L/=L.sum(1,keepdims=True)
        if i in(M//16,M//4,M): at[i]=(cp.mean(1).copy(),cl.mean(),cl.std()/R**.5)
    return at
D=int(sys.argv[1]); M=int(sys.argv[2]); e=float(sys.argv[3]); t0=time.time()
for i,(p,l,s) in run(D,M,e).items():
    b=p.argmin(); print(f"D={D} e={e} M={i:6d}: log score {l:6.1f}+-{s:.1f} | projection c=1 {p[0]:7.1f} | best c={C[b]} {p[b]:6.1f} | no knowledge {i*(1-2*e)**2:.0f}   {time.time()-t0:.0f}s",flush=True)

"""Item 218, second half. As one_net_noisy_marks.py, but the truth may be a SUM of two bits: m=.5 x_1+.3 x_2 ('two'), or one: .8 x_1 ('one').
Rules on one set of positive weights p summing to 1: log score, natural step 1 (Bayes if ONE feature is true);
log score, step 1/(2+marks seen) (Makov-Smith quasi-Bayes for mixture weights); projection, best fixed c in hindsight.
Guess before the run, 'two': step 1 linear in M, projection linear with a smaller slope, own-count step slowest growing."""
import numpy as np, sys, time
A=np.array([.2,.4,.6,.8,.999]); C=np.array([1.,.5,.25,.1,.05,.02,.01])
D=int(sys.argv[1]); M=int(sys.argv[2]); kind=sys.argv[3]; R=24; g=np.random.default_rng(1); K=D*5
P=np.full((len(C),R,K),1/K); L=np.full((R,K),1/K); Q=L.copy(); n=np.zeros(R); cp=np.zeros((len(C),R)); cl=np.zeros(R); cq=np.zeros(R)
for i in range(1,M+1):
    x=g.choice([-1.,1.],(R,D)); z=(x[:,:,None]*A).reshape(R,K); m=.5*x[:,0]+.3*x[:,1] if kind=='two' else .8*x[:,0]
    y=np.where(g.random(R)<(1+m)/2,1.,-1.); tr=g.random(R)<.5
    mu=np.einsum('crk,rk->cr',P,z); cp+=(mu-m)**2; cl+=((L*z).sum(1)-m)**2; q=(Q*z).sum(1); cq+=(q-m)**2
    f=1+C[:,None,None]*((y-mu)*tr)[:,:,None]*(z-mu[:,:,None]); P*=f*f; P/=P.sum(2,keepdims=True)
    L*=1+(y*tr)[:,None]*z; L/=L.sum(1,keepdims=True)
    n+=tr; Q+=(tr/(1+n))[:,None]*Q*((1+y[:,None]*z)/(1+y*q)[:,None]-1); Q/=Q.sum(1,keepdims=True)
    if i in(M//16,M//4,M):
        p=cp.mean(1); b=p.argmin(); print(f"{kind} D={D} M={i:6d}: step 1 {cl.mean():7.1f} | own count {cq.mean():6.1f}+-{cq.std()/R**.5:.1f} | projection c=1 {p[0]:7.1f}, best c={C[b]} {p[b]:6.1f}",flush=True)

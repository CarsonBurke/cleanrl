"""340: what should the belief store when nobody shows the answer?  s' = P s + luck, pay = q.s + luck, given course.  Worth h of where one stands: h = q + P'h (no discount).
selfmade: write the own next read as the answer, with honest certainty A = I + sum s s'.   realised: least squares of pay on s - s'.
facts: one certainty A over s, answers = pay AND the landing s', both shown by the world; h is read from them.  facts2: the same with only 2 slots of certainty (339's harmonic drop).
Guess before running: selfmade error falls as t^-(1-reach), so reach .99 hardly moves in 30000 rows; realised settles on a wrong h; facts as t^-1/2; facts2 between.
Usage: facts_not_answers_v1.py reach.  Score: median over 200 bodies of the relative squared error of h under the lived spread of s."""
import sys, numpy as np
lam=float(sys.argv[1]); M,n,T,r=8,200,30000,2; g=np.random.default_rng(1); I=np.eye(M); K=M-r
S=g.normal(size=(n,M,M))/M**.5+1.5*np.tile(I,(n,1,1)); ev=np.concatenate([np.full((n,1),lam),g.uniform(-.5,.8*lam,(n,M-1))],1)
P=np.einsum('nij,nj,njk->nik',S,ev,np.linalg.inv(S)); q=g.normal(size=(n,M)); h=np.linalg.solve(I-P.transpose(0,2,1),q[:,:,None])[...,0]
C=np.tile(I,(n,1,1)); Q=P.copy()
for _ in range(14): C=C+Q@C@Q.transpose(0,2,1); Q=Q@Q
s=np.einsum('nij,nj->ni',np.linalg.cholesky(C),g.normal(size=(n,M))); err=lambda v: float(np.median(np.einsum('ni,nij,nj->n',v-h,C,v-h)/np.einsum('ni,nij,nj->n',h,C,h)))
inv=np.tile(I,(n,1,1)); w=np.zeros((n,M)); G=np.tile(I,(n,1,1)); b=np.zeros((n,M)); m=np.zeros((n,M+1,M)); m2=m.copy(); a=np.ones(n); B=np.zeros((n,r,M))
read=lambda m: np.linalg.solve(I-m[:,:M].transpose(0,2,1),m[:,M][:,:,None])[...,0]
for t in range(1,T+1):
    s1=np.einsum('nij,nj->ni',P,s)+g.normal(size=(n,M)); y=(q*s).sum(1)+g.normal(size=n)
    Ks=np.einsum('nij,nj->ni',inv,s); Ks/=1+(Ks*s).sum(1)[:,None]; inv-=Ks[:,:,None]*np.einsum('nij,nj->ni',inv,s)[:,None]
    w+=Ks*(y+(w*(s1-s)).sum(1))[:,None]; z=s-s1; G+=z[:,:,None]*z[:,None]; b+=z*y[:,None]
    ans=np.concatenate([s1,y[:,None]],1); m+=(ans-np.einsum('nij,nj->ni',m,s))[:,:,None]*Ks[:,None]
    N=np.concatenate([B,s[:,None]],1); k2=np.linalg.solve(a[:,None,None]*I+N.transpose(0,2,1)@N,s[:,:,None])[...,0]; m2+=(ans-np.einsum('nij,nj->ni',m2,s))[:,:,None]*k2[:,None]
    e,V=np.linalg.eigh(N@N.transpose(0,2,1)); e=np.maximum(e,0); R=V.transpose(0,2,1)@N; d=e[:,0]; D=a*d/(K*a+(K-1)*d); a+=D; B=R[:,1:]*np.sqrt(np.maximum(e[:,1:]-D[:,None],0)/np.maximum(e[:,1:],1e-12))[:,:,None]; s=s1
    if t in (300,3000,T): print(lam,t,{k:round(err(v),4) for k,v in dict(selfmade=w,realised=np.linalg.solve(G,b[:,:,None])[...,0],facts=read(m),facts2=read(m2)).items()},flush=True)

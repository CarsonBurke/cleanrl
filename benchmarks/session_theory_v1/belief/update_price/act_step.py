# Where is the best step for the acts, and why? lead_own.py's learner without the lead: logits += beta score delta, critic step .03. Pay given up a turn over lives of 3,000 / 30,000 turns, 400 lives, mean and spread between lives; share of lives whose last pay is over 5% of best pay short (stuck).
import sys,itertools,numpy as np
sd=int(sys.argv[1]);r=np.random.default_rng(sd);S,A,L,N=6,4,400,30000;P=r.dirichlet(np.ones(S)*.4,(S,A));R=r.normal(size=(S,A));cP=P.cumsum(2);cP[...,-1]=1
bet=np.array([.01,.03,.1,.2,.4,.8,1.6]);nb=len(bet);B=nb*L;BE=np.repeat(bet,L);i=np.arange(B)
def pay(p):
    K=np.einsum('bxu,xuy->bxy',p,P);M=np.transpose(np.eye(S)-K,(0,2,1)).copy();M[:,-1]=1;b=np.zeros((len(p),S,1));b[:,-1]=1;return (np.linalg.solve(M,b)[...,0]*(p*R).sum(2)).sum(1)
al=np.array(list(itertools.product(range(A),repeat=S)));mix=lambda p:p*(1-1e-6)+1e-6/A;best=max(pay(mix(np.eye(A)[al[k:k+512]])).max() for k in range(0,len(al),512))
th=np.zeros((B,S,A));V=np.zeros((B,S));rho=np.zeros(B);x=np.zeros(B,int);tot=np.zeros(B);out=[];every=100;w=0
for t in range(N):
    q=th[i,x];p=np.exp(q-q.max(1,keepdims=True));p/=p.sum(1,keepdims=True);n1,n2,n3=(np.tile(z,nb) for z in(r.random(L),r.random(L),r.standard_normal(L)))
    a=np.minimum((n1[:,None]>p.cumsum(1)).sum(1),A-1);y=(n2[:,None]>cP[x,a]).sum(1);d=R[x,a]+n3-rho+V[i,y]-V[i,x];V[i,x]+=.03*d;rho+=.003*d;sc=-p;sc[i,a]+=1;th[i,x]+=(BE*d)[:,None]*sc;x=y
    if t%every==0 or t in(2999,N-1):
        p=np.exp(th-th.max(2,keepdims=True));p/=p.sum(2,keepdims=True);g=best-pay(mix(p))
        if t%every==0:tot+=g*every
        if t in(2999,N-1):out.append((tot/(t+1),g))
print('body %d | best pay %.3f'%(sd,best))
for b in range(nb):
    k=slice(b*L,b*L+L);print('   acts step %.2f | '%bet[b]+' | '.join('%d turns: given up %.4f +- %.4f, spread %.3f, stuck %.2f'%(n,m[k].mean(),m[k].std()/L**.5,m[k].std(),(g[k]>.05*best).mean()) for n,(m,g) in zip((3000,N),out)))

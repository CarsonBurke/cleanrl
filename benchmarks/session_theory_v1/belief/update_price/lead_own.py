# lead.py's critic when the acts are chosen from it. Logits theta += beta (score) delta each turn, critic V at step eta, so the direction of the move turns by itself and errors can feed back.
# Direction g = running mean of the moves at rate eta (same number as the critic's, nothing new), X = centred g of the act taken, U = head with reward X delta. Lead each turn: V += U, rho += rho'. Start: even acts, V=0. Same luck in both arms.
# Reported: pay given up a turn against the best rule, over the whole life and its last tenth; rms error of V against the exact one for the acts of the moment (whole life).
import sys,itertools,numpy as np
sd=int(sys.argv[1]);r=np.random.default_rng(sd);S,A,L,N=6,4,200,30000;P=r.dirichlet(np.ones(S)*.4,(S,A));R=r.normal(size=(S,A));cP=P.cumsum(2);cP[...,-1]=1
eta=np.array([.003,.01,.03,.1]);bet=np.array([.003,.01,.03]);sh=(2,3,4,L);B=int(np.prod(sh));E1=np.broadcast_to(eta[None,None,:,None],sh).ravel();BE=np.broadcast_to(bet[None,:,None,None],sh).ravel();lead=np.broadcast_to(np.array([0.,1.])[:,None,None,None],sh).ravel()
def solve(p):
    K=np.einsum('bxu,xuy->bxy',p,P);q=(p*R).sum(2);M=np.zeros((len(p),S+1,S+1));M[:,:S,:S]=np.eye(S)-K;M[:,:S,S]=1;M[:,S,0]=1;z=np.linalg.solve(M,np.concatenate([q,np.zeros((len(p),1))],1)[...,None])[...,0]
    M2=np.transpose(np.eye(S)-K,(0,2,1)).copy();M2[:,-1]=1;b=np.zeros((len(p),S,1));b[:,-1]=1;return z[:,:S],np.linalg.solve(M2,b)[...,0],z[:,S]
al=np.array(list(itertools.product(range(A),repeat=S)));best=max(solve(np.eye(A)[al[k:k+512]]*.999999+2.5e-7)[2].max() for k in range(0,len(al),512))
th=np.zeros((B,S,A));V=np.zeros((B,S));U=np.zeros((B,S));g=np.zeros((B,S,A));rho=np.zeros(B);dr=np.zeros(B);x=np.zeros(B,int);i=np.arange(B);J=[];Er=[]
for t in range(N):
    q=th[i,x];p=np.exp(q-q.max(1,keepdims=True));p/=p.sum(1,keepdims=True);n1,n2,n3=(np.tile(z,B//L) for z in(r.random(L),r.random(L),r.standard_normal(L)))
    a=np.minimum((n1[:,None]>p.cumsum(1)).sum(1),A-1);y=(n2[:,None]>cP[x,a]).sum(1);gx=g[i,x];X=gx[i,a]-(p*gx).sum(1);d=R[x,a]+n3-rho+V[i,y]-V[i,x];du=X*d-dr+U[i,y]-U[i,x]
    V[i,x]+=E1*d;rho+=.1*E1*d;U[i,x]+=E1*du;dr+=.1*E1*du;sc=-p;sc[i,a]+=1;mv=(BE*d)[:,None]*sc;th[i,x]+=mv;g*=(1-E1)[:,None,None];g[i,x]+=E1[:,None]*mv;V+=(lead*1.)[:,None]*U;rho+=lead*dr;x=y
    if t%600==599:
        p=np.exp(th-th.max(2,keepdims=True));p/=p.sum(2,keepdims=True);v,mu,j=solve(p*.9999+.000025);z=V-v;z-=(z*mu).sum(1,keepdims=True);J.append(best-j);Er.append((z*z*mu).sum(1))
J=np.array(J).reshape(-1,*sh);Er=np.array(Er).reshape(-1,*sh);w=J.mean(0);la=J[-5:].mean(0);er=Er.mean((0,-1))**.5
print('body %d | best pay %.3f'%(sd,best))
for b in range(3):
    for e in range(4):
        dd=w[1,b,e]-w[0,b,e];print('   acts %.3f critic %.3f | given up, whole life: trails %.4f leads %.4f (change %+.4f +- %.4f) | last tenth %.4f %.4f | error of V %.3f %.3f'%(bet[b],eta[e],w[0,b,e].mean(),w[1,b,e].mean(),dd.mean(),dd.std()/L**.5,la[0,b,e].mean(),la[1,b,e].mean(),er[0,b,e],er[1,b,e]))

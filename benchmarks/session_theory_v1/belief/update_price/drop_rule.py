# Astra's rule with the finite drop of doubt: u = argmax sqrt(tr P - tr P+(u)) / (tr P + |u-m|^2), exact Gaussian writes, reading F(u)th + unit noise, th ~ N(0,I) in 2 directions. Twice the loss at several N against H_N = E sum_t sum_i 1/(t l_i + sqrt t), l_i of F'F at the true th. Also always the mean (tiny start 1e-3 so it can leave nought).
import numpy as np,sys
kind=sys.argv[1];B=64;sd=int(sys.argv[2]);g=np.random.default_rng(100+sd);R=np.array([[0,-1.],[1,0]])
FF={'pay only':lambda u:u[...,None,:],'pay twice':lambda u:np.stack([u,u],-2),'pay and quarter turn':lambda u:np.stack([u,u@R.T],-2),'pay and a fixed sideways .3':lambda u:np.stack([u,np.broadcast_to([0,.3],u.shape)],-2)}[kind]
ang=np.linspace(0,2*np.pi,40,endpoint=False);rad=np.r_[0,np.logspace(-1.5,.8,12)];off=(rad[:,None,None]*np.stack([np.cos(ang),np.sin(ang)],-1)[None]).reshape(-1,2);Ns=[100,1000,10000]
th=g.normal(size=(B,2));big=np.random.default_rng(2).normal(size=(4000,2));lam=np.clip(np.linalg.eigvalsh(np.einsum('bij,bik->bjk',FF(big),FF(big))),0,None);t=np.arange(1,Ns[-1]+1.);H=np.zeros(len(t))
for i in range(0,4000,200):H+=(1/(lam[i:i+200].reshape(-1,1)*t+t**.5)).sum(0)/4000
H=np.cumsum(H);Bc=[np.minimum(N**.5,1/np.maximum(lam,1e-12)).sum(1).mean() for N in Ns]
for rule in('speed per loss',):
    m=np.zeros((B,2));m[:,0]=1e-3*(rule!='speed per loss');P=np.tile(np.eye(2),(B,1,1));L=np.zeros(B);out=[];q=np.random.default_rng(300+sd);turn=np.random.default_rng(4)
    for n in range(1,Ns[-1]+1):
        if rule=='speed per loss':
            r=np.trace(P,axis1=1,axis2=2);a=turn.uniform(0,2*np.pi/40);c,s=np.cos(a),np.sin(a);o=off@np.array([[c,s],[-s,c]]);U=m[:,None]+r[:,None,None]**.5*o[None];F=FF(U);FP_=np.einsum('bkij,bjl->bkil',F,P);S_=np.einsum('bkij,bklj->bkil',FP_,F)+np.eye(F.shape[2]);sc=np.sqrt(np.maximum(np.einsum('bkij,bkij->bk',FP_,np.linalg.solve(S_,FP_)),0))/(r[:,None]+((U-m[:,None])**2).sum(2));u=U[np.arange(B),sc.argmax(1)]
        else:u=m
        L+=((u-th)**2).sum(1);F=FF(u);FP=F@P;S=FP@F.transpose(0,2,1)+np.eye(F.shape[1]);y=np.einsum('bij,bj->bi',F,th-m)+q.normal(size=F.shape[:2]);K=np.linalg.solve(S,FP);m=m+np.einsum('bij,bi->bj',K,y);P=P-FP.transpose(0,2,1)@K;P=(P+P.transpose(0,2,1))/2
        if n in Ns:out.append('N %d: %.0f +- %.0f (H_N %.0f, B %.1f)'%(n,L.mean(),L.std()/B**.5,H[n-1],Bc[Ns.index(n)]))
    print('%-28s %-16s %s'%(kind,'finite drop',' | '.join(out)),flush=True)

# Rule without a threshold, act = largest (turns left) x (fall in doubt of th) - (step off the guess)^2, in the model of offset.py.
# Errors that repeat, in the prior. y = u'th + b[place] + noise 1, th ~ N(0,I_d), each place's b ~ N(0,1) lasting, pay y - |u|^2/2, place drawn by chance each turn and seen. Rule: act = largest sqrt(fall in doubt of th at this place's reading) / (doubt + squared step off the guess). 'carries b' holds th and all b jointly; 'takes it for noise' holds th alone with noise 1 + 1; 'blind' with noise 1. Twice the loss; error of the guess over what it thinks. How often a turn's act differs in side from the last one at the same place (1 direction only).
import numpy as np,sys
d,K=int(sys.argv[1]),int(sys.argv[2]);B=96;Ns=[100,1000,4000];g0=np.random.default_rng(5)
rad=np.r_[0,np.logspace(-2.5,0,14)]
def run(kind,NN):
    Ns=[NN];R0=2*(d*NN**.5)**.5
    g=np.random.default_rng(1);th=g.normal(size=(B,d));b=g.normal(size=(B,K));D=d+(K if kind=='carries b' else 0);v=2. if kind=='takes it for noise' else 1.;m=np.zeros((B,D));P=np.tile(np.eye(D),(B,1,1));L=np.zeros(B);I=np.arange(B);last=np.zeros((B,K));alt=np.zeros(B);out=[]
    for t in range(1,Ns[-1]+1):
        k=g.integers(0,K,B);Pt=P[:,:d,:d];r=np.trace(Pt,axis1=1,axis2=2);w,V=np.linalg.eigh(Pt);dirs=np.concatenate([V.transpose(0,2,1),-V.transpose(0,2,1)],1)
        if d>1:z=g.normal(size=(B,2*d,d));z/=np.linalg.norm(z,axis=2,keepdims=True);dirs=np.concatenate([dirs,z,-z],1)
        U=(m[:,None,None,:d]+R0*rad[None,:,None,None]*dirs[:,None]).reshape(B,-1,d)
        S=np.einsum('bij,bkj->bki',Pt,U);c=np.zeros(U.shape[:2])
        if D>d:pb=P[I,:d,d+k];S=S+pb[:,None];c=2*np.einsum('bki,bi->bk',U,pb)+P[I,d+k,d+k][:,None]
        s=v+np.einsum('bij,bki,bkj->bk',Pt,U,U)+c;fall=(S**2).sum(2)/s;j=((NN-t)*fall-((U-m[:,None,:d])**2).sum(2)).argmax(1);u=U[I,j]
        if d==1:side=np.sign(u-m[:,:1])[:,0];p_=last[I,k];alt+=(p_*side<0);last[I,k]=np.where(side!=0,side,p_)
        L+=((u-th)**2).sum(1);y=(u*th).sum(1)+b[I,k]+g.normal(size=B);f=np.zeros((B,D));f[:,:d]=u
        if D>d:f[I,d+k]=1.
        Pf=np.einsum('bij,bj->bi',P,f);q=v+(f*Pf).sum(1);m=m+Pf*((y-(f*m).sum(1))/q)[:,None];P=P-Pf[:,:,None]*Pf[:,None]/q[:,None,None]
        if t in Ns:out.append('%.0f +- %.0f, error over thought %.1f'%(L.mean(),L.std()/B**.5,((m[:,:d]-th)**2).sum(1).mean()/np.trace(P[:,:d,:d],axis1=1,axis2=2).mean()))
    print('d %d places %d N %d turns-left rule | %s%s'%(d,K,NN,' | '.join(out),' | switches side at a place %.0f%%'%(100*alt.mean()/Ns[-1]) if d==1 else ''),flush=True)
print('d %d places %d: floor with one unknown error 2d(sqrt(N+1)-1) = %s, sqrt2 x 2d sqrt N = %s'%(d,K,[round(2*d*((N+1)**.5-1)) for N in Ns],[round(2**1.5*d*N**.5) for N in Ns]))
for NN in Ns:run('carries b',NN)

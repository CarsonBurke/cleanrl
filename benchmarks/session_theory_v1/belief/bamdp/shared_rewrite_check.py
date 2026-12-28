# Known random smooth bodies (no learning, no search). One write of a shared rule from exact slopes; is the revision D negative?
import numpy as np
r=np.random.default_rng(8); N,T=4000,20
M=r.normal(size=(N,2,2))*.8; b=r.normal(size=(N,2)); c0=r.normal(size=(N,2))*.5; tgt=r.normal(size=(N,2)); x0=r.normal(size=(N,2))
cent=np.stack(np.meshgrid(np.linspace(-1.5,1.5,7),np.linspace(-1.5,1.5,7)),-1).reshape(-1,2)
def phi(x,kind):
    if kind=='linear': return np.c_[x,np.ones(len(x))]
    q=np.exp(-((x[:,None]-cent)**2).sum(-1)/(2*kind**2)); return q/np.linalg.norm(q,axis=1,keepdims=True)
def step(x,a):
    y=np.tanh(np.einsum('nij,nj->ni',M,x)+b*a[:,None]+c0); return -((y-tgt)**2).sum(1)-.05*a**2,y
def run(x,w,kind,k,first=None):
    s=0;xs=[]
    for i in range(k):
        xs.append(x);a=(phi(x,kind)*w).sum(1)
        if i==0 and first is not None:a=first
        p,x=step(x,a);s=s+p
    return s,xs
def slope(x,w,kind,k):
    a=(phi(x,kind)*w).sum(1);h=1e-5; return (run(x,w,kind,k,a+h)[0]-run(x,w,kind,k,a-h)[0])/(2*h)
print('kind, |write|, rows used -> P(D<0), P(net g+D<0), mean net')
for kind in(.15,.5,'linear'):
    n=3 if kind=='linear' else 49; w=r.normal(size=(N,n))*.5
    _,xs=run(x0,w,kind,T); ph=[phi(x,kind) for x in xs]; sl=[slope(x,w,kind,T-i) for i,x in enumerate(xs)]
    wo=w+r.normal(size=w.shape)*.5; _,xo=run(r.normal(size=(N,2)),wo,kind,T)
    dirs={'this row':ph[0]*sl[0][:,None],'whole coming path':sum(p*s[:,None] for p,s in zip(ph,sl)),
          'path of an older rule':sum(phi(x,kind)*slope(x,w,kind,T-i)[:,None] for i,x in enumerate(xo))}
    base=run(x0,w,kind,T)[0]
    for nm,d in dirs.items():
        for eta in(.01,.5):
            w2=w+eta*d/(np.linalg.norm(d,axis=1,keepdims=True)+1e-12)
            a2=(phi(x0,kind)*w2).sum(1); g=run(x0,w,kind,T,a2)[0]-base; net=run(x0,w2,kind,T)[0]-base; D=net-g
            print(kind,eta,nm,'%.3f %.3f %+.4f'%((D<-1e-9).mean(),(net<-1e-9).mean(),net.mean()))

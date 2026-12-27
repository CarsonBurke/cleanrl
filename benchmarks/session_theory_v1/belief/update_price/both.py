# Uneven doubt at birth. Pay only, H = I. The act: best guess plus a step of energy tr P along the coordinate most in doubt, its sign drawn evenly (even signs keep a coordinate-wise belief right for the part of the reading square to the guess). Memories: exact (d^2 numbers); a doubt for each coordinate (d); 'both': one doubt along the best guess and one per coordinate for what is square to it (d+1), total kept; the weights and two numbers, as if doubt were even. Twice the loss; error against what the memory thinks.
import numpy as np,sys
d=int(sys.argv[1]);B=200;Ns=[100,1000,10000];lam=np.logspace(0,-float(sys.argv[2]),d)
def run(kind):
    g=np.random.default_rng(1);th=g.normal(size=(B,d))*lam**.5;m=np.zeros((B,d));L=np.zeros(B);out=[];P=np.tile(np.diag(lam),(B,1,1)) if kind=='exact' else None;p=np.tile(lam,(B,1));ps=np.full(B,lam.mean());pa=ps.copy();I=np.arange(B)
    for t in range(1,Ns[-1]+1):
        sg=g.choice([-1.,1.],size=B);z=np.zeros((B,d))
        if kind=='both':
            n=np.linalg.norm(m,axis=1,keepdims=True);h=np.where(n>1e-9,m/np.maximum(n,1e-9),0);q=p*(1-2*h*h)+h*h*(h*h*p).sum(1,keepdims=True)+pa[:,None]*h*h;i=q.argmax(1);r=q.sum(1)
        elif kind=='two':
            i=g.integers(0,d,B);r=(d-1)*ps+pa
        else:
            q=np.einsum('bii->bi',P) if kind=='exact' else p;i=q.argmax(1);r=q.sum(1)
        z[I,i]=sg*r**.5;u=m+z;L+=((u-th)**2).sum(1);y=(u*th).sum(1)+g.normal(size=B)
        if kind=='exact':
            Pu=np.einsum('bij,bj->bi',P,u);s=1+(u*Pu).sum(1);m=m+Pu*((y-(u*m).sum(1))/s)[:,None];P-=Pu[:,:,None]*Pu[:,None,:]/s[:,None,None]
        elif kind=='both':
            sd=lambda x:x-h*(h*x).sum(1,keepdims=True);Pu=sd(p*sd(u))+(pa*(h*u).sum(1))[:,None]*h;s=1+(u*Pu).sum(1);T=r-(Pu**2).sum(1)/s;m=m+Pu*((y-(u*m).sum(1))/s)[:,None];h2=m/np.maximum(np.linalg.norm(m,axis=1,keepdims=True),1e-12)
            a2=(p*sd(h2)**2).sum(1)+pa*(h*h2).sum(1)**2-(Pu*h2).sum(1)**2/s;w=sd(Pu);p=np.maximum(p-w*w/s[:,None],1e-12);p*=((T-a2)/np.maximum((p*(1-h2*h2)).sum(1),1e-12))[:,None];pa=a2
        elif kind=='each':
            Pu=p*u;s=1+(u*Pu).sum(1);m=m+Pu*((y-(u*m).sum(1))/s)[:,None];p=p-Pu**2/s[:,None]
        else:
            n=np.linalg.norm(m,axis=1,keepdims=True);h=np.where(n>1e-9,m/np.maximum(n,1e-9),0);Pu=ps[:,None]*u+((pa-ps)*(h*u).sum(1))[:,None]*h;s=1+(u*Pu).sum(1);m=m+Pu*((y-(u*m).sum(1))/s)[:,None];tr=(d-1)*ps+pa-(Pu**2).sum(1)/s;h2=m/np.maximum(np.linalg.norm(m,axis=1,keepdims=True),1e-12);pa=ps+(pa-ps)*(h*h2).sum(1)**2-(Pu*h2).sum(1)**2/s;ps=(tr-pa)/(d-1)
        if t in Ns:out.append('%.0f +- %.0f, error %.4f thought %.4f'%(L.mean(),L.std()/B**.5,((m-th)**2).sum(1).mean(),(np.einsum('bii->b',P) if kind=='exact' else p.sum(1) if kind=='each' else T if kind=='both' else (d-1)*ps+pa).mean()))
    tau=[N**-.5 for N in Ns];fl=[np.where(lam>c,2*N**.5-1/lam,N*lam)for c,N in zip(tau,Ns)];print('d %d doubt over 10^%s %-5s | %s | floor about %s'%(d,sys.argv[2],kind,' | '.join(out),[round(f.sum()-f.max()) for f in fl]),flush=True)
run('both')

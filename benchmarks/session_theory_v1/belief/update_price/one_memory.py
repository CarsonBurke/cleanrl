# The memory that finds its own directions, now in the looking model of uneven.py/both.py (pay only, act = guess +- sqrt(tr P) along the coordinate most in doubt). Information = J (each weight) + V V'; at 2k columns the k strongest are kept, the rest booked to each weight. N to 3,000. Loss and error against the exact memory with its own acts on the same luck.
import numpy as np,sys
d=int(sys.argv[1]);lam=np.logspace(0,-float(sys.argv[2]),d);B=96;Ns=[100,1000,3000];base=[]
def run(k):
    g=np.random.default_rng(1);th=g.normal(size=(B,d))*lam**.5;m=np.zeros((B,d));L=np.zeros(B);out=[];I=np.arange(B);P=np.tile(np.diag(lam),(B,1,1));J=np.tile(1/lam,(B,1));V=np.zeros((B,d,2*max(k,1)));c=0;ix=np.arange(d)
    for t in range(1,Ns[-1]+1):
        q=np.einsum('bii->bi',P);i=q.argmax(1);r=q.sum(1);z=np.zeros((B,d));z[I,i]=g.choice([-1.,1.],size=B)*r**.5;u=m+z;L+=((u-th)**2).sum(1);y=(u*th).sum(1)+g.normal(size=B)
        Pu=np.einsum('bij,bj->bi',P,u);s=1+(u*Pu).sum(1);m=m+Pu*((y-(u*m).sum(1))/s)[:,None];P=P-Pu[:,:,None]*Pu[:,None,:]/s[:,None,None]
        if k:
            V[:,:,c]=u;c+=1
            if c==2*k:
                U,S,_=np.linalg.svd(V,full_matrices=False);W=U*S[:,None,:];J=J+(W[:,:,k:]**2).sum(2);V=np.zeros_like(V);V[:,:,:min(k,W.shape[2])]=W[:,:,:k];c=k
                A=V[:,:,:k]@V[:,:,:k].transpose(0,2,1);A[:,ix,ix]+=J;P=np.linalg.inv(A)
        if t in Ns:
            e=((m-th)**2).sum(1).mean();T=np.einsum('bii->b',P).mean()
            if not k:base.append(L.mean())
            out.append('%.0f +- %.0f (%.2fx), error over thought %.2f'%(L.mean(),L.std()/B**.5,L.mean()/base[len(out)],e/T))
    print('d %d doubt over 10^%s %-12s | %s'%(d,sys.argv[2],'keeps %d'%k if k else 'exact',' | '.join(out)),flush=True)
for k in[int(x) for x in sys.argv[3].split(',')]:run(k)

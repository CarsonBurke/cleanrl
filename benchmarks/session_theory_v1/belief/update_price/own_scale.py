# Price without a life length: worth(u) = tr(HP) s(u)/mean of s over readings lived and this one, s = q'PHPq/(1+q'Pq), q = (u,1)/sqrt v, H on the wanted weights only. Act: least |u-m|^2 - worth. One memory, pay error b unknown. Two forms of the mean: rows scored by the doubt now ('now'), or each when it was read ('then').
import numpy as np,sys
d,N,B,free=int(sys.argv[1]),int(sys.argv[2]),int(sys.argv[3]),float(sys.argv[4])      # free: size of a chance shift of the act that costs nothing (0: none)
steps=np.geomspace(.003,10,36);marks=[N//16,N//4,N]
def run(kind):
    g=np.random.default_rng(1);th=g.normal(size=(B,d));b=g.normal(size=B);J=np.tile(np.eye(d+1),(B,1,1));h=np.zeros((B,d+1));L=np.zeros(B);S=np.zeros(B);C=np.zeros((B,d+1,d+1));out=[]
    for t in range(1,N+1):
        P=np.linalg.inv(J);m=np.einsum('bij,bj->bi',P,h)[:,:d];z=free*g.normal(size=(B,d));Hm=P[:,:,:d]@P[:,:d,:]         # P H P
        W=np.linalg.eigh(P[:,:d,:d])[1].transpose(0,2,1);l=P[:,:d,d];l=l/(np.linalg.norm(l,axis=1,keepdims=True)+1e-30);D=np.concatenate([W,l[:,None]],1);D=np.concatenate([D,-D],1)
        E=np.concatenate([np.zeros((B,1,d)),(D[:,:,None]*steps[None,None,:,None]).reshape(B,-1,d)],1);U=m[:,None]+E;F=np.concatenate([U+z[:,None],np.ones((B,U.shape[1],1))],2)
        s=((F@Hm)*F).sum(2)/(1+((F@P)*F).sum(2));cost=(E**2).sum(2);tr=np.trace(P[:,:d,:d],axis1=1,axis2=2)
        ms=(((Hm*C).sum((1,2)) if kind=='now' else S)[:,None]+s)/t
        i=(cost-tr[:,None]*s/(ms+1e-300)).argmin(1);u=U[np.arange(B),i];f=F[np.arange(B),i];S+=s[np.arange(B),i];C+=f[:,:,None]*f[:,None]
        L+=((u-th)**2).sum(1);y=(f[:,:d]*th).sum(1)+b+g.normal(size=B);J=J+f[:,:,None]*f[:,None];h=h+f*y[:,None]
        if t in marks:out.append('N %d: %.1f +- %.1f'%(t,L.mean(),L.std()/B**.5)+(' = %.2f sqrt N'%(L.mean()/t**.5)))
    print('d %d free shift %g mean of scores %-4s | '%(d,free,kind)+' | '.join(out),flush=True)
for k in('now','then'):run(k)

# Which shape of act spread buys weights cheapest? Exact, on the hill of spread_price.py: product of (spread cost E tr H S) and (error loss tr G A^-1, A = E J'H S H J). 1/bend gives p*d always; the best shape by a multiplicative ascent, with its own optimality check.
import numpy as np
def root(M):e,v=np.linalg.eigh(M);return v@np.diag(np.sqrt(np.maximum(e,0)))@v.T
rg=np.random.default_rng(0);d=3
print(' p  n bends | over p*d: even spread | best shape (gap to its bound) | cost share of the dearest half of places under best')
for p,n in((12,4),(12,8),(12,40),(48,40),(120,40)):
    for hard in(0.,.5,1.):
        r=[]
        for _ in range(10):
            J=rg.normal(size=(n,d,p));
            if p==n*d:J=np.eye(p).reshape(n,d,p)
            Q=[np.linalg.qr(rg.normal(size=(d,d)))[0] for _ in range(n)];H=np.array([q@np.diag(10**rg.uniform(-hard,hard,d))@q.T for q in Q]);Hh=np.array([root(h) for h in H])
            K=np.einsum('nab,nbc->nac',Hh,J);G=np.einsum('nab,nac->bc',K,K)/n
            val=lambda X:(np.trace(X,axis1=1,axis2=2).mean()*np.trace(G@np.linalg.inv(np.einsum('nab,nac,ncd->bd',K,X,K)/n)))
            X=np.repeat(np.eye(d)[None],n,0)
            for i in range(1500):
                Ai=np.linalg.inv(np.einsum('nab,nac,ncd->bd',K,X,K)/n);W=np.einsum('nab,bc,ndc->nad',K,Ai@G@Ai,K) # value of spread, per unit of cost
                R=np.array([root(x) for x in X]);X=np.array([a@root(b@w@b)@a for a,b,w in zip(R,R,W)]) if False else np.array([a@root(a@w@a)@a for a,w in zip([root(root(x)) for x in X],W)]);X/=np.trace(X,axis1=1,axis2=2).mean()/d
            Ai=np.linalg.inv(np.einsum('nab,nac,ncd->bd',K,X,K)/n);W=np.einsum('nab,bc,ndc->nad',K,Ai@G@Ai,K);top=np.linalg.eigvalsh(W).max();gap=top*d/np.trace(G@Ai) # 1 at the optimum
            c=np.sort(np.trace(X,axis1=1,axis2=2));r.append((val(H)/(p*d),val(X)/(p*d),gap,c[n//2:].sum()/c.sum()))
        print('%3d %2d 10^+-%.1f | %.2f | %.2f (%.2f) | %.2f'%(p,n,hard,*np.mean(r,0)),flush=True)

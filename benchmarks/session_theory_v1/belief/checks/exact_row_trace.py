"""The exact write of value rows, one at a time, with levels unknown: the trace it needs, and what other writes lose."""
import numpy as np
g=np.random.default_rng(0);s=1.
def run(n,m,gam,R=400):
    e={k:[] for k in('exact','iid','td .02','td .1')}
    for r in range(R):
        D=g.normal(size=(n,m));h=g.normal(size=n)*s;th=g.normal(size=m)
        y=h-gam*np.append(h[1:],0)+D@th
        U=1e6*np.eye(m);b=np.zeros(m);lam=None
        for i in range(n):
            q=1+gam**2 if i<n-1 else 1.
            if lam is None:lam=q;d=D[i];ys=y[i]
            else:c=gam/lam;lam=q-gam**2/lam;d=D[i]+c*d;ys=y[i]+c*ys
            k=U@d/(s*s*lam+d@U@d);b=b+k*(ys-d@b);U=U-np.outer(k,d@U)
        if r==0:
            B=np.eye(n)-gam*np.eye(n,k=1);E=np.linalg.solve(B,D);print('  write equals batch:',np.abs(np.linalg.inv(E.T@E/s**2+1e-6*np.eye(m))-U).max()/np.abs(U).max())
        e['exact'].append(((b-th)**2).mean());e['iid'].append(((np.linalg.lstsq(D,y,rcond=None)[0]-th)**2).mean())
        for eta in(.02,.1):
            w=np.zeros(m)
            for i in range(n):w=w+eta*D[i]*(y[i]-D[i]@w)
            e[f'td {eta:g}'.replace('0.','.')].append(((w-th)**2).mean())
    return {k:float(f'{np.mean(v):.2g}') for k,v in e.items()},s*s*(1+(1-1/n)*gam**2)/(n-m-1)
for gam in(.99,1.):
    for n in(100,1000):print(gam,n,*run(n,6,gam))

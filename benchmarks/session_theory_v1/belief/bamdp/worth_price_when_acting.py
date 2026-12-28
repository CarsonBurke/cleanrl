"""Same toy as once_check, no backward pass: departure sized at the time of acting from the memory's own precision and the turns left.
Cost psi^2/2, saving m/2*(1/P-1/(P+psi^2/s^2)) -> P+psi^2/s^2 = sqrt(m)/s."""
import numpy as np
n=600;T=4000;L=100
for s in(1.,5.,20.):
    for rec in(0,1):
        g=np.random.default_rng(1);out=[]
        for arm in('greedy','own spread'):
            g=np.random.default_rng(1);loss=np.zeros(n);th=g.standard_normal(n);S=np.zeros(n);P=np.ones(n)
            for t in range(T):
                if rec and t%L==0:th=g.standard_normal(n);S=np.zeros(n);P=np.ones(n)
                m=(L-t%L if rec else T-t)-1;psi=np.sqrt(np.maximum(0,s*np.sqrt(m)-s*s*P)) if arm!='greedy' else 0*P
                u=S/P+psi*np.where(g.random(n)<.5,-1,1);y=th*u+s*g.standard_normal(n);loss+=(u-th)**2/2;S+=u*y/s**2;P+=u*u/s**2
            out.append('%s %.0f+-%.0f'%(arm,loss.mean(),loss.std()/n**.5))
        print('reading sd',s,'recur' if rec else 'one unknown',out)
# Astra's span claim
def inspan(A,Vs):
    f=lambda X:X[np.triu_indices(len(X))]*1.;B=np.array([f(v) for v in Vs]).T;return np.linalg.norm(B@np.linalg.lstsq(B,f(A),rcond=None)[0]-f(A))<1e-9*np.linalg.norm(f(A))
g=np.random.default_rng(0);p=6;E=np.linalg.qr(g.standard_normal((p,p)))[0];z=g.standard_normal(p)
for r in(1,2,3,6):
    M=np.eye(p) if r==6 else g.standard_normal((4,r))@g.standard_normal((r,p));res=[]
    for k in range(1,p):
        v=[M@E[:,i]*z[i] for i in range(k)];new=M@np.outer(E[:,k],E[:,k])@M.T;own=[np.outer(a,a) for a in v]
        # realised gain once later directions are read: v'Hv/2+v'H e_after, e_after=sum of later known shifts
        full=[np.outer(v[i],v[i])/2+(np.outer(v[i],sum(v[i+1:],0*v[0]))+np.outer(sum(v[i+1:],0*v[0]),v[i]))/2 for i in range(k)]
        pair=[np.outer(a,b)+np.outer(b,a) for a in v for b in v];res.append((inspan(new,own),inspan(new,pair)))
    print('rank M',r,'new row determined after k=1..5 priced shifts: own squares',[int(a) for a,_ in res],' with cross products too',[int(b) for _,b in res])

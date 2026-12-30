# the same descent on the two-row trap (320), from its wrong rest and from 300 random weights. Rows: 3 first rows, 6 last rows, means known.
import numpy as np
from scipy.optimize import linprog
for e in(.2,.1,.03,.01):
    l=np.array([e,-1,1-e]);N=l@l;Q=np.linalg.svd(l[None])[2][1:];F=np.hstack([np.outer(l,[-1,1])*e*e/N,Q.T]);Z=np.zeros((3,2))
    A=np.hstack([np.array([[1,0],[e,1-e],[0,1]]),Z]);B=np.hstack([np.array([[0,0],[0,1-2*e],[0,(1-2*e)/(1-e)]]),Z]);X=np.vstack([A,B]);y=X[:,:2].sum(1)
    sc=lambda w,c:c[0]*np.ptp(F@w-np.maximum(A@w,B@w))+c[1]*np.ptp(X@w-y)
    def step(w,c):                                                               # vars w4,U0,L0,U1,L1,v3
        P=np.where((A@w>=B@w)[:,None],A,B);M=[];b=[]
        def add(X4,cols,rhs):
            m=np.zeros((len(X4),11));m[:,:4]=X4
            for j,v in cols:m[:,j]=v
            M.append(m);b.append(rhs)
        z=np.zeros(3);add(F-P,[(4,-1)],z);m=np.zeros((3,11));m[:,:4]=-F;m[:,5]=1;m[:,8:]=np.eye(3);M.append(m);b.append(z)
        for G in(A,B):m=np.zeros((3,11));m[:,:4]=G;m[:,8:]=-np.eye(3);M.append(m);b.append(z)
        add(X,[(6,-1)],y);add(-X,[(7,1)],-y)
        o=linprog(np.r_[np.zeros(4),c[0],-c[0],c[1],-c[1],0,0,0],np.vstack(M),np.concatenate(b),bounds=(None,None),method='highs');return o.x[:4]
    r=np.random.default_rng(1);bad=0;worst=0
    # wrong rest: last scores (u,v)=(-1/7,1), first scores fitted to their targets
    w=np.array([-1/7,1,0,0]);t=np.maximum(A@w,B@w);w[2:]=np.linalg.lstsq(F[:,2:],t-F[:,:2]@w[:2],rcond=None)[0]
    for k,s in enumerate([w]+[r.standard_normal(4)*3 for _ in range(300)]):
        c=[1.,2.];g=sc(s,c);g0=g
        for i in range(50):
            n=step(s,c);h=sc(n,c)
            if h>g-1e-9:break
            s,g=n,h
        loss=1-np.where(A@s>=B@s-1e-9,1,B[:,:2].sum(1)).mean()
        if k==0:print('e',e,'from the wrong rest: score %.3f -> %.1e, A score %.3f, loss %.3f'%(g0,g,s[0],loss),end=' | ')
        else:bad+=loss>1e-6 or g>1e-6
    print('random starts ending wrong',bad,'of 300')

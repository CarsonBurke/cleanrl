# (319)-(320): exact least-squares re-solve on a fixed lived law, four weights, right worth in the class. t = chance of B in context 1.
import numpy as np
for e in (.2,.1,.03,.01):
    l=np.array([e,-1,1-e]); N=l@l; Q=np.linalg.svd(l[None])[2][1:]            # q = l e^2 (v-u)/N + Q'c ; weights (u,v,c1,c2)
    F=np.hstack([np.outer(l,[-1,1])*e*e/N,Q.T])
    A=np.array([[1,0],[e,1-e],[0,1]]); B=np.array([[0,0],[0,1-2*e],[0,(1-2*e)/(1-e)]]); Z=np.zeros((3,2)); A=np.hstack([A,Z]); B=np.hstack([B,Z])
    p=[e**3/16,e**3/16,.5]
    def solve(pb):                                                               # pb = chance of B per context in the evaluated policy
        G=np.zeros((4,4)); g=np.zeros(4)
        for i in range(3):
            G+=np.outer(F[i],F[i]-(1-pb[i])*A[i]-pb[i]*B[i])/3
            for x,w in((A[i],p[i]),(B[i],1-p[i])): G+=np.outer(x,x)*w/3; g+=x*(x[:2].sum())*w/3
        return np.linalg.solve(G,g)
    out=[]
    pb=np.array([.5,0,0])
    for k in range(5):
        w=solve(pb); pay=((1-pb)*A[:,:2].sum(1)+pb*B[:,:2].sum(1)).mean(); out.append('A score %+.3f loss %.3f'%(w[0],1-pay)); pb=(B@w>A@w+1e-12).astype(float)
    w0=solve(np.zeros(3)); print('e',e,'| from always A:',np.round(w0[:2],4),'| from a fair tie:',' -> '.join(out),'| acts',pb)
    # the same life going on: mean rows really add up. n0 = lives lived before the lock, one life of mean rows of the greedy acts per step
    for n0 in (30,1000,30000):
        c=n0*np.array(p); n=n0; pb=np.array([1.,0,0]); path=[]; t=0; T=100*n0 if n0<30000 else 300000; step=1
        while t<T:
            c=c+step*(1-pb); n+=step; t+=step; p_=c/n; keep=p; p=p_; w=solve(pb); p=keep
            nb=(B@w>A@w+1e-12).astype(float)
            if (nb!=pb).any(): path.append((t,''.join('AB'[int(k)] for k in nb),round(float(w[0]),2)))
            pb=nb; step=max(1,t//2000)
        loss=1-((1-pb)*A[:,:2].sum(1)+pb*B[:,:2].sum(1)).mean()
        print('   lives before',n0,'then',t,'more: changes',len(path),path[:3],'last change at',path[-1][0] if path else None,'end acts',''.join('AB'[int(k)] for k in pb),'loss %.3f'%loss)

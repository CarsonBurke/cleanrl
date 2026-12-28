"""As scale_fit.py, but an outward read on a face votes too, one-sided: residual (q - B x) counts only while it still points outward."""
import numpy as np
exec(open(__import__("os").path.join(__import__("os").path.dirname(__import__("os").path.abspath(__file__)),"scale_fit.py")).read().split("def run(")[0])
class One(Fit):
    def __init__(s,d):super().__init__(d);s.B=[];s.q=[];s.o=[]
    def vote(s,J,a,q):
        s.B.append(np.append(J,-a));s.q.append(q);s.o.append(np.sign(q) if abs(a)>=1 and q*a>0 else 0)
        B,y,o=np.array(s.B),np.array(s.q),np.array(s.o);x=s.x;f=lambda x:np.sum(np.where((o!=0)&((y-B@x)*o<=0),0,y-B@x)**2)
        for _ in range(30):                                       # active-set Newton with halving; convex
            r=y-B@x;k=(o==0)|(r*o>0);M=B[k]
            n=np.linalg.pinv(M.T@M+1e-10*np.eye(len(x)))@(M.T@y[k]+1e-10*x)
            if n[-1]<0:n=np.append(np.linalg.pinv(M[:,:-1].T@M[:,:-1]+1e-10*np.eye(len(x)-1))@(M[:,:-1].T@y[k]+1e-10*x[:-1]),0.)
            t=1.;f0=f(x)
            while f(x+t*(n-x))>f0 and t>1e-6:t/=2
            if abs(t*(n-x)).max()<1e-9:break
            x=x+t*(n-x)
        s.x=x
def run(C,rows,T,sd,seed=0):
    e=np.random.default_rng(seed);f=C(1);L=[]
    for t in range(T):
        J,c=rows[t%len(rows)];J=np.array([float(J)]);a=f.act(J);b=P(c);L.append(((a-c)**2-(b-c)**2)/2);f.vote(J,a,c-a+sd*e.normal())
    return np.array(L)
T=1200
for n,r,best in(("strengths 1, 1/2, both want 1.5",[(1,1.5),(.5,1.5)],0),("wants 1.5 and 0",[(1,1.5),(1,0.)],.21875),("one place, wants 1.2",[(1,1.2)],0),("one place, wants .9",[(1,.9)],0)):
    for sd in(0,.3,1.):print(n,"| noise",sd,"|"," | ".join("%s: total above best %.2f, second half a turn %.5f"%(m,*np.mean([[ (L:=run(C,r,T,sd,s)).sum()-T*best,L[T//2:].mean()-best] for s in range(4)],0)) for m,C in(("dropped",Fit),("one-sided",One))))

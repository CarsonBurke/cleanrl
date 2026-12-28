"""Three ways to treat an outward read q on a face: drop it; ask B x >= q one-sided; ask only B x >= 0 one-sided ("stay at the limit")."""
import numpy as np
exec(open(__import__("os").path.join(__import__("os").path.dirname(__import__("os").path.abspath(__file__)),"one_sided.py")).read().split("def run(C")[0])
class Hold(One):
    def vote(s,J,a,q):
        if abs(a)>=1 and q*a>0:
            s.B.append(np.append(J,-a));s.q.append(0.);s.o.append(np.sign(a))
            if s.B[-1]@s.x*s.o[-1]>=-1e-9*np.abs(s.x).sum():return                       # already satisfied: the fit doesn't move
            raise ArithmeticError("a hold vote fails at the current fit")
        else:
            super().vote(J,a,q) if not(abs(a)>=1 and q*a>0) else None
            s.lev+=0
def run(C,rows,T,sd,seed=0,first=()):
    e=np.random.default_rng(seed);f=C(1);L=[]
    for t in range(T):
        J,c=first[t] if t<len(first) else rows[(t-len(first))%len(rows)];J=np.array([float(J)]);a=f.act(J);b=P(c);L.append(((a-c)**2-(b-c)**2)/2);f.vote(J,a,c-a+sd*e.normal())
    return np.array(L)
if __name__=="__main__":
    import sys
    T=900;A=(1,2.);B=(.5,.5)
    for n,r,first,best in(("Astra: A wants 2, B half strength wants .5",[A,B],[A],0),("strengths 1, 1/2, both want 1.5",[(1,1.5),(.5,1.5)],[],0),("one place, wants 1.2",[(1,1.2)],[],0),("wants 1.5 and 0",[(1,1.5),(1,0.)],[],.21875)):
        for sd in(0,.3,1.):
            print(n,"| noise",sd,"|"," | ".join("%s %.2f, late %.5f"%(m,*np.mean([[(L:=run(C,r,T,sd,s,first)).sum()-T*best,L[T//2:].mean()-best] for s in range(3 if sd else 1)],0)) for m,C in(("drop",Fit),("margin",One),("hold",Hold))),flush=True)

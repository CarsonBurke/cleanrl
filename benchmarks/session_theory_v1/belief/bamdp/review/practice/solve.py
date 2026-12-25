"""Own exact check of campaigns. A problem gives: start state, K, step(s,i) -> (mean loss, [(prob,next state)]).
Values are per unit chance of the state."""
from fractions import Fraction as Fr
import sys
sys.setrecursionlimit(100000)
class Solver:
    def __init__(s,start,K,step): s.start,s.K=start,K; s.c={}; s._step=step
    def step(s,x,i):
        k=(x,i)
        if k not in s.c: s.c[k]=s._step(x,i)
        return s.c[k]
    def bayes(s,x,n,memo=None):
        memo={} if memo is None else memo
        def V(x,n):
            if n==0: return 0
            if (x,n) in memo: return memo[x,n]
            r=min(l+sum(p*V(z,n-1) for p,z in o) for l,o in (s.step(x,i) for i in range(s.K)))
            memo[x,n]=r; return r
        return V(x,n)
    def plan(s,x0,n0,lam,eager):
        """minimiser of cost - lam*lasts among campaigns that do not stop at x0; returns plan dict, cost, lasts"""
        V={};A={}
        def v(x,n,root=False):
            if n==0: return -lam
            if not root and (x,n) in V: return V[x,n]
            q=[l+sum(p*v(z,n-1) for p,z in o) for l,o in (s.step(x,i) for i in range(s.K))]
            m=min(q); a=q.index(m)
            if not root and (m>0 or (m==0 and eager)): m,a=0,None
            if root: A['root']=a
            else: V[x,n]=m;A[x,n]=a
            return m
        val=v(x0,n0,True); W={}
        def w(x,n,root=False):
            if n==0: return (0,1)
            if not root and (x,n) in W: return W[x,n]
            a=A['root'] if root else A[x,n]
            if a is None: r=(0,0)
            else:
                l,o=s.step(x,a); c,q=l,0
                for p,z in o: c1,q1=w(z,n-1); c+=p*c1;q+=p*q1
                r=(c,q)
            if not root: W[x,n]=r
            return r
        c,q=w(x0,n0,True)
        return A,c,q,val
    def price(s,x,n,eager=True):
        A,c,q,_=s.plan(x,n,10**9,False)  # first: a campaign that (nearly) never stops
        lam=c/q
        while True:
            B,c,q,val=s.plan(x,n,lam,False)
            if val>=0: break
            lam=c/q
        if eager:
            E,c1,q1,val=s.plan(x,n,lam,True)
            if q1>0 and c1==lam*q1: return lam,E
        if q>0 and c==lam*q: return lam,B
        return lam,A if False else s.plan(x,n,lam,False)[0]
    def greedy(s,x,n,eager=True):
        """true loss of the agent that runs least-price campaigns one after another, exactly n episodes"""
        P={};M={}
        def start(x,n):
            if n==0: return 0
            if (x,n) in M: return M[x,n]
            if (x,n) not in P: P[x,n]=s.price(x,n,eager)[1]
            A=P[x,n]; mm={}
            def go(x,n,root=False):
                if n==0: return 0
                if not root and (x,n) in mm: return mm[x,n]
                a=A['root'] if root else A[x,n]
                if a is None: r=start(x,n)
                else:
                    l,o=s.step(x,a); r=l+sum(p*go(z,n-1) for p,z in o)
                if not root: mm[x,n]=r
                return r
            r=go(x,n,True); M[x,n]=r; return r
        return start(x,n)
def tape(w,y,f,cap):
    """worlds with weights w; y[i][k][om], f[i][k][om] for k<=cap, constant in k from cap on. state (counts, worlds left)"""
    K=len(y); M=len(w)
    def step(s,i):
        c,m=s; k=c[i]; tot=sum(w[o] for o in m); l=sum(w[o]*f[i][k][o] for o in m)/tot
        c2=c[:i]+(min(k+1,cap),)+c[i+1:]; g={}
        for o in m: g.setdefault(y[i][k][o],[]).append(o)
        return l,[(sum(w[o] for o in v)/tot,(c2,tuple(v))) for v in g.values()]
    return Solver(((0,)*K,tuple(range(M))),K,step)

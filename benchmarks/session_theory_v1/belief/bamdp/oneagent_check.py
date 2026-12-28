"""Exact enumeration checks for AstraOneAgent (8),(9),(12), bounds, (3), examples."""
import numpy as np
from collections import defaultdict
NX,NA,NR,NB,T=2,3,2,3,4
def run(seed):
    g=np.random.default_rng(seed)
    kern=g.dirichlet(np.ones(NR*NX)*.5,size=(NB,NX,NA)).reshape(NB,NX,NA,NR,NX)
    pay=g.normal(size=(T,NX,NA,NR)) # pay is a function of the observed row
    p,q=g.dirichlet(np.ones(NB),size=2)
    # histories: level t arrays: lik[h,b] , x[h]; child index = h*NA*NR*NX + (a,r,x')
    lik=[np.ones((1,NB))]; xs=[np.zeros(1,int)]; code=[np.zeros(1,int)]
    enc=g.integers(0,3,size=(T,3,NX,NA,NR,NX))
    for t in range(T):
        n=len(xs[t]); K=kern[:,xs[t]].transpose(1,0,2,3,4) # h,b,a,r,x'
        lik.append((lik[t][:,:,None,None,None]*K).transpose(0,2,3,4,1).reshape(-1,NB))
        xs.append(np.tile(np.arange(NX),n*NA*NR))
        code.append(enc[t][code[t],xs[t]].reshape(-1))
    piz=g.integers(0,NA,size=(T,3,NX)); Lz=g.normal(size=(T,3,NX,NA))
    pol=[piz[t][code[t],xs[t]] for t in range(T)]
    wit=[g.integers(0,NA,size=len(xs[t])) for t in range(T)]
    def Qs(prior,rule):
        """unnormalised (weighted by prior mass of rows) history values; rule None = Bayes best"""
        V=np.zeros(len(xs[T])); Q=[0]*T; act=[0]*T
        for t in reversed(range(T)):
            w=lik[t+1]@prior; r=np.broadcast_to(pay[t][xs[t]][...,None],(len(xs[t]),NA,NR,NX)).reshape(-1)
            Q[t]=(w*r+V).reshape(len(xs[t]),NA,-1).sum(-1)
            act[t]=Q[t].argmax(1) if rule is None else rule[t]
            V=np.take_along_axis(Q[t],act[t][:,None],1)[:,0]
        return Q,V[0],act
    def reach(rule):
        o=[np.ones(1)]
        for t in range(T):
            m=np.zeros((len(xs[t]),NA)); m[np.arange(len(m)),rule[t]]=o[t]
            o.append(np.repeat(m.reshape(-1),NR*NX))
        return o
    Qst,Jqs,piq=Qs(q,None); Qpi,Jq,_=Qs(q,pol); _,Jps,pip=Qs(p,None); _,Jp,_=Qs(p,pol)
    _,Jqpp,_=Qs(q,pip); _,JqW,_=Qs(q,wit)
    prior=(Jps-Jp)-(Jqpp-Jq)-(Jqs-Jqpp)
    def groups(rule):
        rc=reach(rule)
        for t in range(T):
            for c in range(3):
                for x in range(NX):
                    i=np.where((code[t]==c)&(xs[t]==x)&(rc[t]>0))[0]
                    if len(i): yield t,c,x,i
    S=np.zeros(5); bad=0; G=lambda F,u:F.max()-F[u]
    for t,c,x,i in groups(pol):
        B=Qst[t][i].sum(0); C=Qpi[t][i].sum(0); mass=(lik[t][i]@q).sum(); L=mass*Lz[t,c,x]; u=piz[t,c,x]
        lo=hi=u
        while hi+1<NA and L[hi+1]>=L[hi]: hi+=1
        while lo>0 and L[lo-1]>=L[lo]: lo-=1
        top=L[lo:hi+1].max(); N=G(B,u)-G(C,u); E=G(C,u)-G(L,u)
        S+=[Qst[t][i].max(1).sum()-B.max(),N,E,top-L[u],L.max()-top]
        D=B-C; ab=B.argmax(); ac=C.argmax()
        bad+= N>D[ab]-D[u]+1e-12 or E>(C-L)[ac]-(C-L)[u]+1e-12 or D[ab]-D[u]>np.ptp(D)+1e-12
    e8=abs(Jps-Jp-prior-S.sum())
    def nine(rule,Jref):
        rc=reach(rule); s=0
        for t in range(T):
            j=np.arange(len(xs[t])); s+=(rc[t]*(Qpi[t][j,rule[t]]-Qpi[t][j,pol[t]])).sum()
        # four on-witness entries: info, critic, actor+reach, upper bound
        up=0
        for t,c,x,i in groups(rule):
            C=Qpi[t][i].sum(0); L=(lik[t][i]@q).sum()*Lz[t,c,x]; u=piz[t,c,x]
            up+=Qpi[t][i].max(1).sum()-C.max()+(G(C,u)-G(L,u))+G(L,u)
        return abs(Jref-Jq-s), up-(Jref-Jq)
    a,b=nine(piq,Jqs); c_,d=nine(wit,JqW)
    # B-C = later shortfall
    return e8,bad,a,c_,min(b,d),S,abs((Jps-Jp)-(Jqs-Jq)-prior)
R=[run(s) for s in range(60)]
print('max err (8)',max(r[0] for r in R),'bound violations',sum(r[1] for r in R))
print('max err (9)',max(r[2] for r in R),'witness',max(r[3] for r in R),'min slack of on-witness four entries',min(r[4] for r in R))
print('prior err',max(r[6] for r in R)); SS=np.array([r[5] for r in R])
print('min of W,N,E,A,H',SS.min(0),'max',SS.max(0))
# trap: loss 0, sum of ranges T(T-1)/2
for TT in (10,100):
    # place 0 pays 1, stay a=0, a=1 -> trap; in trap learner gets 0, best gets 1
    rng=sum(TT-t for t in range(1,TT+1)); print('trap T',TT,'learner loss 0; sum of ranges',rng)
# (3): 2 weights, scalar row, quadrature over the row
g=np.random.default_rng(0); m=g.normal(size=2); c=g.normal(size=(2,2)); Cc=c@c.T+.3*np.eye(2); Rn=.4
f=lambda a:np.sin(a)*m[0]+a*a*m[1]; A=lambda a:np.array([np.sin(a),a*a]); Ad=lambda a:np.array([np.cos(a),2*a])
h=g.normal(size=2); J=g.normal(size=(2,2)); J=J+J.T
F=lambda a,Y,M,P:np.cos(a)*Y+Y**2*(M@h)+np.sin(M[0]+Y)+np.exp(.2*(P*J).sum())*(1+M[1]**2)
n,w=np.polynomial.hermite_e.hermegauss(60); w=w/w.sum()
def parts(a):
    S=A(a)@Cc@A(a)+Rn; K=Cc@A(a)/S; return S,K,Cc-np.outer(K,K)*S
def Lf(a):
    S,K,P=parts(a); return sum(wi*F(a,f(a)+np.sqrt(S)*z,m+K*np.sqrt(S)*z,P) for z,wi in zip(n,w))
def est(a):
    S,K,P=parts(a); o=0; d=1e-5; Td=np.outer(K,Ad(a))@P+P@np.outer(Ad(a),K)
    for z,wi in zip(n,w):
        e=np.sqrt(S)*z; Y=f(a)+e; M=m+K*e
        fd=lambda k:(F(a+d*k[0],Y+d*k[1],M+d*k[2],P+d*k[3])-F(a-d*k[0],Y-d*k[1],M-d*k[2],P-d*k[3]))/(2*d)
        Z=np.zeros(2);ZZ=np.zeros((2,2)); yd=Ad(a)@m+Ad(a)@(M-m)
        o+=wi*(fd((1,0,Z,ZZ))+fd((0,yd,Z,ZZ))+fd((0,0,P@Ad(a)*e/S,ZZ))-fd((0,0,Z,Td)))
    return o
print('(3)',[(est(a),(Lf(a+1e-4)-Lf(a-1e-4))/2e-4) for a in (.3,.9)])
# examples
a=np.linspace(-1,1,2001); G=lambda F,u:F.max()-F[np.argmin(abs(a-u))]
print('ex1 W',0-(-.5*(a-1)**2-.5*(a+1)**2).max())
B=-a**2/2+a**2; C=-a**2/2; print('ex2 N',G(B,0)-G(C,0),'gap second place',G(-a**2,0))
print('ex3 E',G(-a**2,1)-G(-(a-1)**2,1),'ex4 A',G(-a**2,.5),'ex5 H',G(2*a**4-a**2,0)); de=.3
print('ex6 prior/turn',(( -(1-de**2)+1)-(-(1+de**2)+1))-de**2,'want',de**2)
# (11),(12)
g=np.random.default_rng(1); worst=9
for _ in range(20000):
    k=g.uniform(.2,3);v=g.uniform(-1,1);b=g.uniform(0,2); C=-k/2*(a-v)**2; L=C+b*np.sin(a*g.uniform(.1,1)+g.uniform(0,6)); i=g.integers(2001)
    worst=min(worst,2*(L.max()-L[i])+2*b*b/k-(C.max()-C[i]))
print('(11) min slack',worst)

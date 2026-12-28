# exact enumeration: noiseless bodies, lossy memory, arbitrary critic. blocks of 2 turns, T=6
import numpy as np
r=np.random.default_rng(1);X,A,B,T,m_=3,3,5,6,3
e1=e2=e3=e4=0
for trial in range(200):
    F=r.integers(0,X,(B,X,A));c=r.random((X,A));g=r.random(X);b0=r.dirichlet(np.ones(B))
    W=r.integers(0,m_,(m_,X,A,X));pi=r.integers(0,A,(T,X,m_));wi=r.integers(0,A,(T,X,m_))
    V=np.zeros((T+1,B,X));V[T]=g
    for t in range(T-1,-1,-1):
        for b in range(B): V[t,b]=(c+V[t+1,b][F[b]]).min(1)
    def go(b,x,m,t0,t1,rule):
        cost=gap=0
        for t in range(t0,t1):
            a=rule[t,x,m];y=F[b,x,a];cost+=c[x,a];gap+=c[x,a]+V[t+1,b,y]-V[t,b,x];m=W[m,x,a,y];x=y
        return x,m,cost,gap
    def suite(Phi,change=None):
        # returns loss, normal-form total over blocks (W minus agent), classic total; U judged body by body = same average as exact belief
        loss=nf=0;cl=sum(b0[b]*(Phi[0,0,0]-V[0,b,0]) for b in range(B));err=0;s2=0
        for k in range(0,T,2):
            for b in range(B):
                x,m,_,_=go(b,0,0,0,k,pi);xe,me,co,ga=go(b,x,m,k,k+2,pi);xw,mw,cw,gw=go(b,x,m,k,k+2,wi)
                P=lambda t,x,m:Phi[t,x,m]; U=lambda t,x,m:P(t,x,m)-V[t,b,x]
                err+=b0[b]*((co+P(k+2,xe,me)-P(k,x,m))-(ga+U(k+2,xe,me)-U(k,x,m)))
                loss+=b0[b]*ga;JJ=b0[b]*((co+P(k+2,xe,me))-(cw+P(k+2,xw,mw)));s2+=JJ   # J(0)-J(d_W), stands for slope^2/2k
                nf+=b0[b]*(gw+U(k+2,xw,mw)-U(k+2,xe,me));cl+=b0[b]*(gw-U(k,x,m)+U(k+2,xw,mw))
        return abs(err),abs(loss-nf-s2),abs(loss-cl-s2),loss
    Phi=r.normal(size=(T+1,X,m_))*3;Phi[T]=g[:,None]
    a,b_,d,_=suite(Phi);e1=max(e1,a);e2=max(e2,b_);e3=max(e3,d)
print("identity err %.1e | loss = sum[W gaps + U(W end) - U(agent end)] + J-shortfalls err %.1e | with U_0 and l err %.1e"%(e1,e2,e3))
# learning slope lost when body's act slope is replaced by the forecast's: y=th a, one gradient write w'=w+eta a(y-w a), critic -H w'^2/2, cost a^2/2
P,eta,H,w,a=1.,.5,8.,0.,.7;th=r.normal(size=2_000_000)*P**.5;wn=w+eta*a*a*(th-w)
true=a-H*np.mean(wn*2*eta*a*(th-w));fd=lambda q:q*q/2-H/2*eta**2*q**4*P
print("slope of J in a: true body %.3f (finite difference %.3f); body's act slope replaced by forecast's, same rows: %.3f; forecast rows too: %.3f"%(true,(fd(a+1e-5)-fd(a-1e-5))/2e-5,a-H*np.mean(wn*(eta*(th*a-w*a)+eta*a*(w-w))),a))

# return = what the birth actor would earn if it never learnt - what departures cost + every later improvement of the actor, each judged by the belief of its day.
import numpy as np
r=np.random.default_rng(8); e=e2=e3=0
# (1) tied-sign body: standing actor u = any function of the belief, acts any size, exact sums
for t in range(100):
    w0=r.dirichlet(np.ones(15)*.4); rho=np.linspace(-1,1,15); T=7; st={(0,0):1.}; mean=lambda p,q:(lambda w:(w@rho/w.sum(),w.sum()))(w0*((1+rho)/2)**p*((1-rho)/2)**q)
    lag=r.uniform(0,1); act={}; size={}; get=lambda k:act.setdefault(k,lag*mean(*k)[0] if t%2 else mean(*k)[0]); J=lambda k,d,n:n*(2*d*mean(*k)[0]-d*d)
    ret=0; score=J((0,0),get((0,0)),T)
    for i in range(T):
        n=T-i-1; new={}
        for k,pr in st.items():
            m,z=mean(*k); g=size.setdefault((k,i),r.uniform(0,1)); u=g*(1 if r.random()<.5 else -1); d=get(k); ret+=pr*(2*u*m-u*u); score+=pr*((2*u*m-u*u)-(2*d*m-d*d))
            for k2,q in (((k[0]+1,k[1]),g*(1+m)/2),((k[0],k[1]+1),g*(1-m)/2),(k,1-g)):
                if q>1e-14: score+=pr*q*(J(k2,get(k2),n)-J(k2,d,n)); new[k2]=new.get(k2,0)+pr*q
        st=new
    e=max(e,abs(ret-score))
# (2) quadratic later loss: worth of any reading = half the squared H-size of the mean slope it brings
for _ in range(200):
    n,m,k=6,5,3; H=r.normal(size=(k,k)); H=H@H.T+np.eye(k); b=r.dirichlet(np.ones(n)); A=r.dirichlet(np.ones(m)*.3,n); G=r.normal(size=(n,k)); G-=b@G
    q=b@A; post=(b[:,None]*A)/q; g=post.T@G; step=np.linalg.solve(H,g.T).T; gain=(q*((g*step).sum(1)-.5*np.einsum('ij,jk,ik->i',step,H,step))).sum(); e2=max(e2,abs(gain-.5*(q*(g*step).sum(1)).sum()))
print("whole-life sum err %.1e | reading worth err %.1e"%(e,e2))

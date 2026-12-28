import numpy as np,time,math
from scipy.optimize import lsq_linear
g=np.random.default_rng(0);P=lambda v:np.clip(v,-1,1)
class Head:                         # rows kept; exact min-norm drop fit, or exact hold fit through slack variables
    def __init__(s,d,hold=False,ridge=0.):s.d=d;s.B=[];s.q=[];s.H=[];s.x=np.zeros(d+1);s.hold=hold;s.r=ridge;s.lev=0.
    def act(s,J):
        v=J@s.x[:-1];l=s.x[-1]
        if abs(v)<=1e-10*np.linalg.norm(J)*np.linalg.norm(s.x[:-1]):v=0.
        return float(np.sign(v)) if abs(v)>=l else v/l
    def vote(s,J,a,q,c=0.):
        b=np.append(J,-a)
        if abs(a)>=1 and a*q>=0:
            if s.hold:s.H.append(a*b)
            return
        s.B.append(b);s.q.append(q);B=np.array(s.B);y=np.array(s.q);n=s.d+1
        G=B.T@B+s.r*np.eye(n);Gi=np.linalg.pinv(G,rcond=1e-12,hermitian=True);s.lev+=q*q*(b@Gi@b)
        if s.r:Bf=np.vstack([B,np.sqrt(s.r)*np.eye(n)]);yf=np.r_[y,np.zeros(n)]
        else:Bf,yf=B,y
        x=np.linalg.lstsq(Bf,yf,rcond=1e-10)[0]
        if x[-1]<0:x=np.append(np.linalg.lstsq(Bf[:,:-1],yf,rcond=1e-10)[0],0.)
        if s.H and (np.array(s.H)@x).min()<-1e-9:
            H=np.array(s.H);k=len(H);M=np.block([[B,np.zeros((len(B),k))],[H,-np.eye(k)]])
            x=lsq_linear(M,np.r_[y,np.zeros(k)],bounds=(np.r_[np.full(s.d,-np.inf),np.zeros(k+1)],np.inf),tol=1e-13,method='bvls').x[:n]
        s.x=x
# 1. (4): coupled bends, 1-3 joints, drop/hold/ridge, u feasible or not (then with C)
res={}
for it in range(260):
    dj=int(g.integers(1,4));d=int(g.integers(1,4));hold=it%2==1;T=25 if hold else 60;rid=.1 if it%4==2 else 0.;feas=it%3>0
    A=g.normal(size=(dj,dj));H=A@A.T+.2*np.eye(dj);ev=np.linalg.eigvalsh(H)[0];eta=ev*g.uniform(.3,1);u=g.normal(size=(dj,d))
    hs=[Head(d,hold,rid) for _ in range(dj)];L=0;C=0
    for t in range(T):
        J=g.normal(size=d)
        if feas:J*=min(1,1/abs(u@J).max())
        c=g.normal(size=dj)*2;a=np.array([h.act(J) for h in hs]);q=H@(c-a);w=u@J;dd=P(w)-a;e=w-P(w)
        L+=q@dd-dd@H@dd/2+(ev-eta)/2*dd@dd
        for j,h in enumerate(hs):
            out=abs(a[j])>=1 and a[j]*q[j]>=0;bx=a[j]*(dd[j]+e[j])
            if not out or (hold and bx<0):C+=(eta*dd[j]-q[j])*e[j]+eta*e[j]**2/2
            h.vote(J,a[j],q[j])
    bd=sum(h.lev for h in hs)/2/eta+C+(rid*eta/2*((u**2).sum()+dj))
    k=('hold' if hold else 'drop',rid,'feasible' if feas else 'overshoot');res[k]=min(res.get(k,9e9),bd-L)
print('(4) least bound-advantage',{k:round(float(v),4) for k,v in res.items()})
# 2. realisable reads: nonzero kept votes <= d+1
w=-9
for it in range(200):
    d=int(g.integers(1,6));u=g.normal(size=d)*3;h=Head(d);n=0;ls=g.uniform(.2,5)
    for t in range(80):
        J=g.normal(size=d);a=h.act(J);q=ls*(J@u-a)
        if abs(q)<1e-6:q=0.
        if q and not(abs(a)>=1 and a*q>0):n+=1
        h.vote(J,a,q)
    w=max(w,n-d-1)
print('exact shared case: most nonzero votes minus (d+1)',w)
# 3. missing-gain step incl. kink: drop*b^2 >= m/K, |h|^2<=2 drop (quadratic coupled scores, canonical margin)
w1=w2=9.
for it in range(4000):
    d=int(g.integers(1,4));A=g.normal(size=(d,d));H=A@A.T;K=np.linalg.eigvalsh(H)[-1]*g.uniform(1,2);c=g.normal(size=d)*3;x=np.zeros(d)
    for _ in range(3000):
        y=P(x+H@(c-x)/K)
        if abs(y-x).max()<1e-14:break
        x=y
    else:continue
    n=np.where(abs(x)==1,H@(c-x),0);v=g.normal(size=d)*g.choice([.5,2,9]);k=g.random(d)<.4;v[k]=np.sign(v[k]);a=P(v);T=a+H@(c-a)/K
    same=(abs(v)>=1)&(abs(T)>=1)&(v*T>0);h=np.where(same,0,T-v);kk=same&(abs(v)==1);h=np.where(kk,g.random(d)*(T-v),h)
    dr=2*(x+n/K-v)@h-h@h;m=(x-a)@H@(c-a)-(x-a)@H@(x-a)/2;w1=min(w1,dr-2*m/K);w2=min(w2,2*dr-h@h)
print('missing gain: least drop-2m/K',w1,' least 2drop-|h|^2',w2)
# 4. margin vote / standstill numbers
def V(a,T,t):
    x=0.;z=0.;R=0
    for s in range(1,T+1):
        act=a if s==t else z;R+=x*act-act*act/2;nx=max(2*act-1,0)**2;z+=(x-z)/s;x=nx
    return R
print('standstill formula err',max(abs(V(a,60,t)-(-a*a/2-max(2*a-1,0)**4*sum(1/(2*(s-1)**2) for s in range(t+2,61)))) for a in(-1,.3,.8,1) for t in(1,2,9,40)))
# 5. turning tapes for ONE independent head: writers that stop at best commands
def reset(z,J):return J/(J@J) if J@z<1 else z
def root(z,J):
    a=P(J@z);D=1-a;return z+J*np.sqrt(D*D+2*D)/(J@J) if D>0 else z
def play(rule,Jt):
    L=0;z=np.zeros(2)
    for J in Jt:a=P(J@z);L+=(1-a)+(1-a)**2/2;z=rule(z,J)
    return L
th=np.cumsum(np.arange(1,100001)**-.6);print('unit features turning t^-.6, own weights per joint: reset',play(reset,np.c_[np.cos(th),np.sin(th)]),'root',play(root,np.c_[np.cos(th),np.sin(th)]))
def adversary(kind,blocks):
    J=np.array([1.,0]);S=dict(L=0.,mv=0.,n=0,J=J,big=0.);h=Head(2);z=[np.zeros(2)];last=[None]
    # compact exact state for the drop fit: use G,h with pinv
    G=np.zeros((3,3));hv=np.zeros(3);X=[np.zeros(3)]
    def rep():return (X[0][:2],X[0][2]) if kind=='fit' else (z[0],1.)
    def val(J):
        w,l=rep();v=J@w
        return (float(np.sign(v)) if abs(v)>=l else v/l) if l or abs(v)>1e-13 else 0.
    def row(Jn):
        nonlocal G,hv
        uo,un=2*S['J']/(S['J']@S['J']),2*Jn/(Jn@Jn);S['mv']+=((un-uo)**2).sum();S['J']=Jn;S['n']+=1;a=val(Jn);S['L']+=(1-a)+(1-a)**2/2
        if kind=='fit':
            if a<1:
                b=np.append(Jn,-a);G+=np.outer(b,b);hv+=(2-a)*b;x=np.linalg.pinv(G,rcond=1e-13,hermitian=True)@hv
                X[0]=x if x[2]>=0 else np.append(np.linalg.pinv(G[:2,:2],rcond=1e-13,hermitian=True)@hv[:2],0.)
        else:z[0]=(reset if kind=='reset' else root)(z[0],Jn)
    row(J)
    for k in range(1,blocks+1):
        d=1/(4*k);n=k*k+4;J=S['J'];r=np.linalg.norm(J)
        for i in range(1,n+1):row(J/r*(r+(1-r)*i/n))
        J=S['J'];w,l=rep();v=J@w
        if v<=(1-d)*l and not(v==0==l):row(J);continue
        if v<l:row(J-(v-(1-d)*l)*w/(w@w));continue
        # turn on the unit circle until v=l, then step
        ph=math.atan2(J[1],J[0]);pw=math.atan2(w[1],w[0]);sg=1 if math.sin(ph-pw)>=0 else -1;off=abs((ph-pw+math.pi)%(2*math.pi)-math.pi);end=math.acos(min(1,l/np.linalg.norm(w)))
        for i in range(1,n+1):
            f=pw+sg*(off+(end-off)*i/n*(1-1e-12));row(np.array([math.cos(f),math.sin(f)]))
        w,l=rep();J=S['J'];row(J-((J@w-(1-d)*l) if l else 2e-3*np.linalg.norm(w))*w/(w@w))
    return round(S['L'],2),round(S['mv'],2),S['n']
for B in(10,40):
    print('blocks',B,'sum d',round(sum(1/(4*k) for k in range(1,B+1)),2),{k:adversary(k,B) for k in('reset','root','fit')})
# 6. implementation: inverse-Gram recursion with ridge, d=261, 20000 rows, correlated features
d=261;T=20000;R=np.linalg.qr(g.normal(size=(260,260)))[0]*np.logspace(0,-4,260);ut=g.normal(size=260)*.5
X=np.tanh(g.normal(size=(T,260))@R.T*3)
for dt,rid in((np.float64,1e-6),(np.float32,1e-6),(np.float32,1e-2)):
    g2=np.random.default_rng(1);Pm=np.eye(d,dtype=dt)/dt(rid);h=np.zeros(d);G=np.eye(d)*rid;x=np.zeros(d,dt);t0=time.time();L=0;neg=0
    for t in range(T):
        J=X[t].astype(dt);x_=x
        if x[-1]<0:x_=x-Pm[:,-1]*(x[-1]/Pm[-1,-1]);x_[-1]=0;neg+=1
        v=float(J@x_[:-1]);l=float(x_[-1]);a=(np.sign(v) if abs(v)>=l else v/l)
        q=X[t]@ut-a+.5*g2.normal()
        if abs(a)>=1 and a*q>=0:continue
        b=np.append(J,dt(-a));k=Pm@b;s=1+float(b@k);x=x+k*dt((q-float(b@x))/s);Pm-=np.outer(k,k/dt(s));bb=b.astype(float);G+=np.outer(bb,bb);h+=q*bb
    tt=time.time()-t0;ex=np.linalg.solve(G,h);probe=X[:500];print(dt.__name__,'ridge',rid,'us/row/joint incl. bookkeeping',round(tt/T*1e6),'cond %.1e'%np.linalg.cond(G),'raw prediction error rel',np.linalg.norm(probe@(x-ex)[:-1])/np.linalg.norm(probe@ex[:-1]),'turns with lambda<0',neg)

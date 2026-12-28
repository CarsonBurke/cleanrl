import numpy as np
r=np.random.default_rng(0)
print("A gradient step, vector errors (tanh forecast, 6 weights, 3 outputs)")
bad=worst=grow=0;cnt=0;ratio=[];sh=0
for _ in range(200000):
    W=r.normal(size=(3,6));th=r.normal(size=6);z=th+r.normal(size=6)*r.choice([.05,.2,.6,1.5])
    f=lambda q:W@q+.3*np.sin(W@q*1.5);e=f(z)-f(th);J=(1+.45*np.cos(W@z*1.5))[:,None]*W
    al=np.linalg.norm(e-J@(z-th))/np.linalg.norm(e);g=J.T@e;E=e@e;G=g@g
    D=(z-th)@(z-th);fall=D-((z-E/G*g-th)**2).sum();fs=D-((z-(1-min(al,1))*E/G*g-th)**2).sum()
    if al<.5: cnt+=1;bad+=fall<(1-2*al)*E*E/G-1e-9
    if al<1: sh+=fs<(1-al)**2*E*E/G-1e-9
    if al<.1: ratio.append(np.linalg.norm(f(z-E/G*g)-f(th))/np.sqrt(E))
print("rows",cnt,"violations full",bad,"short",sh,"| error left after full step / before (alpha<.1): median %.2f, share that grew %.3f"%(np.median(ratio),np.mean(np.array(ratio)>1)))
print("B later loads: rms act error against C L|e0|/(1-rho)^2")
for rho in (.5,.9):
    m=0
    for s in range(30):
        n,T=8,1500;th=r.normal(size=n);phi=r.normal(size=(T,n));
        if s%2: phi=np.cumsum(phi,0);phi=np.array([p+3*r.normal(size=n)*0 for p in phi])
        phi/=np.linalg.norm(phi,axis=1)[:,None];z=np.zeros(n);H=int(60/(1-rho)**.5);w=rho**np.arange(H);tot=0
        for t in range(T):
            P=phi[t:t+H];tot+=((w[:len(P)]*abs(P@(th-z))).sum())**2;z=z+phi[t]*(phi[t]@(th-z))
        m=max(m,np.sqrt(tot)/np.linalg.norm(th)*(1-rho)**2)
    print("rho",rho,"worst share of bound %.3f"%m)
print("C costate bound. x'=A x+B a, cost -v.x + a^2/2*ka - m/2 |x|^2 (NOT bent in place). true loss | my bound | place slopes left out")
T=60;nx,na=3,2
for PN in (0.,.01,.1):
  vio=0;rat=[]
  for s in range(300):
      A=r.normal(size=(nx,nx));A*=r.choice([.5,.8])/np.linalg.norm(A,2);B=r.normal(size=(nx,na));v=r.normal(size=nx);ka=.2
      M=np.zeros((T*nx,T*na))   # dx_{t+1} rows
      for t in range(T):
          X=B
          for u in range(t,T): M[u*nx:(u+1)*nx,t*na:(t+1)*na]=X;X=A@X
      Gn=np.linalg.norm(M,2);mm=r.choice([0,.3,.7])*ka/Gn**2;x0=r.normal(size=nx);base=[];X=x0
      for t in range(T): X=A@X;base.append(X)
      base=np.concatenate(base);V=np.tile(v,T);Q=ka*np.eye(T*na)-mm*M.T@M
      cost=lambda a:(lambda x:-V@x-mm/2*x@x+ka/2*a@a)(base+M@a)
      aopt=np.linalg.solve(Q,M.T@(V+mm*base));a=aopt+r.normal(size=T*na)*.5
      def costate(x):
          q=np.zeros((T,nx));n=np.zeros(nx)
          for t in range(T-1,-1,-1): n=-v-mm*x[t]+A.T@n;q[t]=n
          return q
      x=(base+M@a).reshape(T,nx);p=PN*r.normal(size=(T,nx))+costate(x) # p_1..p_T, any numbers
      at=a.reshape(T,na);sl=ka*at+p@B; rr=np.array([-v-mm*x[t]+(A.T@p[t+1] if t+1<T else 0)-p[t] for t in range(T)])
      bound=(np.linalg.norm(sl)+Gn*np.linalg.norm(rr))**2/2/(ka-mm*Gn**2);loss=cost(a)-cost(aopt);vio+=loss>bound+1e-8;rat.append(bound/loss)
  print("critic slope error",PN,"violations",vio,"of 300; bound/loss median %.1f"%np.median(rat))

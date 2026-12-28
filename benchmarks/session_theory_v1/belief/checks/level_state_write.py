"""One extra hidden number, the level of the present place, gives the exact write; its covariance with the weights is the trace."""
import numpy as np
g=np.random.default_rng(0);m=6;n=1000
def filt(D,y,gam,rho,s=1.,C=100.):
    P=np.zeros((m+1,m+1));P[:m,:m]=C*np.eye(m);P[m,m]=s*s;x=np.zeros(m+1)
    for i in range(n):
        last=i==n-1
        F=np.zeros((m+2,m+1));F[:m+1,:m+1]=np.eye(m+1);F[m+1,m]=0 if last else rho          # weights, level here, level next
        S=F@P@F.T;S[m+1,m+1]+=0 if last else s*s*(1-rho**2);z=F@x
        H=np.r_[D[i],1.,-gam];v=H@S@H;k=S@H/v;z=z+k*(y[i]-H@z);S=S-np.outer(k,H@S)
        keep=np.r_[np.arange(m),m+1];P=S[np.ix_(keep,keep)];x=z[keep]
    return x[:m],P[:m,:m]
def trace_len(gam,rho):                                        # steady state: how a miss now is credited to a departure j turns ago
    N=400;T=rho**np.abs(np.subtract.outer(np.arange(N+1),np.arange(N+1)));B=np.eye(N,N+1)-gam*np.eye(N,N+1,1)
    G=np.linalg.inv(np.linalg.cholesky(B@T@B.T));r=G[-1]/G[-1,-1];return r[-2::-1][:60]
for gam in(.99,):
    for rho in(0.,.5,.9,.99,.999):
        E1=[];E2=[];sd=[]
        for r in range(60):
            D=g.normal(size=(n,m));h=np.zeros(n+1);h[0]=g.normal()
            for i in range(1,n):h[i]=rho*h[i-1]+(1-rho**2)**.5*g.normal()
            h[n]=0;th=g.normal(size=m);y=h[:-1]-gam*h[1:]+D@th
            a,P=filt(D,y,gam,rho);E1.append(((a-th)**2).mean());sd.append(np.trace(P)/m)
            E2.append(((np.linalg.lstsq(D,y,rcond=None)[0]-th)**2).mean())
            if r==0:
                T=rho**np.abs(np.subtract.outer(np.arange(n),np.arange(n)));B=np.eye(n)-gam*np.eye(n,k=1);R=B@T@B.T
                U=np.linalg.inv(D.T@np.linalg.solve(R,D)+np.eye(m)/100)
                c=np.abs(U-P).max()/np.abs(U).max()
        t=trace_len(gam,rho);lam=(t[1]/t[0]/gam) if abs(t[0])>1e-9 else 0
        print(f'rho={rho}: same as batch {c:.0e} | error {np.mean(E1):.2e} own variance {np.mean(sd):.2e} | misses called noise {np.mean(E2):.2e} | credit to 1,2,10,50 turns back',t[[0,1,9,49]].round(3))

# A critic that moves WITH the acts. Acts pi_s move steadily, s from -2 to 2 over one life. Critic V, pay rate rho by average-pay TD at step eta (memory 1/eta turns). Differentiating V=E[r-rho+V'] along s:
#   U = E[X delta] - rho' + E[U(x')], X = d log pi/ds, delta = r-rho+V(x')-V(x), rho' = E[X delta]:
# a second critic whose reward is X delta. Lead: after each move ds, V += U ds, rho += rho' ds. Nothing else is told. Error = rms of V against the exact one (places weighed by visits, level removed), last 3/4 of the life.
import sys,numpy as np
sd=int(sys.argv[1]);r=np.random.default_rng(sd);S,A,L,N=6,4,400,40000;P=r.dirichlet(np.ones(S)*.4,(S,A));R=r.normal(size=(S,A));l=r.normal(size=(S,A));g=r.normal(size=(S,A));cP=P.cumsum(2);cP[...,-1]=1
def pol(s):q=l+s*g;q=np.exp(q-q.max(1,keepdims=True));return q/q.sum(1,keepdims=True)
def exact(s):
    p=pol(s);K=np.einsum('xu,xuy->xy',p,P);mu=np.linalg.lstsq(np.vstack([K.T-np.eye(S),np.ones(S)]),np.r_[np.zeros(S),1],rcond=None)[0];q=(p*R).sum(1);J=mu@q;return np.linalg.lstsq(np.vstack([np.eye(S)-K,mu]),np.r_[q-J,0],rcond=None)[0],mu,J
etas=np.array([.0003,.001,.002,.004,.008,.016,.05]);ne=len(etas);arms=('trails','leads','exact lead');M=len(arms)
V=np.zeros((M,ne,L,S));U=np.zeros_like(V);rho=np.zeros((M,ne,L));dr=np.zeros_like(rho);x=np.zeros(L,int);i=np.arange(L);err=np.zeros((M,ne));cnt=0;s=-2.;ds=4/N;e1=etas[None,:,None];size=0
V0,mu,J0=exact(s);V+=V0;rho+=J0
for t in range(N):
    p=pol(s);cp=p.cumsum(1);cp[:,-1]=1;a=(r.random((L,1))>cp[x]).sum(1);y=(r.random((L,1))>cP[x,a]).sum(1);X=(g-(p*g).sum(1,keepdims=True))[x,a];rw=R[x,a]+r.standard_normal(L)
    d=rw-rho+V[:,:,i,y]-V[:,:,i,x];du=X*d-dr+U[:,:,i,y]-U[:,:,i,x]
    V[:,:,i,x]+=e1*d;rho+=.1*e1*d;U[:,:,i,x]+=e1*du;dr+=.1*e1*du;s+=ds
    V[1]+=U[1]*ds;rho[1]+=dr[1]*ds
    if t%200==0:
        Vt,mu,J=exact(s);Vn,_,Jn=exact(s+200*ds);step=(Vn-Vt)/200;sj=(Jn-J)/200
        if t>=N//4:
            z=V-(V@mu)[...,None]-(Vt-Vt@mu);err+=((z**2)@mu).mean(2);size+=((Vt-Vt@mu)**2)@mu;cnt+=1
    V[2]+=step;rho[2]+=sj;x=y
print('body %d | size of V %.2f | steps %s'%(sd,(size/cnt)**.5,' '.join('%.3f'%e for e in etas)))
for m,nm in enumerate(arms):print('   %-11s rms error %s | best %.3f'%(nm,' '.join('%.3f'%v for v in (err[m]/cnt)**.5),((err[m]/cnt)**.5).min()))

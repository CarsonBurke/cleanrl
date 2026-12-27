# Astra's lower recursion for following the live guess, L_j, against the held-guess forecast H_j and the true mean doubt E R_j (exact memory, one direction, unknown pay error b).
import numpy as np
g=np.random.default_rng(1);B=200000;v=1.
for m0,p0,u in((0,1,0),(0,1,2),(0,.1,.3),(2.,.3,2.05),(3.,1.,3.02)):
    C=np.diag([p0,1.]);f=np.array([u,1.]);fm=np.array([m0,1.]);J0=np.linalg.inv(C);J1=J0+np.outer(f,f)/v
    mu=np.array([m0,0.]);th=m0+p0**.5*g.normal(size=B);b=g.normal(size=B)
    J=np.tile(J1,(B,1,1));y=u*th+b+v**.5*g.normal(size=B);h=(J0@mu)[None]+f*(y/v)[:,None];S=0.;out=[]
    for j in range(41):
        A=J1+j*np.outer(fm,fm)/v;H=np.linalg.inv(A)[0,0];A2=A.copy();A2[0,0]+=S/v;Lj=np.linalg.inv(A2)[0,0];S+=p0-Lj
        D=J[:,0,0]*J[:,1,1]-J[:,0,1]**2;R=J[:,1,1]/D
        if j in(1,3,10,40):out.append('j %d floor %.4f true %.4f(%.0e) held %.4f'%(j,Lj,R.mean(),R.std()/B**.5,H))
        m=(J[:,1,1]*h[:,0]-J[:,0,1]*h[:,1])/D;F=np.stack([m,np.ones(B)],1);y=m*th+b+v**.5*g.normal(size=B);J=J+F[:,:,None]*F[:,None]/v;h=h+F*(y/v)[:,None]
    print('guess %g doubt %g act %g | '%(m0,p0,u)+' | '.join(out),flush=True)

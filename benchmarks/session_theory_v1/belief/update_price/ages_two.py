# Unknown slope and intercept on the age clock (Astra's scaling, identities checked by hand): y = precision/sqrt k, z = k^1/4 (guess - mean past act), a = k^1/4 (act - mean past act).
# Generator (a^2-y/2)d_y + (z/4-a)d_z + a^2/(2y^2) d_zz, loss/sqrt N = average of 2[(a-z)^2+1/y]. Best rule by average-cost policy improvement on a grid (upwind, error of first order in the step). Floor 3/sqrt2=2.121, Astra's rule 2.226 when run.
import sys,numpy as np,scipy.sparse as sp,scipy.sparse.linalg as sl
h=float(sys.argv[1]);zm=3.;ys=np.arange(.4,5+h/2,h);zs=np.linspace(-zm,zm,2*int(round(zm/h))+1);h2=zs[1]-zs[0];Y,Z=np.meshgrid(ys,zs,indexing='ij');ny,nz=Y.shape;n=ny*nz;I=np.arange(n).reshape(ny,nz);As=np.linspace(-4,4,321)
up=I[np.minimum(np.arange(ny)+1,ny-1)];dn=I[np.maximum(np.arange(ny)-1,0)];rt=I[:,np.minimum(np.arange(nz)+1,nz-1)];lf=I[:,np.maximum(np.arange(nz)-1,0)]
def rates(a):
    f=a*a-Y/2;g=Z/4-a;d=a*a/(2*Y*Y)/h2**2;return np.maximum(f,0)/h,np.maximum(-f,0)/h,np.maximum(g,0)/h2+d,np.maximum(-g,0)/h2+d
def value(a):
    r=rates(a);i=I.ravel();Gm=sum(sp.csr_matrix((x.ravel(),(i,j.ravel())),(n,n))+sp.csr_matrix((-x.ravel(),(i,i)),(n,n)) for x,j in zip(r,(up,dn,rt,lf)))
    c=(2*((a-Z)**2+1/Y)).ravel();ref=I[np.searchsorted(ys,1.2),nz//2]  # G W + c = lam, W[ref]=0: swap column ref for -1
    G2=Gm.tolil();G2[:,ref]=-1.;x=sl.spsolve(G2.tocsc(),-c);lam=x[ref];x[ref]=0;return lam,x.reshape(ny,nz)
sg=np.where(Z>=0,1.,-1.);a=sg*np.maximum(abs(Z),(2/3)**.5);H=[]
for it in range(40):
    lam,W=value(a);H.append(lam);wv=W.ravel();q0=None
    for b in As:
        r=rates(np.full_like(Y,b));q=2*((b-Z)**2+1/Y)+sum(x*(wv[j]-W) for x,j in zip(r,(up,dn,rt,lf)))
        if q0 is None:q0,na=q,np.full_like(Y,b)
        else:m=q<q0-1e-10;q0=np.where(m,q,q0);na=np.where(m,b,na)
    if it and abs(H[-2]-lam)<1e-5:break
    a=na
print('step %.3f | Astra\'s rule %.4f | best %.4f after %d improvements'%(h,H[0],H[-1],len(H)-1))
for y in(.8,1.2,1.6,2.,3.):
    i=np.searchsorted(ys,y-1e-9);print('   precision/sqrt k %.1f: act distance from mean past act at guess distance 0,.25,.5,1,1.5,2: %s'%(y,' '.join('%.2f'%abs(a[i,nz//2+int(round(z/h2))]) for z in(0,.25,.5,1,1.5,2))))
if len(sys.argv)>2:  # live the computed rule with exact belief, theta ~ N(0,1)
    r=np.random.default_rng(1);L,N=4000,100000;m=np.zeros(L);w=np.zeros(L);D=np.ones(L);R=np.zeros(L)
    for k in range(1,N+1):
        q=k**.25;fy=np.clip((D/k**.5-ys[0])/h,0,ny-1.001);fz=np.clip((abs(m-w)*q+zm)/h2,0,nz-1.001);i,j=fy.astype(int),fz.astype(int);p=fy-i;s=np.where(m>=w,1,-1)
        b=abs(a[i,j])*(1-p)+abs(a[i+1,j])*p;u=w+s*np.where(abs(m-w)*q>zm,abs(m-w),b/q);R+=(u-m)**2+1/D
        D2=D+(k-1)/k*(u-w)**2;m=m+np.sqrt(np.maximum(1/D-1/D2,0))*r.standard_normal(L);w+=(u-w)/k;D=D2
        if k in(1000,10000,30000,100000):print('   lived N %6d: loss/sqrt N %.3f +- %.3f'%(k,R.mean()/k**.5,R.std()/L**.5/k**.5),flush=True)

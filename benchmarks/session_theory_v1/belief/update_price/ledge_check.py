import numpy as np,time
from scipy.special import lambertw
t0=time.time();N=1000
ls=np.linspace(0,1,9);lw=np.linspace(np.log(1e-4),0,93);ws=np.exp(lw);us=np.r_[0,np.geomspace(1e-5,1,170)]
sf=lambda w:lambertw(1/w).real
l,w,u=np.meshgrid(ls,ws,us,indexing='ij');q=1-u;r=u*(1+l+u*w/2)+w*q*q/2
def ix(l2,w2):
    i=np.clip((l2/(ls[1])).astype(int),0,7);a=l2/ls[1]-i
    x=(np.log(np.maximum(w2,1e-300))-lw[0])/(lw[1]-lw[0]);j=np.clip(np.floor(x).astype(int),0,91);b=np.clip(x-j,0,1);return i,j,a,b,w2
def prep(l2,w2):
    i,j,a,b,_=ix(l2,w2);low=w2<ws[0];k=(i*93+j).ravel()
    return [np.where(low,0,c).ravel() for c in((1-a)*(1-b),(1-a)*b,a*(1-b),a*b)],k,(np.where(low,w2/2,0)).ravel()
F=prep(l,u*w);G=prep(np.minimum(l+u*w,1),q*w);sh=l.shape;uf,qf=u.ravel(),q.ravel()
def ap(P,V,m,sel=slice(None)):
    c,k,lo=P;v=V.ravel();k=k[sel];return c[0][sel]*v[k]+c[1][sel]*v[k+1]+c[2][sel]*v[k+93]+c[3][sel]*v[k+94]+m*lo[sel]
def ex(V,m,sel=slice(None)):return uf[sel]*ap(F,V,m,sel)+qf[sel]*ap(G,V,m,sel)
L=1+l+w/2
def Uf(n,l,w):
    if n==0:return 0*w
    w=np.maximum(w,1e-12);return np.minimum(n*w/2,(1+l+w/2)*(1+np.maximum(0,np.log2(sf(1/n)/sf(w)))))
fw,gw,gl=u*w,q*w,l+u*w;sfw,sgw=sf(np.maximum(fw,1e-12)),sf(np.maximum(gw,1e-12))
def Uc(n,l,w,sw):
    return 0*w if n==0 else np.minimum(n*w/2,(1+l+w/2)*(1+np.maximum(0,np.log2(sf(1/n)/sw))))
R=np.zeros((9,93));A=R.copy();M=R.copy();E=R.copy();base=np.arange(9*93)*171;worst=-9
rr=r.ravel()
for n in range(1,N+1):
    m=n-1;R2=(rr+ex(R,m)).reshape(sh).min(2)
    q1=r+u*Uc(m,l,fw,sfw)+q*Uc(m,gl,gw,sgw);i=q1.argmin(2);worst=max(worst,(q1.min(2)-Uf(n,l[...,0],w[...,0])).max())
    s=base+i.ravel();A=(rr[s]+ex(A,m,s)).reshape(9,93)
    i=(r+m*w/2*(u*u+q*q)).argmin(2);s=base+i.ravel();M=(rr[s]+ex(M,m,s)).reshape(9,93)
    i=(r+(w/2*(u*u+q*q) if m else 0)).argmin(2);s=base+i.ravel();E=(rr[s]+ex(E,m,s)).reshape(9,93)
    R=R2
    if n in(10,30,100,300,1000):
        x=R[0,-1];lo=1.5*np.log2(1+max(0,np.log(n*1.5/(4*x)))/3)
        print(n,"best %.3f rule %.3f U %.3f one-improvement %.3f greedy-on-e %.2f greedy %.0f lower(5) %.3f"%(x,A[0,-1],Uf(n,0.,1.),M[0,-1],E[0,-1],n/2,lo),flush=True)
    if time.time()-t0>50:break
print("n",n,"max TU-U",worst,"time",time.time()-t0)

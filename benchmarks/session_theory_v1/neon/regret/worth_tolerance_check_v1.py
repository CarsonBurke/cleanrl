# SUPERSEDED by v2: the bias here is fitted exactly on the common rows by the right region only, so it does not test a wrong class.
import numpy as np, sys
bias=float(sys.argv[1]); n=10000; k=int(sys.argv[2])
z=np.linspace(-1,1,901); f=lambda a,w:a+w*z**3
u=np.unique(np.concatenate([np.linspace(-4,.5,1501),f(.75,.25),f(1,.4),np.linspace(1.4,4,300)])); du=np.gradient(u)
v=np.unique(np.concatenate([f(0,.8),f(1,.8)])); dv=np.gradient(v); U=u[:,None]; V=v[None]
S=n*((V-np.maximum(0,U)-bias)**2+(V-np.maximum(0,2*U-1)+bias)**2)+k*((U-1-bias)**2+(2*U-2+bias)**2)
P=.5*(U*U+V*V)-np.log(du)[:,None]-np.log(dv)[None]; m=2*n+2*k
def go(ss):
    o=[]
    for s in ss:
        L=-S/(2*s*s)-m*np.log(s)-P; M=L.max(); p=np.exp(L-M); o.append((M,p[u>=.5].sum(),p.sum()))
    B=max(a[0] for a in o); return sum(a[1]*np.exp(a[0]-B) for a in o)/sum(a[2]*np.exp(a[0]-B) for a in o)
print('bias',bias,n,k,'fixed %.3f learnt %.3f'%(go([1.]),go(np.geomspace(.02,2,16))))

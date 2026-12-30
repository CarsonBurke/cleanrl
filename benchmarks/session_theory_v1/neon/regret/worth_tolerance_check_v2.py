# Right-side mass in the two-context volume break. argv: e0 n k. e0 = root-mean-square error on the common rows that NO weights remove.
# k telling rows per context (2k in all). Learnt s: 24 scales even in log s on [.02,3]. The floor .02 makes this a finite-n check only.
import numpy as np, sys
e0=float(sys.argv[1]); n=int(sys.argv[2]); k=int(sys.argv[3])
z=np.linspace(-1,1,901); f=lambda a,w:a+w*z**3
u=np.unique(np.concatenate([np.linspace(-4,.5,1501),f(.75,.25),f(1,.4),np.linspace(1.4,4,300)])); du=np.gradient(u)
v=np.unique(np.concatenate([f(0,.8),f(1,.8)])); dv=np.gradient(v); U=u[:,None]; V=v[None]
S=n*((V-np.maximum(0,U))**2+(V-np.maximum(0,2*U-1))**2+2*e0**2)+5*k*(U-1)**2
P=-.5*(U*U+V*V)+np.log(du)[:,None]+np.log(dv)[None]; m=2*n+2*k
def go(ss):
    o=[]
    for s in ss:
        L=-S/(2*s*s)-m*np.log(s)+P; M=L.max(); p=np.exp(L-M); o.append((M,p[u>=.5].sum(),p.sum()))
    B=max(a[0] for a in o); return sum(a[1]*np.exp(a[0]-B) for a in o)/sum(a[2]*np.exp(a[0]-B) for a in o)
print('e0',e0,'n',n,'k',k,'fixed s=1 %.3f learnt %.3f'%(go([1.]),go(np.geomspace(.02,3,24))))

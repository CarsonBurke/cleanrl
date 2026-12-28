# Does return seem to fall with uncertainty when a reading is really worth more? And does the size of the row's own surprise recover the worth?
import numpy as np
r=np.random.default_rng(0); n=8_000_000; A=r.random(n); K=r.random(n)<.75-A/2; th,G=r.normal(size=(2,n)); Y=G+A*th; m=A*Y/(1+A*A); S=np.where(r.random(n)<.5,1,-1)
pay=2*m*th-m*m+2*np.where(K,1.,0.)*(2*S*S-1); z2=Y*Y/(1+A*A)
print("act  return regression (formula)   true worth   read off own surprise")
for lo in (.0,.2,.4,.6,.8):
    q=(A>=lo)&(A<lo+.2); a=A[q]; true=(a*a/(1+a*a)).mean(); g=pay[q]; w=(z2[q]-1)*g/2; b=(z2[q]-1)*(g-g.mean())/2
    print("%.1f  %.3f (%.3f)   %.3f   %.3f +- %.3f, with a baseline +- %.3f"%(lo+.1,g.mean(),(1.5-a+a*a/(1+a*a)).mean(),true,w.mean(),w.std()/len(w)**.5,b.std()/len(b)**.5))

"""innovation form w+=w+k(y-w u), k=u/(P s^2+u^2)... direct channel k*(physical slope - learner's forecast slope), priced one step later by p=(slope-w+)."""
import numpy as np
g=np.random.default_rng(0);n=2000000;th=g.standard_normal(n);u=.7;s=1.;y=th*u+s*g.standard_normal(n);P=1+u*u/s**2;w0=0*th;w1=(u*y/s**2)/P;k=u/s**2/P;dk=1/s**2/P-2*u*u/s**4/P**2
P2=P+4;w2=(P*w1+4*(th+.5*g.standard_normal(n)))/P2
true=(k*(th-w0)+dk*(y-w0*u))*(th-w1)
for nm,ph,fc in(('today physical, old forecast',w2,w0),('both today',w2,w2),('old physical, old forecast',w0,w0),('old physical, today forecast',w0,w2)):
    d=k*(ph-fc)*(w2-w1);print('%-30s direct channel mean %.4f | whole (gain channel with old residual) %.4f | true whole %.4f'%(nm,d.mean(),(d+dk*(y-w0*u)*(w2-w1)).mean(),true.mean()))
# truncated tail: w+=a, a=w (R=0, WJ=1), only the last pay c*a

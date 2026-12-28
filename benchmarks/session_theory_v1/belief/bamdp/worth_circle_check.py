import numpy as np
g=np.random.default_rng(0);t=np.linspace(0,2*np.pi,20001)[:-1];th,nu=np.cos(t),np.sin(t)
for a in(.2,.5,.9):
    s=1+a*a;f=lambda a:-a*a/16+(lambda w:th*w-w*w/2)(a*(a*th+nu)/(1+a*a)).mean()
    H=-a/8+(th-a*nu)*(2*a*th+(1-a*a)*nu)/s**3;print(a,'J num/formula %.6f %.6f'%((f(a+1e-5)-f(a-1e-5))/2e-5,-a/8+a/2/s**2),'E H %.6f Var %.6f %.6f max|H| %.3f'%(H.mean(),H.var(),1/8/s**3,abs(H).max()),'threshold r %.4f'%(s*s/4))
# a noisy reading of theta resolves share r: slope mean a[r/(2s^2)-1/8]
a=.5;s=1+a*a;N=2000000;t=g.uniform(0,2*np.pi,N);th,nu=np.cos(t),np.sin(t);y=a*th+nu;w=a*y/s;perp=np.sqrt(np.maximum(0,1-y*y/s))/np.sqrt(s) # theta=w+-perp
for sd in(.3,.7,1.2,3.):
    z=th+sd*g.standard_normal(N);l=2*(z-w)*perp/sd**2;m=w+perp*np.tanh(l/2);r=1-2*s*((th-m)**2).mean();lab=-a/8+(y/s**2+a/s*(m-w))*(m-w);print('r %.3f label mean %.4f formula %.4f'%(r,lab.mean(),a*(r/2/s**2-1/8)))
for sig in(.1,.5):
  for eta0 in(.5,2.):
    m=np.zeros(4000)
    for j in range(20000):
        X=m+sig*g.standard_normal(4000);t=g.uniform(0,2*np.pi,4000);th,nu=np.cos(t),np.sin(t);s=1+X*X;H=np.where(abs(X)<1,-X/8+(th-X*nu)*(2*X*th+(1-X*X)*nu)/s**3,0);m=np.clip(m+eta0*(j+5)**-.7*H,-1,1)
    print('sigma',sig,'gain',eta0,'share >.9 %.3f < -.9 %.3f between %.4f'%((m>.9).mean(),(m<-.9).mean(),(abs(m)<=.9).mean()))

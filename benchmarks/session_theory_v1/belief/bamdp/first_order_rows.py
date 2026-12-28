"""Known scalar body x'=.8x+.5sin(a)+.1x*a, pay x-.1x^2-.3a^2+.2ax, rule a=k(x). Value of the rule fitted by least squares on rows
whose acts miss the rule by da (independent of x, or always one way). Plain rows, against rows with their first-order effect removed."""
import numpy as np
G=.95;f=lambda x,a:.8*x+.5*np.sin(a)+.1*x*a;B=lambda x,a:.5*np.cos(a)+.1*x
r=lambda x,a:x-.1*x*x-.3*a*a+.2*a*x;R=lambda x,a:-.6*a+.2*x;k=lambda x:.6*np.tanh(1-x)
ph=lambda x:np.polynomial.chebyshev.chebvander(x/3.5,14)
dph=lambda x:np.stack([np.polynomial.chebyshev.chebval(x/3.5,np.polynomial.chebyshev.chebder(np.eye(15)[j]))/3.5 if j else 0*x for j in range(15)],1)
g=np.random.default_rng(0);x=g.uniform(-1.5,2.5,4000);xt=np.linspace(-1,2,200)
fit=lambda A,y:np.linalg.lstsq(A,y,rcond=1e-12)[0]
w0=fit(ph(x)-G*ph(f(x,k(x))),r(x,k(x)));V=ph(xt)@w0
x_=xt.copy();Vt=0
for t in range(600):Vt=Vt+G**t*r(x_,k(x_));x_=f(x_,k(x_))
print("value solver against direct sums, worst error",abs(V-Vt).max(),"| spread of V",V.std().round(2))
slope=lambda w:R(xt,k(xt))+G*B(xt,k(xt))*(dph(f(xt,k(xt)))@w)
for one in(0,1):
  for d in(.4,.2,.1,.05,.025):
    da=d*(np.ones_like(x) if one else g.normal(size=4000));a=k(x)+da;y=f(x,a)
    w1=fit(ph(x)-G*ph(y),r(x,a))
    w2=fit(ph(x)-G*(ph(y)-dph(y)*(B(x,a)*da)[:,None]),r(x,a)-R(x,a)*da)
    e=lambda w:np.sqrt(np.mean((ph(xt)@w-V)**2));s=lambda w:np.sqrt(np.mean((slope(w)-slope(w0))**2))/np.sqrt(np.mean(slope(w0)**2))
    print("one way" if one else "either way","gap",d,"| value error plain %.4f corrected %.4f | relative slope error plain %.4f corrected %.4f"%(e(w1),e(w2),s(w1),s(w2)))

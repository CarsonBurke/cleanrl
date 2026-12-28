# One linear body, weights sharing an unknown scale S in {.5, 4}. First act s only informs about S; the next is worth trying only if S looks large. Exact worth against a Gaussian belief of equal mean and covariance.
import numpy as np
S=np.array([.5,4.]); w0=np.array([.93,.07]); assert w0@S<1; y=np.linspace(-400,400,4000001); dy=y[1]-y[0]; F=lambda M:np.maximum(np.sqrt(M)-1,0)**2
U=np.linspace(0,3,300001); print("best next act, brute against (sqrt M - 1)^2: %.1e"%max(abs((M*U**2/(1+U**2)-U**2).max()-F(M)) for M in (.3,.9,1.5,3.9)))
for s in (.2,.35,.5,1.,2.,3.):
    j=w0[:,None]*np.exp(-y*y/2/(1+s*s*S[:,None]))/np.sqrt(2*np.pi*(1+s*s*S[:,None])); p=j.sum(0); M=(S[:,None]*j).sum(0)/np.maximum(p,1e-300); g=(p*F(M)).sum()*dy
    print("s %.2f: later gain per use %.2e, uses needed to pay %.3g; belief's mean and covariance say 0"%(s,g,s*s/max(g,1e-300)))

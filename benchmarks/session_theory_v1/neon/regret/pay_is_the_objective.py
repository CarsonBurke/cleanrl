"""Item 233. Exact-moment check by drawing: Q=level+d'a-a'Ha/2+noise, A~N(m,S), state tells one of two parts of d. H=diag(100,1), Var d=(2,1).
s=l'u+.5u'(ll'-S^-1)u, l=S^-1(A-m), u=b-m; charge -s G. Claims: mean charge = .5|b-a*|_H^2-.5|m-a*|_H^2; -s(G-V) has the same mean for
any V of the past, less noise. Also 229's sign: V that has dropped Z must not bias."""
import numpy as np
g=np.random.default_rng(1); n=4*10**6; H=np.array([100.,1.]); d=g.standard_normal((n,2))*np.sqrt([2.,1.]); S=np.array([.01,.01]); m=np.array([.01,.1]); lev=5+3*g.standard_normal(n)
A=m+g.standard_normal((n,2))*S**.5; G=lev+(d*A).sum(1)-.5*(A*A*H).sum(1)+g.standard_normal(n); l=(A-m)/S; a=d/H
for name,b in(('keeps d1',a*[1,0]),('keeps d2',a*[0,1]),('keeps both',a)):
    u=b-m; s=(l*u).sum(1)+.5*((l*u).sum(1)**2-(u*u/S).sum(1)); want=(.5*((b-a)**2*H).sum(1)-.5*((m-a)**2*H).sum(1)).mean()
    print(name,'exact %.4f'%want,*[f"| {k}: {x.mean():.4f}+-{x.std()/n**.5:.4f}" for k,x in(('raw',-s*G),('less level',-s*(G-lev)),('less a wrong V',-s*(G-5)))])

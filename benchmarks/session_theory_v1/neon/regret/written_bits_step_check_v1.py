"""Written bits (nats) of a cut from precision B to J (prior P): .5[ld J + ld(B-P) - ld P - ld(B-J)].
Step: tangent of the concave parts ld J, ld(B-P); the convex part -ld(B-J) kept whole.
(1) Astra's stationary scalar body where the full tangent fails. (2) Identity and curvature on random matrices."""
import numpy as np
from scipy.optimize import minimize_scalar
B=lambda j:1+2*j/(1+j); top=1+2**.5
I=lambda j:.5*np.log(j*(B(j)-1)/(B(j)-j)); 
for h in (2.,6.25,30.):
    f=lambda j:h/j+I(j); g=np.linspace(1,top-1e-9,400001)[1:]; k=f(g).argmin()
    j=1.0001; tr=[f(j)]
    for _ in range(200):
        c=.5/j+.5*(1/j-1/(1+j)); u=lambda x:h/x+c*x-.5*np.log(B(x)-x)
        j=minimize_scalar(u,bounds=(1,top-1e-12),method="bounded",options=dict(xatol=1e-13)).x; tr.append(f(j))
    print(f"loss weight {h}: start {tr[0]:.4f}, after 1,2,5 steps {tr[1]:.4f} {tr[2]:.4f} {tr[5]:.4f}, end {tr[-1]:.6f} at j={j:.4f}; best on a grid {f(g[k]):.6f} at {g[k]:.4f}; largest rise {max(np.diff(tr)):.1e}")
rng=np.random.default_rng(1); inv=np.linalg.inv; ld=lambda a:np.linalg.slogdet(a)[1]
def sq(S): w,v=np.linalg.eigh((S+S.T)/2); return (v*np.sqrt(np.maximum(w,0)))@v.T
e=0; bad=[0,0]; n=0
for _ in range(500):
    D=3; A=rng.normal(size=(D,D))*.5; q=rng.normal(size=(D,D)); Q=.3*q@q.T+.1*np.eye(D); r=rng.normal(size=(D,1))*2; R=r@r.T
    X0=np.eye(D); P0=inv(X0); X=A@X0@A.T+Q; P=inv(X); bb=lambda J:inv(A@inv(J)@A.T+Q)+R
    def pt():
        a=rng.normal(size=(D,D)); J0=P0+a@a.T; F=bb(J0); L=sq(F-P); o,_=np.linalg.qr(rng.normal(size=(D,D)))
        return J0,P+L@o@np.diag(rng.uniform(.02,.98,D))@o.T@L
    p,s=pt(),pt(); F=bb(p[0]); Lx=sq(X-inv(F)); Li=np.linalg.pinv(Lx); U=Li@(X-inv(p[1]))@Li
    e=max(e,abs(-.5*ld(np.eye(D)-U)-.5*(ld(p[1])+ld(F-P)-ld(P)-ld(F-p[1]))))
    m=[(x+y)/2 for x,y in zip(p,s)]; v=lambda z:-ld(bb(z[0])-z[1]); w=lambda z:ld(z[1])+ld(bb(z[0])-P)
    n+=1; bad[0]+=v(m)>(v(p)+v(s))/2+1e-9; bad[1]+=w(m)<(w(p)+w(s))/2-1e-9
print(f"matrices: identity off by {e:.1e}; of {n} pairs (memory before, after): convex part not convex {bad[0]}, concave part not concave {bad[1]}")

"""Item 109: exact small life in which the Bayes course is known. Checks its total loss to a course told J.

Pay means are the closed forms of 107/109; only the lived signs are drawn. No act is chosen by search."""
import numpy as np
def life(rho,b,N,n=200000,seed=1):
    g=np.random.default_rng(seed); J=g.choice([-1,1],n); m=np.zeros(n); c=rho**2/(2*(1-b*b)); tot=0.
    worth=lambda x,mm,bel: -x*x/2+(rho*mm+x*b)*(rho*bel+x*b)-(rho*bel+x*b)**2/2  # true context mm, belief bel
    for _ in range(N):
        x=rho*b*m/(1-b*b)
        tot+=(c-worth(x,J,m)).mean()
        R=np.where(g.random(n)<(1+b)/2,1,-1); t=rho/(1+b*R); A=np.where(g.random(n)<(1+J*t)/2,1,-1)
        m=(m+A*t)/(1+m*A*t)
    return tot
print("log 2 =",np.log(2).round(4))
for rho,b,N in ((1/3,1/3,10),(1/3,1/3,100),(1/3,1/3,400),(.1,1/3,4000),(.05,1/3,8000)):
    print(f"rho={rho:.3f} b={b:.3f} N={N}: loss of full memory {life(rho,b,N,20000):.4f}; floor for sign-blind first act {N*b*b*rho**2/(2*(1-b*b)):.4f}")

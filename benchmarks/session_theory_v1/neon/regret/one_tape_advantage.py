"""Item 116: act contrasts from ONE tape by one linear solve. Checks the algebra, the bound and the rate.

Tape of a sure course with given levels V_t: r_t = V_t + A_t - V_{t+1}, A_t = phi_t'w*, phi_t = z_t (x) psi_t centred."""
import numpy as np
g=np.random.default_rng(1)
def tape(n,m,k=2,B=0.,death=True):
    psi=g.normal(size=(n,m)); z=g.normal(size=(n,k)); phi=(z[:,:,None]*psi[:,None]).reshape(n,-1)/np.sqrt(m*k)
    d=m*k; w=g.normal(size=d)*3; V=np.r_[np.cumsum(g.normal(size=n))[::-1],0.] if death else np.cumsum(g.normal(size=n+1))
    A=phi@w; r=V[:-1]+A-V[1:]; eps=B*g.normal(size=n); b=V[:-1]+eps            # level error fixed before the act
    bn=0. if death else V[-1]+B
    P=np.cumsum(phi,0); s=P[-1]; M=P.T@phi; G=phi.T@phi; H=G+np.outer(s,s)
    what=np.linalg.solve(M,P.T@r-phi.T@b+s*bn); e=what-w
    x=phi.T@eps; bound=2*np.sqrt(x@np.linalg.solve(H,x))+2*abs(V[-1]-bn)
    return abs(M+M.T-H).max(), np.sqrt(e@H@e), bound, (phi@e).var()/A.var(), ((phi@e)**2).mean()
print("exact levels:   sym err %.1e, error %.1e"%tape(2000,10)[:2])
print("prefix, exact:  sym err %.1e, error %.1e"%tape(2000,10,death=False)[:2])
for n in (1000,10000,100000):
    R=[tape(n,20,B=10.) for _ in range(5)]
    print(f"n={n:6d} d=40 level rms 10: err/bound max {max(a[1]/a[2] for a in R):.2f} | C/sum A^2 {np.mean([a[3] for a in R]):.4f} | mean sq err {np.mean([a[4] for a in R]):.3f}, d B^2/n = {40*100/n:.3f}, bound 4dB^2/n = {160*100/n:.3f}")

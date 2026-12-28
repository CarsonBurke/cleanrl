# One improvement of the greedy reader u = E rho: when does it leave the habit? Uniform body (sharp reveals) and Gaussian body (smooth), by brute force against the formulas.
import numpy as np
from scipy.interpolate import CubicSpline
r=np.random.default_rng(6); rho=np.linspace(-1,1,21); up,dn=(1+rho)/2,(1-rho)/2; H=7; e=0; lo=9; it=0
for t in range(100):
    w0=r.dirichlet(np.ones(21)*r.choice([.05,.3,2])); w0=(w0+w0[::-1])/2 if t%3==0 else w0
    mom=lambda p,q:(lambda w:w@rho/w.sum())(w0*up**p*dn**q); m={(p,q):mom(p,q) for p in range(H+1) for q in range(H+1-p)}
    A=lambda f,p,q:(1+m[p,q])/2*f[p+1,q]+(1-m[p,q])/2*f[p,q+1]
    Vs=[{k:0. for k in m}]                      # V*
    for h in range(1,H+1): V=Vs[-1]; Vs.append({(p,q):(lambda D,g:(lambda x:2*g*x-x*x+x*D)(g+D/2)+V[p,q])(A(V,p,q)-V[p,q],abs(m[p,q])) for p,q in m if p+q<=H-h})
    pol=[{k:abs(m[k]) for k in m} for h in range(H+1)]                    # greedy size with h places left
    for sweep in range(H):
        U=[{k:0. for k in m}]
        for h in range(1,H+1): V=U[-1]; U.append({(p,q):2*abs(m[p,q])*pol[h][p,q]-pol[h][p,q]**2+pol[h][p,q]*(A(V,p,q)-V[p,q])+V[p,q] for p,q in m if p+q<=H-h})
        if sweep==0:
            W=[{k:0. for k in m}]                                         # the formula
            for h in range(1,H): V=W[-1]; W.append({(p,q):(lambda g:A({x:m[x]**2 for x in m},p,q)-m[p,q]**2+(1-g)*V[p,q]+A({x:abs(m[x])*V[x] for x in V},p,q))(abs(m[p,q])) for p,q in m if p+q<=H-h-1})
            for h in range(1,H): e=max(e,max(abs(W[h][k]-(A(U[h],*k)-U[h][k])) for k in W[h]))
        gap=Vs[H][0,0]-U[H][0,0]; 
        if gap<1e-12: it=max(it,sweep); break
        pol=[None]+[{(p,q):min(1,max(0,abs(m[p,q])+(A(U[h-1],p,q)-U[h-1][p,q])/2)) for p,q in m if p+q<=H-h} for h in range(1,H+1)]
        if sweep==0: lo=min(lo,pol[2][0,0]-abs(m[0,0]))
print("uniform body: gain formula error %.1e; least extra departure at 2 places %.1e; improvements to reach the optimum with %d places: %d"%(e,lo,H,it))
sg=.5; J=4.; x=np.linspace(-4,4,641); dx=x[1]-x[0]; phi=lambda t:np.exp(-t*t/2/sg**2)/np.sqrt(2*np.pi)/sg; L=np.linspace(-10,10,801); mid=400
def Q(V,d,u):
    m=d*np.tanh(L/2); p=1/(1+np.exp(-L)); u=np.broadcast_to(u,L.shape)[:,None]; A,B=(1+d)/2*phi(x-u)+(1-d)/2*phi(x+u),(1-d)/2*phi(x-u)+(1+d)/2*phi(x+u)
    return 2*m*u[:,0]-u[:,0]**2+((p[:,None]*A+(1-p)[:,None]*B)*CubicSpline(L,V)(np.clip(L[:,None]+np.log(A/B),-10,10))).sum(1)*dx
for h in (3,5,8):
    k0=2**(1/(h-1))-1; out=[]
    for c in (.95,1.05):
        d=(c*k0/J)**.25; m=d*np.tanh(L/2); V=np.zeros(len(L))
        for i in range(h-1): V=Q(V,d,m)
        s=np.array([Q(V,d,u)[mid]-V[mid] for u in np.geomspace(.02,1,40)]); out.append("k at %.2f of threshold: best gain of any departure %.1e, coefficient %.4f (formula %.4f)"%(c,s.max(),s[0]/.02**2,(1+c*k0)**(h-1)-2))
    print("smooth body,",h,"places, threshold k %.3f:"%k0,"; ".join(out))

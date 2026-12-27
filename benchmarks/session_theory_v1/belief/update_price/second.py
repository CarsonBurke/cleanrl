# Pay along a lasting change of acts pi_e = pi(1+eX+e^2Y/2+..): J(e) = J + e E[XA] + e^2 E[(Y/2 + b(x)X)A] + O(e^3), all under the HELD law, b(x')=E[b(x)+X|x'].
# Z = Y/2+bX has mean 0 over acts at each place, so E[ZA] is read from held rows by the same equation as E[XA], with Z's own arrival sum: E[(Z+c)(r-J+v'-v)], any v.
# Exact sums, random bodies of 6 places and 4 acts; the left side by differences of the true pay.
import numpy as np
r=np.random.default_rng(0);S,U=6,4
def stat(K):return np.linalg.lstsq(np.vstack([K.T-np.eye(S),np.ones(S)]),np.r_[np.zeros(S),1],rcond=None)[0]
for i in range(6):
    P=r.dirichlet(np.ones(S)*.4,(S,U));R=r.normal(size=(S,U));l=r.normal(size=(S,U));g=r.normal(size=(S,U))
    pol=lambda e:(lambda q:q/q.sum(1,keepdims=True))(np.exp(l+e*g))
    def pay(e):p=pol(e);return stat(np.einsum('xu,xuy->xy',p,P))@(p*R).sum(1)
    p=pol(0);K=np.einsum('xu,xuy->xy',p,P);mu=stat(K);J=pay(0);h=np.linalg.lstsq(np.vstack([np.eye(S)-K,mu]),np.r_[(p*R).sum(1)-J,0],rcond=None)[0];A=R-J+P@h-h[:,None]
    X=g-(p*g).sum(1,keepdims=True);Y=X**2-(p*X**2).sum(1,keepdims=True)
    def arr(Z):return np.linalg.lstsq(np.vstack([np.eye(S)-(mu[:,None]*K/mu).T,mu]),np.r_[np.einsum('x,xu,xu,xuy->y',mu,p,Z,P)/mu,0],rcond=None)[0]
    E=lambda f:np.einsum('x,xu,xu',mu,p,f);b=arr(X);Z=Y/2+b[:,None]*X;c=arr(Z);v=r.normal(size=S)*3;e=1e-3
    row=np.einsum('x,xu,xu',mu,p,(Z+c[:,None])*(R-J+P@v-v[:,None]));t=(pay(e)-2*pay(0)+pay(-e))/(2*e*e)
    print('slope true %+.5f held %+.5f | bend true %+.5f held %+.5f rows with a wrong v %+.5f | acts-only part %+.5f, places part %+.5f'%((pay(e)-pay(-e))/(2*e),E(X*A),t,E(Z*A),row,E(Y*A)/2,E(b[:,None]*X*A)))
print('how far the lasting moves of climb.py leave the held acts, in nats a turn = 6 (move/noise)^2/2, noise .063 / .079 after limits:')
for m,lim in((.02,.017),(.05,.042),(.1,.082),(.2,.162)):print('   move %.2f: %.2f / %.2f'%(m,3*(lim/.063)**2,3*(lim/.079)**2))

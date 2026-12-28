"""Averaging the root write over several places at which the reads are right: the drop is at least the mean of the single drops."""
import numpy as np
g=np.random.default_rng(0);P=lambda v:np.clip(v,-1,1);w=9.;w2=9.
def root(a,s):
    D=P(a+s)-a;return np.sign(D)*np.sqrt(np.maximum(2*s*D-D*D,0))
for _ in range(20000):
    n=int(g.integers(1,8));M=int(g.integers(1,9));u=g.normal(size=n)*2;z=g.normal(size=n)*g.choice([.5,3]);step=0;gain=0
    for i in range(M):                       # scalar acts; u gives raw output t_i = a*_i + n_i/K_i exactly
        J=g.normal(size=n);t=J@u;K=g.uniform(.3,3);a=P(J@z);s=P(t)+(t-P(t));q=K*(s-a)      # Q=-K(a-s)^2/2
        m=K*(a-s)**2/2-K*(P(t)-s)**2/2;b2=J@J;step=step+J*root(a,q/K)/b2/M;gain+=2*m/(K*b2)/M
    w=min(w,((z-u)**2).sum()-((z+step-u)**2).sum()-gain)
print("least (drop - mean promised drop)",w)
for name in("last row only","mean of all rows so far"):
    z=0.;L=0;T=2000
    for t in range(T):
        c=.5 if t%2==0 else -.5;L+=(z-c)**2/2                  # one weight, wanted acts +-1/2 in turn
        if name[0]=="l":z+=root(z,c-z)
        else:
            k=t+1;p=(t//2+1)/k;z+=p*root(z,.5-z)+(1-p)*root(z,-.5-z)
    print(name,"loss a turn",L/T,"(best fixed weight .125)")

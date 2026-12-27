# Astra's rule that needs no life length: unknown slope theta with an unknown intercept, loss (u-theta)^2 a turn, reading noise 1.
# k = turns so far + 1, w = mean of past acts, m = mean of theta: u = w + sign(m-w) max(|m-w|, sqrt(2/3) k^-1/4). Claimed: loss/sqrt(N) at most 2.4102 in the limit. Exact belief, theta ~ N(0,1).
import numpy as np
r=np.random.default_rng(0);L=4000;N=300000;m=np.zeros(L);w=np.zeros(L);D=np.ones(L);R=np.zeros(L);marks={1000,10000,30000,100000,300000}
for k in range(1,N+1):
    g=m-w;u=w+np.where(g>=0,1,-1)*np.maximum(abs(g),(2/3)**.5*k**-.25);R+=(u-m)**2+1/D
    D2=D+(k-1)/k*(u-w)**2;m=m+np.sqrt(np.maximum(1/D-1/D2,0))*r.standard_normal(L);w+=(u-w)/k;D=D2
    if k in marks:print('N %7d | loss/sqrt(N) %.3f +- %.3f'%(k,R.mean()/k**.5,R.std()/L**.5/k**.5),flush=True)

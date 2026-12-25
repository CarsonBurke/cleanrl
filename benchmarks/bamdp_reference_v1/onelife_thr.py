import numpy as np
def L(N,d,v,ell,noise):
    room=d*np.log(1+N/(d*v)); be=np.sqrt(1+(room+2*np.log(20) if noise else 0)); return 2*be*np.sqrt(N*np.exp(ell)*(v+1)*room)
for noise in (0,1):
  for d in (1,4,16):
    for al in (.1,.5,1.):
        b=int(np.ceil(2*(1+al)/al)); v=.5
        N=10.
        while min((1+al)*(2+L(N,d,sv,e,noise)) for e in (.05,.1,.3) for sv in ((.1,) if noise else (.01,.1,1.)))>min(al*v*N,((1+al)*(1-1/b)-1)*N): N*=1.03
        print('noise',noise,'d',d,'alpha',al,'b',b,'Covers holds with C=0, earner at half the pay, from N =',f'{N:.2g}')

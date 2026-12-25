# value of the bound of life_rate / life_likely, without broken promises, jumps, bias, compared with N c, for c = 1.
import numpy as np, itertools
def bound(N,d,v,p,ell,delta,L=1.,off=None):
    # prior p*I, features with |phi|^2 <= L; X = p L; room = d log(1 + N L p/(d v)) for P0 = p I
    room=d*np.log(1+N*L*p/(d*v)); X=p*L
    e=d if off is None else off    # |theta-S0|^2 in prior units; d if theta is a typical draw
    beta=np.sqrt(e+room+2*np.log(1/delta))
    return 2*beta*np.sqrt(N*np.exp(ell)*(v+X)*room), room, beta
for N in (1000,10000,100000,1000000):
  for off in (None,0.):
    print("N",N,"theta-S0 typical" if off is None else "prior mean exact")
    for sd in (1.,.3,.1,.03,.01):
      row=[]
      for nz in (1.,.3,.1,.03,.01):
        b,room,beta=bound(N,16,nz**2,sd**2,.1,.05,off=off); row.append(b/N)
      print("  prior sd of an episode's pay %5.2f c; noise sd 1, .3, .1, .03, .01 c: bound/(N c) ="%sd," ".join("%8.2f"%x for x in row))

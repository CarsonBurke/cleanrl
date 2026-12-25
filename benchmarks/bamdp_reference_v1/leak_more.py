import sys;sys.argv=['x','none'];exec(open(__file__.replace('leak_more','leak_write').replace('leak_trunc','leak_write')).read())
for d,K in ((3,100),(3,1000),(3,8000),(6,1000),(6,8000)):
    F,mu=rand(K,d,10);print(f"d={d} K={K}: bayes {life('bayes',F,mu,5000,10)[0]:.0f}",flush=True)
for N in (2000,8000,32000):
    F,mu=rand(100,6,20);G,nu=shared(10,.95,20);print(f"N={N}: random6x100 key {life('key',F,mu,N,20)[0]:.0f} bayes {life('bayes',F,mu,N,20)[0]:.0f} | shared10 at .95 key {life('key',G,nu,N,20)[0]:.0f} joseph {life('joseph',G,nu,N,20)[0]:.0f} bayes {life('bayes',G,nu,N,20)[0]:.0f}",flush=True)
for sd in (1,):
  for d in (3,6,12,24):
    print(f"error, d={d} K=300 N=5000 against:"+' '.join(f"e={e}: {life('bayes',*rand(300,d,20,seed=sd,e=e),5000,20)[0]:.0f}" for e in (0.,.05,.1)),flush=True)

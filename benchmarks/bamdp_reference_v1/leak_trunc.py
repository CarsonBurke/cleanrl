import sys;sys.argv=['x','none'];exec(open(__file__.replace('leak_more','leak_write').replace('leak_trunc','leak_write')).read())
# the best and second version at random places, so that the cut does not keep them by design
for K,rho in ((10,.3),(10,.8)):
    F,mu=shared(K,rho,40);rng=np.random.default_rng(5);mu=np.array([rng.permutation(m) for m in mu])
    print(f"shared K={K} overlap {rho}: bayes {life('bayes',F,mu,N,40)[0]:.0f} "+' '.join(f"trunc{r} {life('trunc',F,mu,N,40,r=r)[0]:.0f} drop{r} {life('drop',F,mu,N,40,r=r)[0]:.0f}" for r in (1,3,6,9,11)),flush=True)

"""One network behind all claims: a share rho of each change of the claim followed goes to all others. When is the best version lost? Hand estimate: the others fall by (1-.5) each on own evidence, so the best starts at 1 and
sinks by about rho (K-1) .5; it is lost when that passes 1-.5, i.e. rho (K-1) > 1."""
src=open(__file__.replace('own_leak','own_stream')).read().split("print('--- start and rule")[0]
exec(src)
for K in (3,10,30):
    for x in (.25,.5,1,2,4):
        rho=x/(K-1)
        if rho<=1:
            o=life(K,10000,'ucb','leak',rho,L=200);print(f"K={K:2d} rho(K-1)={x:4} rho={rho:.3f} regret {o['regret']:7.1f} of {2000} | ends on best {o['settled']:.2f}",flush=True)

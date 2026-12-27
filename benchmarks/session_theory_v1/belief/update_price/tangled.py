# Free and paid directions share rows (Astra's counterexample). Row = f(x)'free + u_t g(x) paid + noise 1, u_t = +-t^-1/4, same spend in every arm; three places x visited at random.
# Precision left for the paid direction after the free ones are not known: S = J_pp - J_pf J_ff^-1 J_fp, over 2 sqrt t (its value were nothing tangled).
import numpy as np
r=np.random.default_rng(0);N=1000000;t=np.arange(1,N+1);amp=t**-.25;x=r.integers(0,3,N);g=np.array([1.,.4,-.8]);g=g/np.sqrt((g**2).mean());coin=r.choice([-1.,1.],N)
arms={'one-sided push':np.ones(N),'coin each turn':coin,'sides in turn':np.where(t%2==0,1.,-1.),'half push, half coin (same spend)':(1+coin)/2**.5}
frees={'free: a level only, paid effect alike everywhere':(np.ones((3,1)),np.ones(3)),'free: a level only, paid effect differs by place':(np.ones((3,1)),g),'free: a value for each place':(np.eye(3),g)}
for nf,(F,G) in frees.items():
    print(nf)
    for na,sg in arms.items():
        z=amp*sg*G[x];o=[]
        for n in(10000,N):
            f=F[x[:n]];Jff=f.T@f;Jfp=f.T@z[:n];S=(z[:n]**2).sum()-Jfp@np.linalg.solve(Jff,Jfp);o.append(S/2/n**.5)
        print('   %-34s share kept at 1e4 turns %.3f, 1e6 turns %.3f'%(na,*o))

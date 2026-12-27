# Ridge: pay a*x - k(x) y^2/2, learning y <- y - eta (k y + s n). Cost a turn of the bouncing, whole-life slope in x, and the plain slope averaged over the weights lived.
import numpy as np
r=np.random.default_rng(0);eta,s=.1,1.;L,T=200_000,400
def cost(k,n):
    y=np.zeros(L);c=0;v=0
    for t in range(T):
        y=y-eta*(k*y+s*n[t%len(n)][r.permutation(L)] if False else k*y+s*n[t]);
        if t>=T//2:c+=(k*y*y/2).mean();v+=(y*y/2).mean()
    return c/(T/2),v/(T/2)
for ek in(.2,.5,1.,1.5,1.8):
    k=ek/eta;g=np.random.default_rng(1);n=[g.normal(size=L).astype('f4') for _ in range(1)]
    def go(k):
        g=np.random.default_rng(1);y=np.zeros(L);c=v=0.
        for t in range(T//2):
            y=y-eta*(k*y+s*g.standard_normal(L,dtype='f4'))
            if t>=T//4:c+=(k*y*y/2).mean();v+=(y*y/2).mean()
        return c/(T//4),v/(T//4)
    h=.02*k;c,v=go(k);d=(go(k+h)[0]-go(k-h)[0])/(2*h)
    print('eta k %.1f cost %.4f (%.4f) | whole-life slope per k %.5f (%.5f) | plain lived %.5f (%.5f) | ratio %.2f (%.2f)'%(ek,c,eta*s*s/(2*(2-ek)),d,eta**2*s*s/(2*(2-ek)**2),v,eta*s*s/(2*k*(2-ek)),v/d,(2-ek)/ek))

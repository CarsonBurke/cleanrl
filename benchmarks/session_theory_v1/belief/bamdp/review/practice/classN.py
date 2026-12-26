# smallest N at which `long` of bayes_all holds: chances of K wants, any prior, C=0, delta=1/N, P=p1=1
import math, itertools
def need(N,K,M,al,e,ell,c,S0,s,b):
    E=K*(max(S0,1-S0)**2)/c; L=math.log(N)
    room=K*math.log(c)+K*math.log((K/c+N/s)/K)
    beta=math.sqrt(E+room+2*L); Z=math.sqrt(2*s*N*L)
    lost=Z+2*beta*math.sqrt(N*math.exp(ell)*(s+c)*room)
    G=K*min(M,N)
    return (1+al)*(2+lost+G) <= ((1+al)*(1-1/b)-1)*e*N
def small(K,M,al,e,s=1.0,S0=0.0,best=True):
    def ok(N):
        for ell in ([.02,.1,.3] if best else [1.]):
            for c in ([.01,.03,.1,.3,1.] if best else [1.]):
                if need(N,K,M,al,e,ell,c,S0,s,1e4 if best else 20): return True
        return False
    N=10.
    while not ok(N):
        N*=1.05
        if N>1e13: return float('inf')
    return N
print("K M alpha e | learns_all numbers(ell=1,P0=1,b=20) | tuned (ell,P0,b) | tuned, S0=1/2, s=1/4")
for K,M,al,e in [(2,0,.5,.5),(3,0,.5,.5),(10,0,.5,.5),(10,0,.9,.5),(10,0,.1,.5),(10,100,.5,.5),(10,10000,.5,.5),(100,0,.5,.5),(10,0,.5,.1)]:
    print(K,M,al,e,"| %.1e | %.1e | %.1e"%(small(K,M,al,e,best=False),small(K,M,al,e),small(K,M,al,e,s=.25,S0=.5)), "| not learning max(e,1/K)*(1+a)=%.2f"%(max(e,1/K)*(1+al)))

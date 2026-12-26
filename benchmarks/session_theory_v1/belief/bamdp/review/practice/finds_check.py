import numpy as np, math, sys
sys.path.insert(0,'/home/marvin/Documents/repositories/cleanrl/benchmarks/bamdp_reference_v1')
# A: probes. K skills cost M, probe i costs 1 and pays theta_i/10. No noise, theta=e_good, beta=1, l=1 (finds_exact)
def ruleA(K,M,N,v,good,probes=True):
    F=np.vstack([np.eye(K)]+([np.eye(K)/10] if probes else [])); B0=np.r_[np.full(K,M),np.ones(K,int)][:len(F)]
    th=np.eye(K)[good]; P=np.eye(K); S=np.zeros(K); t=0; got=0.; built=set(); order=[]
    while t<N:
        w=np.sqrt(np.einsum('ij,jk,ik->i',F,P,F)); q=np.minimum(1,F@S+w)
        b=np.array([0 if x in built else B0[x] for x in range(len(F))]); val=q*np.maximum(N-t-b,0)
        x=int(np.flatnonzero(val>=val.max()-1e-9)[0]); order.append(x); t+=b[x]; built.add(x); d=0
        while t<N:
            f=F[x]; g=P@f; s=v+f@g; d+=math.log(s/v); y=f@th; got+=y; S=S+g/s*(y-f@S); P=P-np.outer(g,g)/s; t+=1
            if d>=1: break
    return got,order
for K,M,N in [(10,100,1000),(5,100,1000),(10,10,1000),(10,100,5000)]:
    best=None
    for v in (.01,.1,1.,10.):
        g=[ruleA(K,M,N,v,i)[0] for i in range(K)]
        if best is None or np.mean(g)>best[1]: best=(v,np.mean(g),min(g))
    o=ruleA(K,M,N,best[0],K-1)[1]
    print(f"A K={K} M={M} N={N}: rule mean {best[1]:.0f} worst {best[2]:.0f} (best v {best[0]}); probes taken before the good skill: {sum(x>=K for x in o[:o.index(K-1)] if True) if K-1 in o else sum(x>=K for x in o)}; tester (all probes, then build) {N-K-M}")
# C: finds_noisy, smallest N with bound < N p, p=1, C=1, delta=.05
def bound(N,d,M,v,l=1):
    J=d*math.log(1+N/(d*v)); b=math.sqrt(1+J+2*math.log(20)); return 2*b*math.sqrt(N*math.e*(v+1)*J)+M*(J+1)
for v in (.25,.01):
    for d in (2,6,20,100):
        out=[]
        for M in (1,10,100):
            for sh in (1,.5):
                lo,hi=1,2**50
                while hi-lo>1:
                    m=(lo+hi)//2
                    if bound(m,d,M,v)<sh*m: hi=m
                    else: lo=m
                out.append(f"M={M} <{sh}N: {hi:.2g}")
        print("C v",v,"d",d,"; ".join(out))
# D: the coordinator's own script with the beta the theorem asks for
src=open('/home/marvin/Documents/repositories/cleanrl/benchmarks/bamdp_reference_v1/finds.py').read().split('\ntable(')[0]
ns={}; exec(src,ns)
for N in (80,320,1280,5120):
    d=6; J=d*math.log(1+N/(d*.01)); beta=math.sqrt(2.02+J+2*math.log(20))
    for b in (1.,beta):
        ns['BETA']=b
        R=[ns['life'](N,10,10,ns['world'](i),'weighed',i) for i in range(6)]
        z={k:np.mean([r[k] for r in R]) for k in R[0]}
        print(f"D N={N} beta={b:.1f} loss {1-z['got']/z['top']:.3f} own bound {z['own']/z['top']:.2f} formula {z['formula']/z['top']:.2f} build {z['build']:.0f} phases {z['phases']:.0f}",flush=True)

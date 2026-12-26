import numpy as np, math
e1=1+math.e
print("== A. silent skills, 34, each good w.p. p after k practices, practice loses 1, steady a. short of the best agent told the law; never trying; ratio = largest factor that still says something")
def world(N,K,k,p,a,kb=None):
    """best agent (kb None) or: tries every skill for kb+1 practices in turn, as long as best under belief 'k=kb'"""
    F=N*a*(1-p)**K
    def V(k):   # value under takeoff k; D[j][t]: try?
        D={} ; val=np.zeros((K+1,N+1))
        for j in range(K,-1,-1):
            for t in range(N,-1,-1):
                rem=N-t; s=rem*a; b=s; tr=False
                if j<K and rem>0:
                    m=min(k,rem); 
                    if rem<=k: c=float(rem)
                    else: c=k+(1-p)*(1+val[j+1][t+k+1])
                    if c<b-1e-12: b=c;tr=True
                val[j][t]=b; D[j,t]=tr
        return val,D
    val,D=V(k)
    if kb is None: return val[0][0]-F, N*a-F
    _,D=V(kb)
    pr=1.;L=0.;t=0;j=0
    while t<N:
        if not D[j,t]: L+=pr*(N-t)*a; break
        n=min(kb+1,N-t); m=min(k,n); 
        # good: k ones then 0; bad: n ones
        L+=pr*(p*m+(1-p)*n) if n>k else pr*n
        if n>k: pr*=1-p
        t+=n;j+=1
    return L-F, N*a-F
for a in (.5,.9):
  for p in (1/34,.1,.3):
    for k in (1,5,20,80):
        r=[]
        for N in (500,1000):
            o,n=world(N,34,k,p,a); c2=world(N,34,k,p,a,2*k)[0]
            lf=min((k+1)*j+N*(1-p)**j for j in range(0,35))+e1*o
            r.append(f"N={N}: best {o:6.1f} never {n:6.1f} ratio {n/o:5.1f}; learn_first>= {lf:7.0f}; 2x too slow, actual {c2/o:4.2f}x (bound {2*e1*o:6.0f})")
        print(f"a={a} p={p:.3f} k={k:2d} | "+" | ".join(r))
print("factors: kept",e1,"slow_safe c=2",2*e1,"c=3",3*e1,"lift_known",4*e1,"lift_unknown N=500 (m=9)",9*e1,"N=1000 (m=10)",10*e1,"every_act 35")
print("largest loss of best agent for which bound < N:",{n:(500/f,1000/f) for n,f in dict(kept=e1,slow2=2*e1,lift_known=4*e1,every=35).items()},"unknown",500/(9*e1),1000/(10*e1))

print("== B. doubt: smallest w at which (1+e)/w * believed optimum < never")
def dbt(N,K,k,p,a):
    n=world(N,K,k,p,a)[1]; best=None
    for w in np.linspace(1,.01,100):
        o=min(world(N,K,k,p*w,a)); 
        if e1/w*o<n: best=w
        else: break
    return best
for k in (5,20):
    for p in (.1,.3,1.):
        for K in (1,34):
            print(f"k={k} p={p} K={K} a=.5:",[dbt(N,K,k,p,.5) for N in (500,1000)])

print("== C. common_breaks at K=34: least price never looks if its first price >= 1/4")
def first(N,q):   # one practice at 1, good w.p. q then 0 for ever, else leave: least x with 1-x - q*beta*x/(1-beta)=0
    return 1/(1+q*N)
def looker(N,K,w,p,a):
    # kind law: look on until good; hard: one look
    L=0.;pr=1.
    F=(1-p)**K*a
    kind=sum((1-p)**j*1. for j in range(K)) - K*a*(1-p)**K
    # some good: every look loses 1 (floor 0); none good: 1-a each
    return w*kind+(1-w)*(1-a)
for N in (500,1000,1156):
    K=34;a=.25;p=1/K
    never=lambda w:w*N*a*(1-(1-p)**K)
    w0=1/K; w1=(1/a-1)/(N*p)  # price = a
    print(N,"as in the theorem w=1/K: never",round(never(w0),2),"looker",round(looker(N,K,w0,p,a),2),"| largest w at which least price does not look",round(w1,3),"never",round(never(w1),1),"looker",round(looker(N,K,w1,p,a),2))

print("== D. law + lift: skill j: law own: 1, then 1/2 until it comes good (chance h per practice), then 0; law none: always 1. steady a. lift none, or 1 then 1/2. raw loss is shown")
def price(T,h,s0):
    b=T/(T+1)
    # charge x; after first practice state: loss 1/2 w.p. (1-h) else 0 (then live at 0)
    # x s.t. best of going on for ever =0 ; go(x)= value from 'half' state
    def go(x): # G=(1-h)(.5-x+bG)+h(-x/(1-b))
        return ((1-h)*(.5-x)+h*(-x/(1-b)))/(1-(1-h)*b)
    lo,hi=0.,1.
    for _ in range(80):
        x=(lo+hi)/2
        g=go(x); live=(.5-x)/(1-b)
        v= g if s0=='half' else 1-x+b*min(0,g,live)
        if v>=0: lo=x
        else: hi=x
    return lo
def run(N,a,h):
    out={}
    # combined: 2 practices, tell own if the second shows less, then phases 1,2,4,.. of least price for the told law
    # world (none, lift)
    L=(1-a)*1+(1-a)*.5; t=2; T=1; prac=0
    while t<N:
        n=min(T,N-t)
        if price(T,h,'start')<a and price(T,h,'half')<a: L+=n*.5*(1-a); prac+=n
        t+=n;T*=2
    out['none,lift combined, phases']=(L,prac)
    # one horizon
    out['none,lift combined, one phase']=(1.5*(1-a)+(N-2)*.5*(1-a) if price(N,h,'half')<a else 1.5*(1-a))
    # other: 2 practices, 1 steady episode as a reference (raw a or a/2), then right law
    out['none,lift with reference']=1.5*(1-a)
    out['none,none']=2*(1-a)
    ref=1+.5*(1-h)+a+sum(.5*(1-h)**j for j in range(2,N-1))
    out['own,no lift with reference']=ref
    out['own,no lift combined, one phase']=ref-a
    return out
for N in (500,1000):
    for a in (.1,.3):
        print(N,a,{k:(np.round(v,2)).tolist() for k,v in run(N,a,.1).items()})
print("== E. learning paid at the heaviest weight: g=1 for 20 episodes then .01; T=20 tells; steady .1; then free")
print("learn first",20*1.,"wait",20*.1+20*.01)
print("== F. T needed to see one take-off")
for k in (5,20,80):
    print(k,"err after all 34 tried at p=1/34:",round((33/34)**34,3),"episodes",34*(k+1))

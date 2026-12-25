from camp import *
# one parity row of K bits: every dig costs c, betting blind loses l, a full row settles the bet
for K in (1,2,4,8,16,32):
    l=.01;c=1/4
    acts=lambda d:[(l if d else 0,d)]+([(c,d-1)] if d else [])
    report(f'row K={K} c={c} l={l}',K,acts)
# R rows that all tell the same bit; any full row settles it. Target rule: equal loss on every cell, dug or not, and on the bet.
for R,K in ((1,4),(2,2),(2,4),(3,3),(4,3),(4,4)):
    l=.01;c=1/4
    def acts(s):
        if s[0]==0: return [(0,s)]
        A=[(l,s)]
        for i in range(R):
            t=list(s); t[i]-=1; t=tuple(sorted(t)); A.append((c,(0,)*R if t[0]==0 else t))
        return A
    p={}
    for s in itertools.product(range(K+1),repeat=R):
        s=tuple(sorted(s))
        if s[0]==0: p[(0,)*R]=[1.]; continue
        q=np.array([1/l]+[d/c for d in s]); q[0]+=sum(K-d for d in s)/c*0   # cells already dug: digging them again shows nothing
        waste=sum(K-d for d in s)/c
        p[s]=(q,waste)
    # a wasted dig costs c and stays: model as an extra action
    def acts2(s): return acts(s)+([(c,s)] if s[0]>0 else [])
    P={}
    for s,v in p.items():
        if s[0]==0: P[s]=np.array([1.]); continue
        q=np.append(v[0],v[1]); P[s]=q/q.sum()
    report(f'rows R={R} K={K}',(K,)*R,acts2,P)
# separate rows with rising price and falling loss: play loses what is unsettled
for n in (1,2,3,4):
    rows=[(2,2.0**i,2.0**(-3*i)/4) for i in range(n)]
    def acts(s):
        A=[(sum(l for d,(K,c,l) in zip(s,rows) if d),s)]
        for i,(d,(K,c,l)) in enumerate(zip(s,rows)):
            if d: A.append((c,s[:i]+(d-1,)+s[i+1:]))
        return A
    report(f'separate rows n={n}',tuple(r[0] for r in rows),acts)

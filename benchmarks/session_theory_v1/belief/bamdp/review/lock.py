# Exact share rule on a "mine" problem; does it exceed 1+TSA?  Markov plans, S=2 (outside, mine), A=3, T=r+2, worlds = r fair bits, secret = parity.
# step0 from outside: action1 enters the mine (pay 0), others stay (pay c). steps 1..r: in the mine action1 digs (shows bit t, pay 0) others pay c*e; outside all pay c*e.
# last step: outside: 0 default pays 1-d, 1/2 bet on parity 0/1 pays 1 if right; in the mine all pay 1-d.
import itertools, numpy as np, sys
def run(r,c,e,d):
    T=r+2;J=1+T*2*3
    # reduce plans: what matters: enter?, dig set, last action outside. (0..r other choices only relabel which target is visited)
    W=list(itertools.product((0,1),repeat=r)); par=np.array([sum(w)%2 for w in W])
    reach_out_last=[('stay',b) for b in range(3)]; best=c+r*c*e+1
    def cost(pl,p):  # p: parity
        if pl[0]=='stay': last={0:1-d,1:float(p==0),2:float(p==1)}[pl[1]]; return best-(c+r*c*e+last)
        return best-((r-len(pl[1]))*c*e+1-d)
    digs=[('mine',frozenset(S)) for k in range(r+1) for S in itertools.combinations(range(r),k)]
    plans=reach_out_last+digs
    # targets with class of plans that visit them, reach 0/1 the same in all worlds
    tg=[lambda p:True]                                              # first state
    tg+= [lambda p:p[0]=='stay',lambda p:p[0]=='mine',lambda p:p[0]=='stay']   # step 0 outside
    tg+= [None]*3                                                   # step 0 mine: never visited, tie at infinity -> default plan
    for t in range(r):
        tg+=[lambda p:p[0]=='stay']*3+[lambda p,t=t:p[0]=='mine' and t not in p[1],lambda p,t=t:p[0]=='mine' and t in p[1],lambda p,t=t:p[0]=='mine' and t not in p[1]]
    tg+=[lambda p,b=b:p==('stay',b) for b in range(3)]+[lambda p:p[0]=='mine']*3
    assert len(tg)==J
    # beliefs: k known bits (parity fair) until all known or a bet shows it; then a loss-0 plan exists -> 0
    sel=[];C={p:.5*(cost(p,0)+cost(p,1)) for p in plans}
    for f in tg:
        sel.append(('stay',0) if f is None else min((p for p in plans if f(p)),key=lambda p:(C[p],str(p))))
    l=np.array([C[p] for p in sel]); q=1/l/np.sum(1/l); L=q@l
    memo={}
    def V(mask):
        if len(mask)==r: return 0.
        if mask in memo: return memo[mask]
        stay=0;tot=L
        for p,qq in zip(sel,q):
            if p[0]=='stay' and p[1]>0: continue            # bet shows the parity
            m=mask|(p[1] if p[0]=='mine' else frozenset())
            if m==mask: stay+=qq
            elif len(m)<r: tot+=qq*V(m)
        memo[mask]=tot/(1-stay); return memo[mask]
    v=V(frozenset()); o=C[('mine',frozenset(range(r)))]        # one full dig, then bets that never lose
    return T,J,v,o,v/o
for r in range(1,11):
    T,J,v,o,x=run(r,1e-6,1e-6,1e-13); print(f"r={r} T={T} 1+TSA={J} rule {v:.4g} one full dig {o:.4g} ratio {x:.2f}  ratio/(1+TSA) {x/J:.3f} bound {J*(1+2*T)}")

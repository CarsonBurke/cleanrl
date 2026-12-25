import random, itertools
random.seed(2)
# random deterministic-tree processes, binary outcomes, 2 actions; agents = random maps; forecasts with errors
def trial(marg):
    N=random.randint(1,4); e=random.random()*.5
    g={};p={}
    def G(H,i): return g.setdefault((H,i),random.random()*random.choice([0,1]))
    def Pr(H,i): return p.setdefault((H,i),random.random())
    pol=[{} for _ in range(3)]
    def act(s,H): return pol[s].setdefault(H,random.randrange(2))
    def V(s,H):
        if len(H)==N: return 0
        i=act(s,H);q=Pr(H,i); return G(H,i)+q*V(s,H+((i,1),))+(1-q)*V(s,H+((i,0),))
    fe={}
    def f(s,H): return fe.setdefault((s,H),max(0,V(s,H)+random.uniform(-e,e)))
    def rule(H,cur):
        if len(H)==N: return 0,0
        b=min(range(3),key=lambda s:f(s,H)); sw=0
        if cur is None: cur=b
        elif b!=cur and f(b,H)+marg*e<=f(cur,H): cur=b; sw=1
        i=act(cur,H);q=Pr(H,i);a=rule(H+((i,1),),cur);c=rule(H+((i,0),),cur)
        return G(H,i)+q*a[0]+(1-q)*c[0], sw+q*a[1]+(1-q)*c[1]
    L,sw=rule((),None); best=min(V(s,()) for s in range(3))
    return L-best,2*e+max(0,2-marg)*e*sw,e
for marg in (0,1,2):
    r=[trial(marg) for _ in range(20000)]
    assert all(a<=b+1e-9 for a,b,_ in r); print('margin',marg,'e: max excess/e',max(a/e for a,b,e in r if e>.01))

"""Exact run of the target rule on saved two-step worlds, three ways to treat a target whose least expected quotient is infinite: worst plan, cheapest plan, left out of the draw.

Beliefs are Fractions, values have 60 digits. The worlds in ratio_exact_worlds/ were searched to be bad for "worst plan", each at its own N, so the other two are favoured. Script and worlds come from a review of
BamdpTarget.lean; the third way was added. MEM is 1 for plans with memory, the digit after _m in the file name.

usage: ratio_exact.py WORLD.txt MEM [N]
"""
import sys,re,itertools
from fractions import Fraction as F
from decimal import Decimal as D,getcontext
getcontext().prec=60
def dec(f): return D(f.numerator)/D(f.denominator)
L=open(sys.argv[1]).read().split('\n');mem=int(sys.argv[2])
N=int(re.search(r'N=(\d+)',L[0]).group(1)) if len(sys.argv)<4 else int(sys.argv[3])
nums=lambda s:[F(x) for x in s.split()]
K=int(re.search(r'K=(\d+)',L[1]).group(1));mu=nums(L[1].split('mu')[1].split('rho')[0]);rho=nums(L[1].split('rho')[1]);S=sum(mu);mu=[m/S for m in mu]
p0,r0,p1,r1={},{},{},{}
for l in L[2:]:
    m=re.match(r' step(\d) x(\d) a(\d) pay(.*)',l)
    if not m: continue
    t,x,a=map(int,m.groups()[:3]);q=m.group(4).split('|');pay=nums(q[0]);ps=[nums(z.split(' ',1)[1]) for z in q[1:]];ps=[[v/sum(z) for v in z] for z in ps]
    if t==0:p0[x,a]=ps;r0[x,a]=pay
    else:p1[x,a]=ps;r1[x,a]=pay
xs=[x for x in (0,1) if any((r if x else 1-r)>0 for r in rho)]
if mem:
    one=[(a,)+c for a in (0,1) for c in itertools.product((0,1),repeat=4)]
    plans=[dict(zip(xs,c)) for c in itertools.product(one,repeat=len(xs))]
else: plans=[{x:(b[x],b[2],b[2],b[3],b[3]) for x in xs} for b in itertools.product((0,1),repeat=4) ]
T=[None]+[(t,x,a) for t in (0,1) for x in (0,1) for a in (0,1)]
E=[];
for p in plans:
    row=[]
    for k in range(K):
        out=[]
        for x in xs:
            a=p[x][0]
            for y in range(4):
                q=(rho[k] if x else 1-rho[k])*p0[x,a][k][y]
                if q:
                    z=y//2;b=p[x][1+y]
                    for r in (0,1):
                        w=q*p1[z,b][k][r]
                        if w: out.append((w,(x,a,y,z,b,r),r0[x,a][y]+r1[z,b][r],(None,(0,x,a),(1,z,b))))
        row.append(out)
    E.append(row)
n=len(plans);ret=[[sum(w*c for w,_,c,_ in E[s][k]) for k in range(K)] for s in range(n)];bst=[max(ret[s][k] for s in range(n)) for k in range(K)]
cost=[[bst[k]-ret[s][k] for k in range(K)] for s in range(n)]
reach=[[{t:sum(w for w,_,_,v in E[s][k] if t in v) for t in T} for k in range(K)] for s in range(n)]
for worst in (True,False,None):
    ix={};nodes=[];R=[];O=[]
    def nid(b):
        s=sum(b);b=tuple(v/s for v in b)
        if b not in ix: ix[b]=len(nodes);nodes.append(b)
        return ix[b]
    root=nid(mu);i=0
    def kids(b,s):
        d={}
        for k in range(K):
            if b[k]:
                for w,o,_,_ in E[s][k]: d.setdefault(o,[F(0)]*K)[k]+=b[k]*w
        v={}
        for z in d.values(): j=nid(z);v[j]=v.get(j,0)+sum(z)
        return v
    while i<len(nodes):
        if len(nodes)>400: print("too many beliefs");sys.exit()
        b=nodes[i];sup=[k for k in range(K) if b[k]];ec=[sum(b[k]*cost[s][k] for k in sup) for s in range(n)];sel=[]
        for t in T:
            best=None
            for s in range(n):
                v=F(0)
                for k in sup:
                    if cost[s][k]:
                        if not reach[s][k][t]: v=None;break
                        v+=b[k]*cost[s][k]/reach[s][k][t]
                if v is not None and (best is None or v<best[0]): best=(v,s)
            sel.append(best[1] if best else None if worst is None else (max if worst else min)(range(n),key=lambda s:ec[s]))
        sel=[s for s in sel if s is not None]
        l=[ec[s] for s in sel];z=[j for j in range(len(sel)) if l[j]==0]
        q=[F(j==z[0]) for j in range(len(sel))] if z else [1/x/sum(1/y for y in l) for x in l]
        tr={}
        for j in range(len(sel)):
            if q[j]:
                for a,m in kids(b,sel[j]).items(): tr[a]=tr.get(a,0)+q[j]*m
        R.append((dec(sum(x*y for x,y in zip(q,l))),[(a,dec(m)) for a,m in tr.items()]))
        g={}
        for s in range(n):
            kd=kids(b,s);key=tuple(sorted(kd.items()))
            if key not in g or ec[s]<g[key]: g[key]=ec[s]
        O.append([(dec(c),[(a,dec(m)) for a,m in key]) for key,c in g.items()]);i+=1
    B=len(nodes);v=[D(0)]*B;w=[D(0)]*B
    for _ in range(N):
        v=[c+sum(m*v[a] for a,m in t) for c,t in R];w=[min(c+sum(m*w[a] for a,m in t) for c,t in o) for o in O]
    print(f"{sys.argv[1]} N={N} beliefs {B} {'dropped' if worst is None else 'worst' if worst else 'cheapest'} plan at ties of infinity: rule {float(v[root]):.6g} optimum {float(w[root]):.6g} ratio {float(v[root]/w[root]):.4f}")

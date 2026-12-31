"""Reads RES lines on stdin. Best = lowest found by anything, keeping nothing included. Share of the possible gain missed."""
import sys,json,numpy as np
d=[x for l in sys.stdin if l.startswith("RES") for x in json.loads(l[4:])]
U=0
g=lambda x,k:np.array([v if (s<1e-3 and v>=0) else 1e12 for v,s in x[k]]); K=("belief","empty","random","rich","net")
best=np.array([min([x["nothing"],x["precision_only"]]+[v for k in K for v in g(x,k)]) for x in d]); gain=np.array([x["nothing"] for x in d])-best
print(len(d),"cases,",(gain<1e-6).sum(),"where no memory pays; best in shares of 'nothing':",np.round(np.quantile(1-gain/np.array([x['nothing'] for x in d]),[0,.5,1]),3))
def row(n,z,fail=0): z=np.array(z); print(f"  {n:26s} median {np.median(z):.1e}  worst {z.max():.3f}  missed >1%: {(z>.01).sum()}/{len(z)}  not at rest {fail}")
ok=[i for i in range(len(d)) if gain[i]>1e-6]
row("precision price alone",[(d[i]["precision_only"]-best[i])/gain[i] for i in ok])
for k,n in zip(K,("precision, then bits","empty start","random start","rich start","net, small to large starts")):
    z=[(v-best[i])/gain[i] for i in ok for v in g(d[i],k)]; row(n,[v for v in z if v<1e6],sum(v>=1e6 for v in z))
row("net, best of its starts",[(g(d[i],"net").min()-best[i])/gain[i] for i in ok])
for i in ok:
    for k in K:
        for v in g(d[i],k):
            if .01<(v-best[i])/gain[i]<1e6: print("   missed:",k,"stream",d[i]["k"],"price",d[i]["nu"],f"{v:.4f} against {best[i]:.4f} (nothing {d[i]['nothing']:.4f})")

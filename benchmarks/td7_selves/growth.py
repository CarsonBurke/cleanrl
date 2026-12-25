# How fast does rolling's lived steady pay grow, per 1000 life steps? bare and mixed +pitch stretches entered already rolling or >150 steps long
import json,glob,numpy as np
for run,lo,hi in (("practice_value_v3_full",200,340),("practice_value_v3",170,310),("practice_value_v5",240,400)):
    S=[json.loads(l) for l in open(glob.glob(f"runs/*{run}__1__*/stretches.jsonl")[0])]; prev=None; X=[]
    for r in S:
        rol=lambda q:q["change"][1]*.646/q["steps"]*1e3>40
        if prev and rol(prev) and rol(r) and r["steps"]>=20 and lo*1e3<r["step"]<=hi*1e3 and r["ray"]!=-1 and r["coord"]==1: X.append((r["step"]/1e3,r["pay"]/r["steps"],r["steps"]))
        prev=r
    X=np.array(X)
    if len(X)<20: print(run,"n",len(X)); continue
    w=X[:,2]; f=np.polyfit(X[:,0],X[:,1],1,w=w**.5); rng=np.random.default_rng(0); bs=[np.polyfit(X[i,0],X[i,1],1,w=w[i]**.5)[0] for i in (rng.integers(0,len(X),len(X)) for _ in range(500))]
    print(run,"n",len(X),"pay/step rises",round(f[0]*10,2),"per 10k steps, 95%",np.round(np.percentile(bs,[2.5,97.5])*10,2),"from",round(np.polyval(f,lo),1),"to",round(np.polyval(f,hi),1))

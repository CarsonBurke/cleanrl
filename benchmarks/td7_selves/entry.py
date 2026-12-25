"""How paid stretches of v3_full began (from rest, not rolling, rolling) and whether they then rolled. Reads logs only. usage: python entry.py"""
import json,glob,numpy as np
d=glob.glob("runs/*practice_value_v3_full__1__*")[0]
S=[json.loads(l) for l in open(d+"/stretches.jsonl")]; P=[json.loads(l) for l in open(d+"/plan.jsonl")]
T=lambda r:r["change"][1]*4.06/6.283/r["steps"]*1e3   # turns per 1000 steps
# entry of a pay stretch: rest (episode start) / the previous stretch rolled / the previous stretch did not
prev=None; rows=[]
for r in S:
    start=r["step"]-r["steps"]; rest=start%1000==0
    rows.append((r,"rest" if rest else ("rolling" if prev and T(prev)>60 and prev["steps"]>=20 else "not")));prev=r
print("pay-self stretches >=30 steps by how they were entered: share that rolled (>60 turns/1000), pay/1000 if rolled / if not (n)")
for lo in range(180,440,20):
    o=[]
    for k in ("rest","not","rolling"):
        R=[r for r,e in rows if lo*1e3<r["step"]<=(lo+20)*1e3 and r["ray"]==-1 and r["steps"]>=30 and e==k]; a=[r for r in R if T(r)>60]; b=[r for r in R if T(r)<=60]
        f=lambda q:1e3*sum(r["pay"] for r in q)/max(1,sum(r["steps"] for r in q))
        o.append(f"{k:7s} {len(a):2d}/{len(R):2d} {f(a):6.0f}/{f(b):6.0f}")
    print(lo," | ".join(o))
print("bare +1 stretches: turns/1000 by position in stretch length and entry; pay/1000")
for lo in range(160,340,20):
    o=[]
    for k in ("rest","not","rolling"):
        R=[r for r,e in rows if lo*1e3<r["step"]<=(lo+20)*1e3 and r["ray"]==1 and e==k]; n=sum(r["steps"] for r in R)
        o.append(f"{k:7s} n{n:5d} {sum(T(r)*r['steps'] for r in R)/max(1,n):6.0f} t {1e3*sum(r['pay'] for r in R)/max(1,n):6.0f} p")
    print(lo," | ".join(o))

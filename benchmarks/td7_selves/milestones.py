"""Milestones of every practice run, from its logs alone. All in thousands of steps; pitch is read here only because it is the coordinate that took off.
sustained  first plan that puts the want's lasting change above 30 random ranges for good (10 plans in a row)
kept       its mean share of practice over the next 150k steps, and the longest spell below 0.2
even       its stretches entered already turning first earn as much per step as pay stretches do (20k windows, two in a row)
adopted    half of the pay self's own stretches of >= 60 steps turn over (> 40 turns per 1000 steps), two windows in a row
usage: python milestones.py"""
import json,glob,numpy as np
TURNS=.646  # turns per random range of pitch
def two(x,v):
    for i in range(len(v)-1):
        if v[i] and v[i+1]: return x[i]
    return None
out=[]
for d in sorted(glob.glob("runs/HalfCheetah-v4__td7_practice_value_*__1__*")):
    name=d.split("practice_value_")[1].split("__1__")[0]
    try: P=[json.loads(l) for l in open(d+"/plan.jsonl")]; S=[json.loads(l) for l in open(d+"/stretches.jsonl")]
    except FileNotFoundError: continue
    if not P or "level" not in P[0]: print(name,"no levels logged"); continue
    st=np.array([p["step"] for p in P])/1e3; end=st[-1]; best=None
    for k in (1,18):
        up=np.array([p["level"][k] for p in P])>30; c=np.convolve(up,np.ones(10),"valid")==10
        if c.any() and (best is None or st[np.argmax(c)]<best[1]): best=(k,st[np.argmax(c)])
    if best is None: print(name,"to",round(end),"k: pitch never sustained"); continue
    k,t0=best; sh=np.array([p["share"][k] for p in P]); m=(st>=t0)&(st<t0+150); run=long=0
    for x in sh[m]<.2: run=run+1 if x else 0; long=max(long,run)
    W=np.arange(0,end-19,10); even=[]; ad=[]; roll=lambda r:abs(r["change"][1])*TURNS/r["steps"]*1e3>40
    for w in W:
        sel=[(p,r) for p,r in zip(S,S[1:]) if w<=r["step"]/1e3<w+20 and r["steps"]>=20]
        pay=[r for _,r in sel if r["ray"]==-1 and r["steps"]>=60]; run_=[r for r in pay if not roll(r)]; own=[r for p,r in sel if r["ray"]!=-1 and r["coord"]==1 and roll(p) and roll(r)]
        rate=lambda R:sum(r["pay"] for r in R)/max(sum(r["steps"] for r in R),1)
        even.append(len(own)>=5 and len(run_)>=1 and rate(own)>rate(run_)); ad.append(len(pay)>=8 and np.mean([roll(r) for r in pay])>.5)
    e,a=two(W,even),two(W,ad); f=lambda x:"  -  " if x is None else f"{x+10:5.0f}"
    out.append((name,t0,sh[m].mean(),long,e,a,end)); print(f"{name:14s} to {end:5.0f}k | sustained {t0:4.0f} | kept {sh[m].mean():.2f}, below .2 for {long:3d}k | even {f(e)} | adopted {f(a)}")
t=np.array([r[1] for r in out if r[0] in("v3","v3_full","v4","v5")]); sd=np.log(t).std(ddof=1); print("time to sustained, 4 runs whose rules agree up to there:",t.round(),"sd of ln",round(sd,2)); print("factor detectable at 80% power, 5% two-sided, n runs per side:",{n:round(float(np.exp(2.8*sd*(2/n)**.5)),1) for n in (1,2,4,8)},"(normal formula; small-n t would be wider)")

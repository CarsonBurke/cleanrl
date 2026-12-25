"""What does the pay of the sustained want follow between 'sustained' and 'level with the pay self': time, or its own practice? Logs only.
Per 10k steps: pay per step of the want's own stretches that were entered already turning, own practice so far, and how that practice was split.
usage: python wait_for_pay.py"""
import json,glob,numpy as np
TURNS=.646; roll=lambda r:abs(r["change"][1])*TURNS/r["steps"]*1e3>40
def life(run):
    d=glob.glob(f"runs/HalfCheetah-v4__td7_practice_value_{run}__1__*")[0]; return [json.loads(l) for l in open(d+"/stretches.jsonl")],[json.loads(l) for l in open(d+"/selves.jsonl")]
if __name__=="__main__":
    for run,t0,t1 in (("v3",169,309),("v3_full",127,300),("v5",256,380),("v4",74,1000),("v1_pitchenc",216,1000)):
        S,V=life(run); print(f"\n{run}: sweep pay of +pitch at 45 / 90 degrees against the pay self:"," ".join(f"{r['step']//1000}k {r['pay'][r['names'].index('+1@45')]:.0f}/{r['pay'][r['names'].index('+1@90')]:.0f}/{r['pay'][0]:.0f}" for r in V))
        w=20 if t1<500 else 100; rows=[]
        for lo in range(t0-t0%10,t1,w):
            b=[(p,r) for p,r in zip(S,S[1:]) if lo<=r["step"]/1e3<lo+w]; own=[r for _,r in b if r["ray"]!=-1 and r["coord"]==1 and r["want"][1]>0]
            tr=[r for p,r in b if r in own and roll(p) and r["steps"]>=20]; bare=[r for r in tr if r["ray"] is not None]; mix=[r for r in tr if r["ray"] is None]
            f=lambda R:sum(r["pay"] for r in R)/max(sum(r["steps"] for r in R),1); st=lambda R:sum(r["steps"] for r in R)/1e3; ch=lambda R:sum(r["change"][1] for r in R)*TURNS/max(st(R),1e-9)
            rows.append((lo+w/2,st([r for r in S if r["ray"]!=-1 and r["coord"]==1 and r["want"][1]>0 and r["step"]/1e3<lo+w/2]),f(tr),len(tr)))
            print(f"  {lo:4d}k own practice {st(own):5.1f}k of {w} (bare {st([r for r in own if r['ray'] is not None]):4.1f}k) | entered turning: bare {f(bare):6.1f}/step {ch(bare):4.0f} turns/1000 n{len(bare):3d}, mixed {f(mix):6.1f}/step {ch(mix):4.0f} turns/1000 n{len(mix):3d}")
        r=np.array([x for x in rows if x[3]>=5])
        if len(r)>2: print("  mean rise of pay per step: per 10k life steps %.2f, per 10k own practice steps %.2f"%(10*(r[-1,2]-r[0,2])/(r[-1,0]-r[0,0]),10*(r[-1,2]-r[0,2])/(r[-1,1]-r[0,1])))

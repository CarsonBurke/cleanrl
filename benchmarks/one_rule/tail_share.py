import sys; sys.path.insert(0,".")
import json,glob,numpy as np
from benchmarks.one_rule.price_replay import MARKS,name
from cleanrl.td7.one_rule.price import Price, V11Belief
def mk(P,seed,D):
    b=V11Belief(17,seed,D); b.reach=np.ones(17); b.free=np.array(P[0]["free"]); b.pay_reach=next(p["pay"]/p["reached"] for p in P if p["reached"]>1.01); return b
agree=[];small=[]
for life in ("v5","v11"):
    d=glob.glob(f"runs/HalfCheetah-v4__td7_practice_value_{life}__1__*")[0]
    P,S=([json.loads(l) for l in open(f"{d}/{f}.jsonl")] for f in ("plan","stretches")); S=[s for s in S if s["ray"] is not None]
    for T in np.linspace(35,MARKS[life][0],7):
        out=[]
        for D in (2048,16384):
            r=[]
            for seed in (1,2):
                b=mk(P,seed,D)
                for s in S:
                    if s["step"]<=T*1000: b.record(s["ray"],s["steps"],np.array(s["change"]),s["pay"])
                r.append(Price(b,seed).index(1000-T))
            out.append(r)
        agree.append(out[1][0].argmax()==out[1][1].argmax()); small.append(out[0][0].argmax()==out[0][1].argmax())
        k=int(out[1][0].argmax()); n=np.array([0,1000-T]); f=b.courses(np.array([0,30,100,300,1000-T]))[k][0]; over=np.sort(np.maximum(f.mean(0)-out[1][1][34],0))[::-1]; c=np.cumsum(over)/over.sum()
        print(life,int(T),"first",[name(int(x.argmax())) for r in out for x in r],"index %.3g %.3g | pay self %.3g, lived %.0f"%(out[1][0].max(),out[1][1].max(),out[1][0][34],b.pay_level()),"| half of what the first promises over the pay self comes from %.2f%% of draws; median draw at end of life %.0f"%(100*(np.searchsorted(c,.5)+1)/len(c),np.median(f[-1])))
print("agree 2048:",np.mean(small),"16384:",np.mean(agree))

"""Replay of the target rule on recorded lives. Targets are the 34 wants, behaviours their angles to pay. For each want: the angle with least
loss / progress; wants drawn in proportion to 1 / loss of that angle. loss = D + pay self - self. Pays are simulated (want_grid.py), so this is
the rule with a perfect critic, at each 100k checkpoint. Progress = net change in random ranges, capped at one ('reached') or not ('ranges').
D: 0 | what the pay self gained since half its age | best self at any angle minus the pay self | hindsight, the run's best sound pay minus now | endless.
'open' weighs each want by the chance that it is free at all (belief at that time), the only thing here the pays do not say.
usage: python ratio_rule.py"""
import sys,glob,json,numpy as np
sys.path.insert(0,"."); P=np.load("benchmarks/td7_selves/want_grid.npz")
a=np.fromfile("runs/HalfCheetah-v4__td7_stream_v1_plain__1__1798175205/stream.f32",np.float32).reshape(-1,44).astype(float)[:25000].reshape(25,1000,44); s=a[...,24:42]
raw=np.concatenate([s[...,:1],np.unwrap(np.arctan2(s[...,1],s[...,2]),axis=1)[...,None],s[...,3:]],-1); reach=(raw.max(1)-raw.min(1)).max(0); print("pitch range",reach[1].round(2),"rad (trainer: 4.06)")
ANG=[15,30,45,60,75,90]; rows=[]
for run in ("v1","v3","v3_full","v4","v5","v7"):
    d=glob.glob(f"runs/HalfCheetah-v4__td7_practice_value_{run}__1__*")[0]; plans=[json.loads(l) for l in open(d+"/plan.jsonl")]; ks=sorted(int(k.split(":")[1]) for k in P if k.startswith(run+":") and k.endswith("pay"))
    Y={k:P[f"{run}:{k}:pay"][:,0].mean() for k in ks}; best=max(Y.values())
    lived=[json.loads(l) for l in open(d+"/plan.jsonl")]
    for k in ks:
        pay=P[f"{run}:{k}:pay"].copy(); ch=P[f"{run}:{k}:change"]; ok=~P[f"{run}:{k}:broke"]; m=lambda x:np.where(ok.any(0),(x*ok).sum(0)/np.maximum(ok.sum(0),1),np.nan)
        pw=m(pay)[1:].reshape(34,6); sg=np.r_[np.ones(17),-np.ones(17)]; c=np.stack([m(ch[:,:,i%17])[1:].reshape(34,6)[i]*sg[i]/reach[i%17] for i in range(34)]); pw=np.where(np.isnan(pw),-1e9,pw); c=np.nan_to_num(c)
        near=min(plans,key=lambda p:abs(p["step"]-k)); half=min(plans,key=lambda p:abs(p["step"]-k/2)) ; f=np.array(near.get("free",near["sustained"])); live=np.array(near["share"])[1]
        after=np.mean([p["share"][1] for p in plans if k<=p["step"]<k+100000])
        for name,D in (("0",0.),("doubling",max(Y[k]-half["pay"],0)),("best self",max(pw.max()-Y[k],0)),("hindsight",best-Y[k]),("endless",1e7)):
            for prog in ("reached","ranges"):
                loss=np.maximum(D+Y[k]-pw,1.); g=np.maximum(c,1e-3); g=np.minimum(g,1) if prog=="reached" else g; j=(loss/g).argmin(1); L=loss[np.arange(34),j]
                for op in (0,1):
                    w=(f if op else 1)/L; w=w/w.sum(); rows.append((run,k//1000,name,prog,op,w[1],np.exp(-(w*np.log(w+1e-12)).sum()),ANG[j[1]],D,live,after,int(w.argmax()),w.max()))
R=np.array(rows,dtype=object); nm=lambda i:("+" if i<17 else "-")+str(i%17)
for prog in ("reached","ranges"):
    for op in (0,1):
        print(f"\nprogress {prog}, {'weighed by chance of being free' if op else 'as the theorem states it'}: +pitch share (angle) leader share, by D")
        for run,k in dict.fromkeys((r[0],r[1]) for r in rows):
            q=[r for r in rows if r[:2]==(run,k) and r[3]==prog and r[4]==op]; print(f"{run:8s}{k:4d}k lived {q[0][9]:.2f}, next 100k {q[0][10]:.2f} | "+" | ".join(f"{r[2]} D={r[8]:.0f}: {r[5]:.2f} ({r[7]}) top {nm(r[11])} {r[12]:.2f} eff {r[6]:.0f}" for r in q))

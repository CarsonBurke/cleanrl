"""Replay a run's real stretches through another belief. args: trainer, run, steps(k)..."""
import importlib.util, sys, json, glob, numpy as np
sys.path.insert(0, "."); sp=importlib.util.spec_from_file_location("t", sys.argv[1]); T=importlib.util.module_from_spec(sp); sys.modules["t"]=T; sp.loader.exec_module(T)
a=np.fromfile("runs/HalfCheetah-v4__td7_stream_v1_plain__1__1798175205/stream.f32",np.float32).reshape(-1,44).astype(float)[:26000].reshape(26,1000,44)
st=a[...,24:42]; raw=np.concatenate([st[...,:1],np.unwrap(np.arctan2(st[...,1],st[...,2]),axis=1)[...,None],st[...,3:]],-1)
b=T.PracticeBelief(17,1)
for e in range(26):
    for t in range(1000): b.random_step(raw[e,t],a[e,t,42])
    b.random_episode_end()
print("free",np.round(b.free[:17],2)); nm=lambda k:("+" if k<17 else "-")+str(k%17)
R=[json.loads(l) for l in open(glob.glob(f"runs/*{sys.argv[2]}__1__*/stretches.jsonl")[0])]; i=0
for at in map(int,sys.argv[3:]):
    while i<len(R) and R[i]["step"]<=at*1000:
        r=R[i]; i+=1
        if r["ray"] is not None: b.record(r["ray"],r["steps"],np.array(r["change"])*b.reach,r["pay"])
    s,w=b.plan(1000000-at*1000); o=np.argsort(-s)[:4]
    f=lambda k:f"{nm(k)} {s[k]:.2f} P{w['sustained'][k]:.2f} n{w['own'][k]:.1f} lev{w['level'][k]:.0f} pay{w['yields'][k]:.0f} V{w['value'][k]/1e6:.2f}M"
    print(at,"Y",round(w["pay"]),"fresh",round(w["fresh"]/1e6,2),"|"," | ".join(map(f,o)),"|| pitch",f(1))

import sys, pickle, glob, json, numpy as np, os, torch
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator as EA
os.chdir(sys.argv[1]); N = pickle.load(open("n.pkl","rb"))
def sc(d):
    e = EA(d, size_guidance={"scalars":0}); e.Reload(); return {t:[(x.step,x.value) for x in e.Scalars(t)] for t in e.Tags()["scalars"]}
def lines(f): return [json.loads(l) for l in open(f)] if os.path.exists(f) else None
for k in range(len(N)):
    O = pickle.load(open(f"o{k}.pkl","rb")); n = N[k]; print("== arm", k, "events", len(O), len(n), "lived", sum(len(e[1]) for e in O if e[0]=="rows"), sum(len(e[1]) for e in n if e[0]=="rows"), "broken eps", sum(e[1][-1,-1]==0 for e in O if e[0]=="rows"))
    for i,(a,b) in enumerate(zip(O,n)):
        if a[0]!=b[0] or not np.array_equal(a[1],b[1]):
            print("  first diff at event",i,a[0],b[0], np.shape(a[1]),np.shape(b[1]), np.abs(np.asarray(a[1],float)-np.asarray(b[1],float)).max() if np.shape(a[1])==np.shape(b[1]) else ""); 
            if np.shape(a[1])==np.shape(b[1]) and a[0]=="rows": r=np.argwhere(a[1]!=b[1]); print("   rows,cols",r[:5].tolist(),len(r))
            break
    else: print("  events equal over", min(len(O),len(n)))
    o,w = glob.glob(f"runs/*__o{k}__*")[0], glob.glob(f"runs/*__n_{k}_*")[0]; A,B = sc(o),sc(w)
    print("  tags only old", sorted(set(A)-set(B)), "only new", sorted(set(B)-set(A)))
    for t in sorted(set(A)&set(B)):
        if t.startswith("time/") or t in ("charts/SPS","rule/seconds"): continue
        if A[t]!=B[t] and not (len(A[t])==len(B[t]) and np.allclose(A[t],B[t],equal_nan=True,rtol=1e-6,atol=1e-6)): 
            i = next((i for i,(x,y) in enumerate(zip(A[t],B[t])) if x!=y), min(len(A[t]),len(B[t]))); print("  DIFF",t,len(A[t]),len(B[t]),"at",i,A[t][i:i+2],B[t][i:i+2])
    for f in ("stretches.jsonl","plan.jsonl","selves.jsonl","episodes.jsonl","decisions.jsonl"):
        x,y = lines(f"{o}/{f}"),lines(f"{w}/{f}")
        if x is None: continue  # v11 and the control have no such file
        for r in (x+y)*(f=="decisions.jsonl"): r.pop("seconds",None)
        if f=="decisions.jsonl": print("  choices",len(x)-1,"skills",len({r["skill"] for r in x[1:]}),"by a saved state",sum(r["again"] is not None for r in x[1:]),"broken and told",sum(r["broke"] and r["skill"] is not None for r in lines(f"{o}/episodes.jsonl")))
        if x!=y:
            i = next((i for i,(p,q) in enumerate(zip(x or [],y or [])) if p!=q), None); print("  DIFF",f,len(x or []),len(y or []),"first",i, (str(x[i])[:300],str(y[i])[:300]) if i is not None else ("tail", str((x or [])[len(y or []):])[:300]))
    fo={os.path.basename(p) for p in glob.glob(o+"/*model")}; fn={os.path.basename(p) for p in glob.glob(w+"/*model")}; print("  models only old",sorted(fo-fn),"only new",sorted(fn-fo))
    for p in sorted(fo&fn)+[("o%d.cleanrl_model"%k, [q for q in fn if q[1]=="_"][0])]:
        p,q = (p,p) if isinstance(p,str) else p
        x,y=(torch.load(f"{d}/{r}",weights_only=False) for d,r in ((o,p),(w,q)))
        if any(not torch.equal(x[net][n],y[net][n].cpu()) for net in ("actor","fixed_encoder") for n in set(x[net])&set(y[net])) or len(set(x["actor"])&set(y["actor"]))<11 or not torch.equal(x["change_scale"],y["change_scale"]) or not np.array_equal(x["want"],y["want"]) or x["positions"]!=y["positions"]: print("  MODEL DIFF",p,q,x["actor"]["v"],y["actor"]["v"],x["change_scale"],y["change_scale"])
    print("  models compared", len(fo&fn)+1)

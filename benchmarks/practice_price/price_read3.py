import json,sys,numpy as np
R=json.load(open("/var/tmp/infogain/check/price2.json")); LIVES=("v1","v3","v3_full","v4","v5","v7","v8"); V=list(dict.fromkeys(k.split("|")[2] for k in R if k.startswith("time")))
nm=lambda i:"pay" if i==34 else ("+" if i<17 else "-")+str(i%17)
PH={}
for r in LIVES:
    L=R[f"time|{r}|main"]; s=next((i for i,l in enumerate(L) if l["pitch_change"]>=40 and l["own"][1]>=2),None); e=next((i for i,l in enumerate(L) if s is not None and i>=s and l["pitch_pay"]>=l["pay"]),None); PH[r]=(s,e)
    print(r,"sustained",L[s]["t"] if s is not None else None,"| level",L[e]["t"] if e is not None else None,"| own at those",[round(L[i]["own"][1],1) for i in (s,e) if i is not None])
print("\n1. +pitch best priced among the wants, share of times: before sustained / until level / after  (lived share) ; pay self above all wants, whole life")
for v in V:
    o=[]
    for r in LIVES:
        L=R[f"time|{r}|{v}"]; s,e=PH[r]; n=len(L); s=n if s is None else s; e=n if e is None else e; f=lambda q:"-" if not q else "%.2f"%np.mean([np.argmax(l["index"][:34])==1 for l in q]); o.append(f"{r} {f(L[:s])}/{f(L[s:e])}/{f(L[e:])} [{np.mean([l['index'][34]>=max(l['index'][:34]) for l in L]):.2f}]")
    print(f"{v:14s}"," | ".join(o))
g=lambda q:"-" if not q else "%.2f"%np.mean([l["lived"] for l in q]); print(f"{'lived':14s}"," | ".join(f"{r} {g(R[f'time|{r}|main'][:PH[r][0]])}/{g(R[f'time|{r}|main'][PH[r][0] if PH[r][0] is not None else 99:PH[r][1]])}/{g(R[f'time|{r}|main'][PH[r][1] if PH[r][1] is not None else 99:])}" for r in LIVES))
print("\ndrift of the fitted chance that a want is live, main:",{r:[round(l["q"],2) for l in R[f"time|{r}|main"][::8]] for r in LIVES}); print("kappa steps",{r:[round(1000*l["kappa"]) for l in R[f"time|{r}|main"][::10]] for r in LIVES})
print("\nwinners when it is not +pitch (main): own practice of the winner, median; share with < 2 practices")
for v in ("main","sizes learned"):
    w=[(int(np.argmax(l["index"][:34])),l) for r in LIVES for l in R[f"time|{r}|{v}"]]; o=[l["own"][k] for k,l in w if k!=1]; print(v,"%.1f"%np.median(o),"%.2f"%np.mean(np.array(o)<2),"n",len(o))
print("\n3b. rule on its own clock: practices taken before a record ended; share pitch; wants touched")
for k,o in R.items():
    if k.startswith("own"):
        p=np.array(o["picks"]); c=np.bincount(p,minlength=35) if len(p) else np.zeros(35,int); top=np.argsort(-c)[:5]; n=len(p); print(f"{k:30s} {o['stop']:22s} total {n:3d} | +pitch {c[1]:2d} -pitch {c[18]:2d} pay {c[34]:3d} others {n-c[1]-c[18]-c[34]:3d} | top",", ".join(f"{nm(i)} {c[i]}" for i in top),"| ended on",nm(o["end"][0]) if o["end"][0]>=0 else "-")
print("\n2. calibration. PIT: share of outcomes inside the central 50% / 90%, below the 5% / above the 95% point; log score against the same model without growth; median abs error of forecast vs last-practice level")
for v in ("main","sizes learned","no onset"):
    for name,sel in (("all wants",lambda k:True),("+pitch",lambda k:k==1),("the other 33",lambda k:k!=1)):
        for d in (1,3,10):
            D=[(r,x) for r in LIVES if r!="v3" for x in R[f"cal|{r}|{v}"] if x[2]==d and sel(x[1])]
            if not D: continue
            X=np.array([x for _,x in D],float); u=X[:,6]; gain=X[:,8]-X[:,13]; lives=[r for r,_ in D]; per=[gain[[a==r for a in lives]].mean() for r in dict.fromkeys(lives)]
            print(f"{v:14s}{name:13s} next {d:2d}: n {len(X):4d} wants {len({(r,x[1]) for r,x in D}):3d} | 50% {np.mean(abs(u-.5)<.25):.2f} 90% {np.mean(abs(u-.5)<.45):.2f} low {np.mean(u<.05):.2f} high {np.mean(u>.95):.2f} | no growth: 50% {np.mean(abs(X[:,11]-.5)<.25):.2f} 90% {np.mean(abs(X[:,11]-.5)<.45):.2f} high {np.mean(X[:,11]>.95):.2f} | log score gain {gain.mean():+.2f} lives {np.round(per,2)} | abs err {np.median(abs(X[:,4]-X[:,7])):.2f} last {np.median(abs(X[:,4]-X[:,5])):.2f} | actual rise mean {np.mean(X[:,4]-X[:,5]):+.2f}, forecast {np.mean(X[:,7]-X[:,5]):+.2f}, forecast sd {np.median(X[:,10]):.1f}")

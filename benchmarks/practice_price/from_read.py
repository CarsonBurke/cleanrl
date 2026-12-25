import json,numpy as np
R=json.load(open("/var/tmp/infogain/check/from.json"))
for k,o in R.items():
    w,r,v,t=k.split("|"); p=np.array(o["picks"]); c=np.bincount(p,minlength=35); L=np.array(o["level"]); cp=np.cumsum(p==1); hit=lambda m:(int(np.argmax(cp>=m))+1 if cp[-1]>=m else None); cw=p<34; oth=(p<34)&(p!=1)
    last=np.flatnonzero(oth); q=c[:34].copy(); q[1]=0; tr=q[q>0]
    print(f"{w:6s}{r:8s}{v:14s}t={t} life left {len(p)} | +pitch {c[1]:3d} (had {o['own'][1]:.1f}; 10 more after {hit(10)}, 40 after {hit(40)}) | pay {c[34]:3d} | dead wants {oth.sum():3d} = {oth.mean():.2f} of the rest; first 100: {oth[:100].mean():.2f}, last at {last[-1]+1 if len(last) else 0} | tried {len(tr)}, median {np.median(tr) if len(tr) else 0:.0f}, most {tr.max() if len(tr) else 0} (level {L[np.argmax(q)]:.1f}) | pay level {L[34]:.1f} pitch end {o['top']:.1f}")

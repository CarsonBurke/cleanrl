"""Rank of +pitch in the lives by change reached, freedom x change, b0 x change. usage (repo root): python benchmarks/practice_memory/steps_ranks.py STREAMS.pkl"""
import sys,pickle,numpy as np
from pathlib import Path
sys.path.insert(0,"benchmarks/practice_memory")
from memory import PAY,Course,data
from steps import *
s=pickle.load(open(sys.argv[1],"rb")); r=s["random 1"]
# plain recomputation, no shared code
X,Z,Y=[],[],[]
for e in range(26):
    for a in range(0,990,30):
        i=e*1000+a; st=r["state"][i]; ch=(r["state"][i+29]+r["change"][i+29]-st)
        X.append(np.delete(ch,8)/np.delete(r["reach"],8)/30*10); q=np.delete(st,1); Z.append(np.r_[1,q,q**2,np.sin(st[1]),np.cos(st[1])]); Y.append(r["pay"][i:i+30].mean())
b=np.linalg.lstsq(np.c_[X,Z],np.array(Y),rcond=None)[0]; print("lstsq b pitch, height",b[1],b[0],"n",len(Y))
b0=signed(main_fit(r,30,26000).b); f=np.tile(r["free"],2)
co={n:Course(NAME[n],Path("/var/tmp/practice_critic")) for n in ORDER}
for t in (40,50,60,75,100,125,150):
    res=[]
    for n in ORDER:
        if t>co[n].last: continue
        c=np.maximum([co[n].life.recent(k,t)[1] for k in range(PAY)],0)
        res.append([rank(c),rank(f*c),rank(b0*c),rank(np.where(b0>0,1,0)*f*c), co[n].life.own(1,t)])
    a=np.array(res); print(t,"n",len(a),"mean rank c %.1f, f c %.1f, b0 c %.1f, sign(b0) f c %.1f"%tuple(a[:,:4].mean(0)),"first",(a[:,:4]==1).sum(0),"own k steps of pitch",a[:,4].round(1))

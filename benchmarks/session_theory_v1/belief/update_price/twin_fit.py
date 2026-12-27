# Gap between twin lives by stretch of 1000 turns, mean over three lucks: pay, and how far the acts at the starting states differ.
import numpy as np
from pathlib import Path
n={2:'better weights',4:'loses 1-1.6',9:'loses 1.8-2',6:'loses .7-.9'};g={}
for arm in('price','small'):
    f=lambda c,s:np.load('/var/tmp/oab/leak/twin_%s_%d_%d.npz'%(arm,c,s));S=[s for s in range(9) if Path('/var/tmp/oab/leak/twin_%s_-1_%d.npz'%(arm,s)).exists()]
    b=np.array([f(-1,s)['true'] for s in S]);print('stall of',arm,len(S),'lucks; unchanged twin',b.mean(0).round(2),'\n  apart by luck alone',b.std(0,ddof=1).round(2))
    B=np.array([f(-1,s)['acts'] for s in S]);k=[(i,j) for i in range(len(S)) for j in range(i)]
    print('  acts apart by luck alone  ',np.array([((B[i]-B[j])**2).mean((1,2))**.5 for i,j in k]).mean(0).round(3))
    for c in n:
        t=np.array([f(c,s)['true'] for s in S]);d=t-b;a=np.array([((f(c,s)['acts']-f(-1,s)['acts'])**2).mean((1,2))**.5 for s in S]).mean(0);g[arm,c]=d
        print('  %-15s gap'%n[c],d.mean(0).round(2),'+-',(d.std(0,ddof=1)/len(S)**.5).round(2),'| sum of gaps over first gap %.1f of 9'%(d.mean(0).sum()/d.mean(0)[0]));print('    acts apart',a.round(3))
D=np.array([g[k].mean(0)*np.sign(g[k].mean(0)[0]) for k in g if k[1]!=2]);print('all losing changes, gap',-D.mean(0).round(2),'share left',(D.mean(0)/D.mean(0)[0]).round(2))

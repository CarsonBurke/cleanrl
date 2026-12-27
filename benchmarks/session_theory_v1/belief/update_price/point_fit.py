# point.py and point2.py together: half the pay of a step along less against, by direction.
import re,subprocess,numpy as np
for f in('jpt','jpt2'):
    D={}
    for j in open('/var/tmp/oab/leak/'+f).read().split():
        t=subprocess.run(['mlq','logs',j],capture_output=True,text=True).stdout;L=re.findall(r'(price|small) spread x(\d) luck (\d) .*?fit\) ([-\d.]+)',t);P=re.findall(r'(old slope|news of A|news of B|random) ([-+\d.]+), against it ([-+\d.]+)',t)
        if len(P)<4:continue
        a,k,s,c=L[0];D.setdefault('cos',[]).append((k,a,float(c)))
        for n,x,y in P:D.setdefault(n[:7],[]).append((k,a,(float(x)-float(y))/2))
    print(f)
    for n,v in D.items():
        x=np.array([q[2] for q in v]);print('  %-8s mean %+.3f (+-%.3f), above nought %d/%d'%(n,x.mean(),x.std(ddof=1)/len(x)**.5,(x>0).sum(),len(x)),{k+' '+a:np.round([q[2] for q in v if q[0]==k and q[1]==a],2).tolist() for k in('1','3') for a in('price','small')})

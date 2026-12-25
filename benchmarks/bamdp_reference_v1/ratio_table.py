"""Worst world per rule and family. usage: ratio_table.py 'ratio_worlds.txt' (or a glob of logs)"""
import glob,sys
D={}
for f in glob.glob(sys.argv[1]):
    for l in open(f):
        a,o=l.rstrip('\n').split('#'); a=a.split(); d=dict((n,float(v)) for n,v in (p.split('=') for p in o.split()))
        fam=a[0] if a[0]=='ratio_long' else a[1]; D.setdefault(fam,[]).append((a,d))
for fam,L in D.items():
    L=[x for x in L if x[1]['bayes']>1e-6]
    print('==',fam,len(L),'worlds')
    for r in sorted({k for _,d in L for k in d if k not in('bayes','worth')}):
        a,d=max((x for x in L if r in x[1]),key=lambda x:x[1][r]); print('  %-10s %8.2f  '%(r,d[r]),' '.join(a[1:]),' bayes',d['bayes'])

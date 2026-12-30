import sys,re,numpy as np
sys.path.insert(0,'benchmarks/session_theory_v1/neon/regret')
import summarize_v2_bench as S
from concurrent.futures import ThreadPoolExecutor as P
nnj=[52349,52350,52351,52352,52353,52354,52355,52356,52357,52358,52359,52360,52361,52364]+list(range(52383,52408))+list(range(52435,52463))
with P(8) as p: parts=list(p.map(lambda j:S.parse_bayes_nn([j]),nnj))
nn={k:v for d in parts for k,v in d.items()}
v9={}
for l in open('/var/tmp/oab/lead/b9.txt'):
    m=re.match(r'stream_(blind\d)_s(\d)\.bin v9 F=0 D=(\d) Q=128 life (\d+) \| ([\d. ]+)\|',l)
    if m: v9[m[1],int(m[3]),int(m[2]),int(m[4])]=[float(x) for x in m[5].split()]
v6={}
for b in ('blind1','blind2'):
    for l in open(f'/var/tmp/oab/lead/{b}.txt'):
        m=re.search(r'_s(\d)\.bin v6 D=(\d).*lives ([\d. -]+)\|',l)
        for i,x in enumerate(m[3].split()): v6[b,int(m[2]),int(m[1]),i]=float(x)
print(len(v9),len(v6),sorted({(k[0],k[1]) for k in nn if 'blind' in k[1]}))
for b in ('blind1','blind2'):
    ix=[(s,l) for s in (1,2,3) for l in range(4)]
    a={f'v9 D={D}':[v9[b,D,s,l][3] for s,l in ix] for D in (2,4)}
    a['v9 Bayes 2,4']=S.bayes_mix_lives([a['v9 D=2'],a['v9 D=4']])
    for D in (2,4,8): a[f'v6 D={D}']=[v6[b,D,s,l] for s,l in ix]
    a['v6 Bayes 2,4,8']=S.bayes_mix_lives([a[f'v6 D={D}'] for D in (2,4,8)]); a['v6 Bayes 2,4']=S.bayes_mix_lives([a[f'v6 D={D}'] for D in (2,4)])
    for r in ('lstm','gru','tf'):
        if (r,b,1) in nn: a[r]=[nn[r,b,s]['lives'][l] for s,l in ix]
    q=np.array(a['v9 Bayes 2,4']); print('==',b,'12 lives, 30k rows')
    for k,x in a.items(): x=np.array(x); d=x-q; print(f'{k:15s} mean {x.mean():7.0f} median {np.median(x):7.0f} max {x.max():7.0f} | v9 mix better in {(d>0).sum()} of 12, by {d.mean():6.0f} +- {d.std(ddof=1)/12**.5:.0f}')
    for D in (2,4): print(f'v9 D={D} at 1k/3k/10k/30k',np.round(np.mean([v9[b,D,s,l] for s,l in ix],0)))

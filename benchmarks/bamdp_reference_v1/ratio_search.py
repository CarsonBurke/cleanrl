"""Search for worlds where a rule loses many times what the Bayes optimum loses.
Random worlds; with probability CLIMB change a bad world already found for a random rule. One line per world: program, its arguments, # ratios to Bayes.
usage: ratio_search.py SEED SECONDS LOG CLIMB BIN    BIN: directory with ratio_small and ratio_long built. All logs LOG up to its last "_" are read for bad worlds.
"""
import random,subprocess,sys,time,math,re,os,glob
seed,secs,log,climb=int(sys.argv[1]),float(sys.argv[2]),sys.argv[3],float(sys.argv[4])
random.seed(seed); T=time.time()+secs; lu=lambda a,b: math.exp(random.uniform(math.log(a),math.log(b)))
here=sys.argv[5].rstrip('/')+'/'; RULES=['share','look','agent','balance','comb','price','cap|bal','price|bal']
old=[]
if climb:
    for f in glob.glob(log.rpartition('_')[0]+'_*.txt'):
        for l in open(f):
            a,o=l.rstrip('\n').split('#'); old.append((a.split(),dict((n,float(v)) for n,v in (p.split('=') for p in o.split()))))
def fresh():
    k=random.random(); u=random.random()
    if u<.35:
        N=int(lu(5,45)); m=random.choice([1,1,2]); d=random.choice([0,1]) if m==1 else 0
        return ['ratio_small','chain',str(N),'%.4g'%(lu(.03,300)/N),'%.4g'%(lu(.2,20)*N**.5),'%.4g'%lu(.02,N/2.),str(m),str(random.choice([1,2])),str(d),'%.4g'%lu(.1,1000)]
    k*=.6
    if k<.3: return ['ratio_small','one',str(int(lu(5,150))),'%.4g'%lu(1e-3,1e3),'%.3g'%random.uniform(-3.5,3)]
    if k<.6: return ['ratio_small','two',str(int(lu(5,120))),'%.4g'%lu(1e-3,1e3),'%.4g'%lu(1e-3,1e3),'%.3g'%random.uniform(-3,3)]
    N=int(lu(100,1e7)); m=random.choice([1,1,2,2,3]); d=random.choice([0,0,1,2]) if m<3 else random.choice([0,1]); s=lu(.1,100)/N
    return ['ratio_long',str(N),'%.4g'%s,'%.4g'%(lu(.3,20)*N**.5),'%.4g'%lu(.05,.5*N*s**.5+.1),str(m),'2',str(d),'%.4g'%lu(.1,1000)]
def near():
    r=random.choice(RULES); fam=random.choice([('ratio_small','one'),('ratio_small','two'),('ratio_small','chain'),('ratio_long',)])
    c=sorted((x for x in old if tuple(x[0][:len(fam)])==fam and r in x[1]),key=lambda x:-x[1][r])[:5]
    if not c: return fresh()
    a=list(random.choice(c)[0]); g=lambda v: '%.4g'%(float(v)*math.exp(random.gauss(0,.35)))
    if a[0]=='ratio_long':
        a[1]=str(max(20,min(10**8,int(float(g(a[1])))))); a[2:5]=map(g,a[2:5]); a[8]=g(a[8])
    elif a[1]=='chain':
        a[2]=str(max(3,min(60,int(float(g(a[2])))))); a[3:6]=map(g,a[3:6]); a[9]=g(a[9])
    else:
        a[2]=str(max(3,min(200,int(float(g(a[2]))))))
        for i in range(3,len(a)-1): a[i]=g(a[i])
        a[-1]='%.3g'%(float(a[-1])+random.gauss(0,.3))
    return a
with open(log,'a') as F:
    while time.time()<T:
        a=near() if random.random()<climb else fresh()
        try: o=subprocess.run([here+a[0]]+a[1:],capture_output=True,text=True,timeout=max(2,min(15,T+5-time.time()))).stdout
        except subprocess.TimeoutExpired: continue
        m=re.search(r'\| bayes (\S+) \|(.*)',o)
        if m:
            t=m.group(2).split(); F.write(' '.join(a)+'#bayes='+m.group(1)+' '+' '.join(n+'='+v for n,v in zip(t[::2],t[1::2]))+'\n'); F.flush()

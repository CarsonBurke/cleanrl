import sys; sys.path.insert(0,"/var/tmp/infogain/check"); import price_replay2 as P; from price_replay2 import *
def one(a):
    r,t,v=a; R,_=records(r); B=Belief(cut(R,t*1000),VARIANTS[v]); out=[]
    for m,seeds in ((256,8),(1024,3)):
        Belief.draws.__defaults__=(m,); g=[]
        for s in range(seeds):
            d=np.random.default_rng; 
            class RR: pass
            old=np.random.default_rng; np.random.default_rng=lambda x=None,s=s,old=old: old(1000+s)
            g.append([B.index(k,1000-t,None)[0] for k in (1,34)]); np.random.default_rng=old
        g=np.array(g); out.append((m,g.mean(0).round(1).tolist(),g.std(0).round(1).tolist(),float((g[:,0]>g[:,1]).mean())))
    return a,out
if __name__=="__main__":
    with mp.Pool(6) as p:
        for a,o in p.imap(one,[(r,t,v) for v in ("main","q=.05") for r in ("v3_full","v5","v7","v8","v4") for t in (100,200,300)]): print(*a,"| M, index [+pitch, pay], sd over draws, share +pitch above:",*o,flush=True)

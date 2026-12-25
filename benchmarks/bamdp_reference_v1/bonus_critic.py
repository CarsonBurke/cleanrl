"""Critics a learner could compute, put into critic_loss. One horizon H = N = 2^k (share 1). V = H * min over plans of (expected loss - bonus), at least 0.
Arm: chance uniform on [0,1] against a sure pay .6. Rows: R rows of n bits, dig costs c, a bet on a row's parity costs 1 if wrong. Everything exact."""
import numpy as np
from scipy.special import betainc
from functools import lru_cache
lam=.6;NM=1024
n=[np.arange(c+1.) for c in range(NM+1)]
mean=[(1+n[c])/(2+c) for c in range(NM+1)]
def losses(a,b):
    F=betainc(a,b,lam);F1=betainc(a+1,b,lam);m=a/(a+b);return np.maximum(lam*F-m*F1,0),np.maximum(m*(1-F1)-lam*(1-F),0)
CA,CS=zip(*[losses(1+n[c],1+c-n[c]) for c in range(NM+1)])
rho=[1/(c+3.) for c in range(NM+1)]                 # doubt in units of the noise
sd=[np.sqrt(mean[c]*(1-mean[c])/(c+3)) for c in range(NM+1)]
up=lambda V,c: mean[c]*V[c+1][1:]+(1-mean[c])*V[c+1][:-1]
def least(H,free=False):                            # least discounted loss; last level closed by settling
    g=1-1/H;V=[None]*(NM+1);V[NM]=np.minimum(CS[NM],CA[NM])*H;A=[None]*(NM+1);A[NM]=CA[NM]<CS[NM]
    for c in range(NM-1,-1,-1):
        arm=CA[c]+g*up(V,c);st=CS[c]*H;A[c]=arm<st;V[c]=np.minimum(arm,st)
    return V,A
def open_loop(H,M=300):                             # best fixed number of tries, then settle for good on what looks best
    g=1-1/H;V=[None]*(NM+1);A=[None]*(NM+1);W=[np.minimum(CS[c],CA[c])*H for c in range(NM+1)]
    grid=sorted(set([1,2,3,4,6,8,12,16,24,32,48,64,96,128,192,256,384,512]))
    E={0:W};cur=W
    best=[w.copy() for w in W];arm=[np.zeros(len(w),bool) for w in W]
    for t in range(1,max(grid)+1):
        cur=[mean[c]*cur[c+1][1:]+(1-mean[c])*cur[c+1][:-1] for c in range(len(cur)-1)]
        if t in grid:
            for c in range(len(cur)):
                v=(1-g**t)*H*CA[c]+g**t*cur[c];q=v<best[c]-1e-12;best[c]=np.where(q,v,best[c]);arm[c]|=q
    for c in range(NM+1): arm[c]|=(best[c]>=W[c]-1e-12)&(CA[c]<CS[c])
    return best,arm
def optimum(N):
    V=np.zeros(N+1);pol=[None]*N
    for c in range(N-1,-1,-1):
        a=CA[c]+mean[c]*V[1:]+(1-mean[c])*V[:-1];s=CS[c]*(N-c);pol[c]=a<s;V=np.minimum(a,s)
    return V[0],pol
def bonus(H,beta):
    V=[];A=[]
    for c in range(NM+1):
        i=CA[c]-beta(c,H);V.append(H*np.maximum(np.minimum(i,CS[c]),0));A.append(i<CS[c])
    return V,A
def walk(N,arm,f):
    """path of an agent; f maps (c, arm?) to arrays charged there. once the sure pay is chosen by a belief-only rule nothing changes any more"""
def measure(name,k,V,A,L,beta):
    N=H=2**k;g=1-1/H;opt,pol=optimum(N)
    def path(choose,own):
        o=np.ones(1);rest=0.;out=dict(loss=0,d=0,e=0,b=0,bonus=0);sett=0.;mv=[];over=0.
        # masses that have settled keep their state; keep running totals of what each pays per episode
        pay=dict(loss=0.,d=0.,e=0.,b=0.,bonus=0.);ms=0.
        for t in range(N):
            c=t;a=choose(c,t);Vc=V[c];E=up(V,c) if c<NM else Vc
            mv.append(ms+(o*Vc).sum());st=o*~a;ar=o*a
            if o.sum()>1e-15: over=max(over,((Vc-L[c])[o>1e-9]).max(initial=0))
            ms+=(st*Vc).sum()
            pay['loss']+=(st*CS[c]).sum();r=np.maximum(CS[c]+g*Vc-Vc,0);pay['d']+=(st*r).sum();pay['b']+=(st*np.maximum(Vc-CS[c]-g*Vc,0)).sum()
            for q in pay: out[q]+=pay[q]
            out['loss']+=(ar*CA[c]).sum();out['d']+=(ar*np.maximum(CA[c]+g*E-Vc,0)).sum();out['e']+=(ar*np.maximum(E-Vc,0)).sum()
            out['b']+=(ar*np.maximum(Vc-CA[c]-g*E,0)).sum();out['bonus']+=(ar*beta(c,H)).sum()
            new=np.zeros(c+2);new[1:]+=ar*mean[c];new[:-1]+=ar*(1-mean[c]);o=new
        mv.append(ms+(o*V[min(N,NM)]).sum() if N<=NM else 0);out['M']=max(mv);out['over']=over;return out
    r=path(lambda c,t:A[c],1);q=path(lambda c,t:pol[c],0);V0=V[0][0]
    old=6*opt+6*q['b']+3*q['e']+r['d']+r['e']*2   # the e of the other plan is 0 here: the sure pay shows nothing
    new=(N/H)*r['M']+r['bonus']
    print(f"{name:12s} N={N:5d} loss {r['loss']:8.3f} ratio {r['loss']/opt:6.2f} | V0/L0 {V0/L[0][0]:5.2f} max(V-L) {r['over']:7.3f} | d {r['d']:8.3f} e {r['e']:8.3f} b {q['b']:7.3f} e' {q['e']:7.3f} | largest mean of V {r['M']:7.3f} sum bonus {r['bonus']:7.3f} | critic_loss {old/opt:8.1f} own-path bound {new/opt:7.1f}",flush=True)
print('ARM')
for k in (4,6,8,10):
    H=2**k;L,A=least(H);z=lambda c,H:0*CA[c]
    measure('least',k,L,A,L,z);O,B=open_loop(H);measure('open loop',k,O,B,L,z);measure('no bonus',k,*bonus(H,z),L,z)
    for nm,f in (('variance.25',lambda c,H:.25*np.sqrt(H)*sd[c]**2),('variance 1',lambda c,H:np.sqrt(H)*sd[c]**2),('sd fixed 1',lambda c,H:sd[c]),
                 ('sd log HN',lambda c,H:np.sqrt(2*np.log(1+H))*sd[c]),('sd lai',lambda c,H:np.sqrt(2*np.log(1+H*rho[c]))*sd[c]),('sd lai/16',lambda c,H:np.sqrt(2*np.log(1+H*rho[c]/16))*sd[c])):
        measure(nm,k,*bonus(H,f),L,f)
print('ROWS: state = undug bits per row, sorted. ties among equal digs are broken evenly')
def rows(R,m,c,k,crit,lamb=0):
    N=H=2**k;g=1-1/H;s0=(m,)*R
    dig=lambda s,i:tuple(sorted(s[:i]+(s[i]-1,)+s[i+1:]))
    known=lambda s:s[0]==0
    f=[0.]
    for j in range(R*m): f.append(min(H/2,c+g*f[-1]))
    Lv=lambda s:f[s[0]]
    if crit=='least row': V=Lv;ch=lambda s:None if known(s) or H/2<=c+g*f[s[0]-1] else [i for i in range(R) if s[i]==s[0]]
    elif crit=='all doubt': V=lambda s:0 if known(s) else f[sum(s)];ch=lambda s:None if known(s) or H/2<=c+g*f[sum(s)-1] else [i for i in range(R) if s[i]>0]
    elif crit=='sd / one step': V=lambda s:0 if known(s) else H*min(.5,c if s[0]>1 else 0.);ch=lambda s:None if known(s) or (s[0]>1 and c>=.5) else [i for i in range(R) if s[i]==s[0]]
    elif crit=='doubt bonus': V=lambda s:0 if known(s) else H*max(0,min(.5,c-lamb));ch=lambda s:None if known(s) or c-lamb>=.5 else [i for i in range(R) if s[i]>0]
    def path(choose):
        o={s0:1.};tot=dict(loss=0,d=0,e=0,b=0);M=0
        for t in range(N):
            new={};M=max(M,sum(p*V(s) for s,p in o.items()))
            for s,p in o.items():
                I=choose(s)
                if I is None:
                    l=0 if known(s) else .5;tot['loss']+=p*l;tot['d']+=p*max(0,l+g*V(s)-V(s));tot['b']+=p*max(0,V(s)-l-g*V(s));new[s]=new.get(s,0)+p
                else:
                    for i in I:
                        q=p/len(I);u=dig(s,i);tot['loss']+=q*c;tot['d']+=q*max(0,c+g*V(u)-V(s));tot['e']+=q*max(0,V(u)-V(s));tot['b']+=q*max(0,V(s)-c-g*V(u));new[u]=new.get(u,0)+q
            o=new
        return tot,M
    opt=min(N/2,c*m);best=lambda s:None if known(s) or N/2<=c*m else [0]
    r,M=path(ch);q,_=path(best)
    print(f"{R} rows of {m}, c={c}, N={N}: {crit:14s} ratio {r['loss']/opt:7.2f} | V0/L0 {V(s0)/Lv(s0):6.2f} | d {r['d']:8.2f} e {r['e']:7.2f} b {q['b']:7.2f} e' {q['e']:6.2f} largest mean V {M:7.2f} | critic_loss {(6*opt+6*q['b']+3*q['e']+r['d']+2*r['e'])/opt:7.1f}",flush=True)
for R,m in ((1,2),(4,2),(8,4)):
    for cr in ('least row','all doubt','sd / one step','doubt bonus'): rows(R,m,.75,8,cr,.75)
print('POINTERS: D digs in turn find the prize among 2^D; a fixed list must dig all it may need. dig costs 1, wrong bet 1')
for D in (1,2,3,4,6,8,10):
    H=2**12;a=min(D,H*(1-2.**-D))
    # fixed list: levels 0..j-1 in full (2^j-1 digs), then settle: wrong with chance 1-2^-(D-j)
    o=min((2**j-1)+H*(1-2.**-(D-j)) for j in range(D+1));print(f"D={D:2d} least {a:6.1f} best full-level list {o:8.1f} ratio {o/a:7.1f}")

"""An arm with unknown chance, uniform prior, against a sure pay .6. Exact belief (a,b). Critics that read only the mean, or the mean and the count in doublings.
Rule: equal loss shares over 11 scales. Loss is exact, by the path over (count, successes)."""
import numpy as np
from scipy.special import betainc
lam=.6;NM=1024;KS=range(0,11)
def losses(a,b):
    # E[(lam-x)+], E[(x-lam)+] under Beta(a,b)
    F=betainc(a,b,lam);F1=betainc(a+1,b,lam);m=a/(a+b)
    under=lam*F-m*F1;over=m*(1-F1)-lam*(1-F);return under,over      # arm loses under, sure pay loses over
n=[np.arange(c+1) for c in range(NM+1)]
CA=[];CS=[]
for c in range(NM+1):
    u,o=losses(1.+n[c],1.+c-n[c]);CA.append(np.maximum(u,0));CS.append(np.maximum(o,0))
mean=[(1+n[c])/(2+c) for c in range(NM+1)]
def exact_plans():
    out=[]
    for k in KS:
        g=1-2.0**-k;V=np.minimum(CS[NM],CA[NM])/(1-g);A=[None]*(NM+1);A[NM]=CA[NM]<CS[NM]
        for c in range(NM-1,-1,-1):
            arm=CA[c]+g*(mean[c]*V[1:]+(1-mean[c])*V[:-1]);st=CS[c]/(1-g);A[c]=arm<st;V=np.minimum(arm,st)
        out.append(A)
    return out
def optimum():
    # best agent for N: sure pay shows nothing, so arm first; backward over episodes left
    res={}
    for k in KS:
        N=2**k;V=[None]*(N+1);V=np.zeros(N+1)
        for c in range(N-1,-1,-1):
            left=N-c;V=np.minimum(CS[c]*left,CA[c]+mean[c]*V[1:]+(1-mean[c])*V[:-1])
        res[k]=V[0]
    return res
def mem_plans(count_of,bins):
    """bins: None -> memory is the mean and the model believes in a fixed count; else memory is (mean, floor log2 count)"""
    m=101;gr=np.linspace(0,1,m);out=[]
    J=1 if bins is None else 11
    for k in KS:
        g=1-2.0**-k;V=np.zeros((J,m));cA=np.zeros((J,m));cS=np.zeros((J,m));cnt=[count_of if bins is None else 2+1.4*2**j-1 for j in range(J)]
        for j in range(J):
            a=np.clip(gr*cnt[j],1e-3,None);b=np.clip((1-gr)*cnt[j],1e-3,None);u,o=losses(a,b);cA[j]=np.maximum(u,0);cS[j]=np.maximum(o,0)
        for _ in range(int(20*2**k)+50):
            W=V.copy()
            for j in range(J):
                st=1/(cnt[j]+1);mv=2.0**-j if bins is not None and j<J-1 else 0
                def ev(v): return gr*np.interp(gr+(1-gr)*st,gr,v)+(1-gr)*np.interp(gr-gr*st,gr,v)
                x=(1-mv)*ev(V[j])+(mv*ev(V[j+1]) if mv else 0);W[j]=np.minimum(cS[j]+g*V[j],cA[j]+g*x)
            done=np.abs(W-V).max()<1e-9;V=W
            if done: break
        Q=[]
        for j in range(J):
            st=1/(cnt[j]+1);mv=2.0**-j if bins is not None and j<J-1 else 0
            def ev(v): return gr*np.interp(gr+(1-gr)*st,gr,v)+(1-gr)*np.interp(gr-gr*st,gr,v)
            Q.append((cA[j]+g*((1-mv)*ev(V[j])+(mv*ev(V[j+1]) if mv else 0))-cS[j]-g*V[j],))
        A=[]
        for c in range(NM+1):
            j=0 if bins is None else min(int(np.log2(max(c,1))),J-1);A.append(np.interp(mean[c],gr,Q[j][0])<0)
        out.append((A,(gr,cA[0],cS[0]) if bins is None else None))
    return out
def play(plans,est=None):
    qA=[]
    for c in range(NM+1):
        f=np.mean([A[c] for A in plans],0)
        a,s=(CA[c],CS[c]) if est is None else (np.interp(mean[c],est[0],est[1]),np.interp(mean[c],est[0],est[2]))
        wa=f/np.maximum(a,1e-12);ws=(1-f)/np.maximum(s,1e-12);qA.append(wa/(wa+ws))
    # occupancy over (count, successes); episodes 0..NM
    O=np.zeros((NM+1,NM+1));O[0,0]=1;Q=np.zeros((NM+1,NM+1));LA=Q.copy();LS=Q.copy();MM=Q.copy()
    for c in range(NM+1): Q[c,:c+1]=qA[c];LA[c,:c+1]=CA[c];LS[c,:c+1]=CS[c];MM[c,:c+1]=mean[c]
    L=0;res={}
    for t in range(NM):
        h=min(t+1,NM)+0;o=O[:h,:h];pull=o*Q[:h,:h];L+=(pull*LA[:h,:h]+(o-pull)*LS[:h,:h]).sum()
        N=np.zeros((h+1,h+1));N[:h,:h]=o-pull;N[1:,1:]+=pull*MM[:h,:h];N[1:,:-1]+=pull*(1-MM[:h,:h]);O[:h+1,:h+1]=N
        if (t+1)&t==0: res[t+1]=L
    return res
opt=optimum();ns=[2**k for k in KS];print('N        ',ns);print('optimum  ',[round(opt[k],3) for k in KS],flush=True)
r=play(exact_plans());print('exact    ',[round(r[N]/opt[k],2) for k,N in enumerate(ns)],flush=True)
r=play([p[0] for p in mem_plans(None,True)]);print('mean+log count',[round(r[N]/opt[k],2) for k,N in enumerate(ns)],flush=True)
for c0 in (2,8,32,128):
    P=mem_plans(c0,None);r=play([p[0] for p in P],P[0][1]);print('mean only, count',c0,[round(r[N]/opt[k],2) for k,N in enumerate(ns)],flush=True)

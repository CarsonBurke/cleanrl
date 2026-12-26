"""Own check: least price with evidence, any schedule of evidence, belief and truth may differ."""
import sys, math, numpy as np
from scipy.stats import norm
A=.5
G=np.linspace(-13,13,521); H=G[1]-G[0]
XS=np.geomspace(.002,.6,260)
def trans(mu,good):
    """log odds step: mu*z +- mu^2/2, mass per cell"""
    if mu==0: return np.eye(len(G))
    m=G+(mu*mu/2 if good else -mu*mu/2)
    e=np.concatenate([[-np.inf],(G[1:]+G[:-1])/2,[np.inf]])
    c=norm.cdf((e[None]-m[:,None])/mu)
    return np.diff(c,axis=1)
def prices(mus,N):
    """mus[k]: believed mean shift at practice k (0-based); practice L-1 reveals the kind. price[n done, g]"""
    L=len(mus); b=N/(N+1); q=1/(1+np.exp(-G)); x=XS[:,None]
    V=np.minimum(0,q*(-x-N*x)+(1-q)*(1-x)); out=[V]; cache={}
    for k in range(L-2,-1,-1):
        mu=mus[k]
        if mu not in cache: cache[mu]=(trans(mu,True).T,trans(mu,False).T)
        up,dn=cache[mu]
        V=np.minimum(0,1-x+b*(q*(V@up)+(1-q)*(V@dn))); out.append(V)
    out=np.array(out[::-1])               # n, x, g
    pos=(out<-1e-10)
    first=np.where(pos.any(1),pos.argmax(1),len(XS)-1)
    return XS[first]
U,W=np.polynomial.legendre.leggauss(24); U=(U+1)/2; LW=np.log(W/2)
def life(true,bel,N,good,runs,seed=7,K=34,false=0,table=None):
    """true/bel: shifts per practice. false: number of duds that show the signal of a good skill"""
    rng=np.random.default_rng(seed); L=len(true); true=np.array(true); bel=np.array(bel)
    tab=prices(list(bel),N) if table is None else table
    perm=rng.permuted(np.tile(np.arange(K),(runs,1)),axis=1)
    kind=perm<good; shows=perm<good+false
    n=np.zeros((runs,K),int); s=np.zeros((runs,K))
    term=np.broadcast_to(np.log(np.ones(24))[None,None],(runs,K,24)).copy()
    tot=term.sum(1); loss=np.zeros(runs); live=np.ones(runs,bool); found=np.zeros(runs,bool)
    for t in range(N):
        r=np.flatnonzero(live)
        if len(r)==0: break
        lw=LW+tot[r]; lw=lw[:,None]-term[r]        # weights without j
        lw-=lw.max(2,keepdims=True); w=np.exp(lw)
        lo=s[r]+np.log((w*U).sum(2)/(w*(1-U)).sum(2))
        f=np.clip((lo-G[0])/H,0,len(G)-1.001); i=f.astype(int); f-=i
        m=np.minimum(n[r],L-1); p=tab[m,i]*(1-f)+tab[m,i+1]*f
        p[n[r]>=L]=9
        j=p.argmin(1); go=p[np.arange(len(r)),j]<A
        q=r[~go]; loss[q]+=(N-t)*A; live[q]=False
        r=r[go]; j=j[go]; k=n[r,j]; g=kind[r,j]; sh=shows[r,j]
        x=rng.standard_normal(len(r))+true[k]*sh
        s[r,j]+=bel[k]*x-bel[k]**2/2; n[r,j]+=1
        end=k+1>=L; loss[r]+=1-(end&g); a=r[end&g]; found[a]=True; live[a]=False
        s[r[end&~g],j[end&~g]]=-60
        new=np.log(1-U+U*np.exp(np.minimum(s[r,j],300))[:,None]); tot[r]+=new-term[r,j]; term[r,j]=new
    if good==0: loss-=A*N
    d=np.where(kind,0,n).sum(1)/(K-good)
    return loss.mean(),loss.std()/runs**.5,d.mean(),1-found.mean()
def sh(I,L,how="flat"):
    m=math.sqrt(2*I)
    if how=="flat": return [m]*L
    h=L//2
    if how=="late": return [0.]*h+[m]*(L-h)
    if how=="late2": return [0.]*h+[math.sqrt(2*I*L/(L-h))]*(L-h)
def show(tag,*a,**k):
    x,e,d,ms=life(*a,**k); print(f"{tag}: loss {x:.0f} +- {e:.0f}, per dud {d:.1f}, missed {ms:.2f}",flush=True)
if __name__=="__main__":
    job=sys.argv[1]; R=2000
    if job=="cells":
        for N,L,I,w in((500,20,.1,220),(1000,50,.3,198),(500,20,.05,250),(500,50,.1,266)):
            show(f"N {N} L {L} I {I} (table {w})",sh(I,L),sh(I,L),N,1,R)
    if job=="late":
        for N,L in((500,20),(1000,50)):
            for I in(.1,.3,1.,3.):
                print(f"-- N {N} L {L} I {I}")
                F,La,L2=(sh(I,L,h) for h in("flat","late","late2"))
                for tn,T in(("flat",F),("late same rate",La),("late same total",L2)):
                    show(f"  truth {tn}, belief right",T,T,N,1,R)
                    if tn!="flat": show(f"  truth {tn}, belief flat",T,F,N,1,R)
                show("  truth flat, belief late same rate",F,La,N,1,R)
    if job=="count":
        for N in(500,1000):
            for L in(20,50):
                for I in(0.,.03,.1,.3):
                    F=sh(I,L); tab=prices(F,N)
                    for g in(0,1,2,3,5): show(f"N {N} L {L} I {I} good {g}",F,F,N,g,R,table=tab)
    if job=="false":
        for N,L in((500,20),(1000,50)):
            for I in(.1,.3,1.,3.):
                F=sh(I,L); tab=prices(F,N)
                for f in(0,3,10): show(f"N {N} L {L} I {I} false risers {f}",F,F,N,1,R,table=tab,false=f)
                for c in(.1,.3): show(f"N {N} L {L} believed I {I}, true {c*I:.2f}",sh(c*I,L),F,N,1,R,table=tab)

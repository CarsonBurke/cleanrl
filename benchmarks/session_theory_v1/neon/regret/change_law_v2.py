"""362: several versions of one memory, one per rate of change, and the rate itself may change.  Before each row the version for rate j becomes a blend of itself and of the whole belief (the exact two moments, so disagreement between versions counts as uncertainty):
new versions = (1-h) own + h/G everyone.  h, the chance that the rate changes, is learnt: (expected changes so far + 1/2)/(rows + 1).
sw  : as above          sw- : the blend without the disagreement term          bank : h=0
toldJ: told the drift and the row and size of the jump (reference)
Guess before running: after one jump sw loses under 350 (bank 614, toldJ 187); with no change within 2x of bank; the disagreement term now matters.
Usage: change_law_v2.py d J finer [jumps]"""
import sys, numpy as np
d0,J,fine=float(sys.argv[1]),float(sys.argv[2]),int(sys.argv[3]); nj=int(sys.argv[4]) if len(sys.argv)>4 else 1; JT={(q+1)*3000//(nj+1)-1 for q in range(nj)}; M,n,T=20,100,3000; g=np.random.default_rng(1); I=np.eye(M)
D=np.concatenate([[0.],10.**np.linspace(-6,0,6*fine+1)]); G=len(D); lp0=np.full(G,-np.log(G))
ks=("told","toldJ","bank","one","sw","sw-"); th=g.normal(size=(n,M)); L={k:np.zeros((n,3)) for k in ks}
S={k:[np.zeros((n,M)),np.tile(I,(n,1,1)),np.tile(lp0,(n,1))] for k in ks if k in ("told","toldJ","one")}; V={k:[np.zeros((n,G,M)),np.tile(I,(n,G,1,1)),np.tile(lp0,(n,1)),np.full(n,.5)] for k in ("sw","sw-")}; bm=np.zeros((n,G,M)); bC=np.tile(I,(n,G,1,1)); bl=np.tile(lp0,(n,1)); up=0.
def soft(l): w=np.exp(l-l.max(1,keepdims=True)); return w/w.sum(1,keepdims=True)
o=lambda a,b:a[:,:,None]*b[:,None]
for t in range(T):
    seg=0 if t<300 else 1 if t<T//2 else 2
    for k in ks:
        m=(soft(bl)[:,:,None]*bm).sum(1) if k=="bank" else (soft(V[k][2])[:,:,None]*V[k][0]).sum(1) if k in V else S[k][0]; L[k][:,seg]+=((th-m)**2).sum(1)/2
    x=g.normal(size=(n,M)); y=(x*th).sum(1)+g.normal(size=n)
    c=np.einsum('ngij,nj->ngi',bC,x)+D[None,:,None]*x[:,None]; s=np.einsum('ngi,ni->ng',c,x)+1; e=y[:,None]-np.einsum('ngi,ni->ng',bm,x)
    bl+=-.5*np.log(s)-e**2/2/s; bm+=c*(e/s)[:,:,None]; bC+=D[None,:,None,None]*I-c[:,:,:,None]*(c/s[:,:,None])[:,:,None]
    xx=(x*x).sum(1)
    for k,v in V.items():
        vm,vC,l,cnt=v; w=soft(l); h=cnt/(t+1); mg=(w[:,:,None]*vm).sum(1); u=vm-mg[:,None]; Cg=np.einsum('ng,ngij->nij',w,vC)+(np.einsum('ngi,ngj->nij',w[:,:,None]*u,u) if k=="sw" else 0)
        pj=(1-h)[:,None]*w+(h/G)[:,None]; a=((h/G)[:,None]/pj); mm=(1-a)[:,:,None]*vm+a[:,:,None]*mg[:,None]          # a: share of version j that comes from everyone
        Cm=(1-a)[:,:,None,None]*vC+a[:,:,None,None]*Cg[:,None]
        if k=="sw": Cm+=((a*(1-a))[:,:,None]*u)[:,:,:,None]*u[:,:,None]
        c=np.einsum('ngij,nj->ngi',Cm,x)+D[None,:,None]*x[:,None]; s=np.einsum('ngi,ni->ng',c,x)+1; e=y[:,None]-np.einsum('ngi,ni->ng',mm,x)
        l=np.log(pj+1e-300)-.5*np.log(s)-e**2/2/s; v[0]=mm+c*(e/s)[:,:,None]; v[1]=Cm+D[None,:,None,None]*I-c[:,:,:,None]*(c/s[:,:,None])[:,:,None]; v[2]=l-l.max(1,keepdims=True); v[3]=cnt+(soft(l)*a).sum(1)
    for k,(m,C,l) in S.items():
        cx=np.einsum('nij,nj->ni',C,x); v=(cx*x).sum(1); e=y-(m*x).sum(1); s=v[:,None]+D*xx[:,None]+1
        if k in("told","toldJ"): w=None; dd=np.full(n,d0)
        elif k[:3]=="law": pr=np.exp(l); w=soft(l-.5*np.log(s)-e[:,None]**2/2/s); dd=(w*D).sum(1); pass
        else: l+=-.5*np.log(s)-e[:,None]**2/2/s; w=soft(l); dd=(w*D).sum(1)
        if k in("told","toldJ"):
            q=cx+dd[:,None]*x; ss=v+dd*xx+1; m+=q*(e/ss)[:,None]; C+=dd[:,None,None]*I-o(q,q/ss[:,None]); continue
        a,b=1/s,D/s; ea,eb=(w*a).sum(1),(w*b).sum(1); m+=(e*ea)[:,None]*cx+(e*eb)[:,None]*x
        A=(w*a).sum(1); B=(w*b).sum(1); Q=(w*b*D).sum(1); e2=e**2 if k in("one","law") else 0*e          # E[sKK'] in span(cx,x); Cov K likewise
        caa,cab,cbb=(w*a*a).sum(1)-ea**2,(w*a*b).sum(1)-ea*eb,(w*b*b).sum(1)-eb**2
        p,q,r=-A+e2*caa,-B+e2*cab,-Q+e2*cbb; C+=dd[:,None,None]*I+p[:,None,None]*o(cx,cx)+q[:,None,None]*(o(cx,x)+o(x,cx))+r[:,None,None]*o(x,x)
    if J and t in JT: th=th+J*g.normal(size=(n,M)); S["toldJ"][1]+=J*J*I
    if d0: th=th+d0**.5*g.normal(size=(n,M))
def rate(l): return (soft(l)*D).sum(1).mean()
print(f"d {d0} jump {J} grid {G}: "+" | ".join(f"{nm} "+"  ".join(f"{k} {L[k][:,i].mean():.1f}" for k in ks) for i,nm in enumerate(("0-300","300-1500","1500-3000")))+f" | se(sw-bank) {(L['sw']-L['bank']).sum(1).std()/n**.5:.1f} se(sw- - sw) {(L['sw-']-L['sw']).sum(1).std()/n**.5:.1f} | end rate sw {rate(V['sw'][2]):.1e} changes counted {V['sw'][3].mean():.2f}",flush=True)

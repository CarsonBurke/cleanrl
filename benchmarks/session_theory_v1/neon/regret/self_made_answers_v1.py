"""Self-made answers: which writes find the best r directions of a M-vector state when nobody shows the wanted answers?
Body s' = C s + noise (C stable, not symmetric), pay R s (M wants), V(s)=W U's, V* = R (I-gC)^-1 s.  Share = V* variance explained
(sum over wants) over the best rank r's.  wrong = share < .99.  Mean slopes are exact; 'lived' is one life, one pass.
 trace l : mean TD(l) slope for both W and U;  l=0 bootstraps from its own next read, l=1 is the slope of the whole-return error.
Usage: self_made_answers_v1.py mean|lived G"""
import sys, numpy as np
part,G=sys.argv[1],float(sys.argv[2]); M,r,n=8,2,200; rng=np.random.default_rng(1); I=np.eye(M); tr=lambda A:A.transpose(0,2,1)
C=rng.normal(size=(n,M,M)); C*=(rng.uniform(.5,.97,n)/np.abs(np.linalg.eigvals(C)).max(1))[:,None,None]
R=rng.normal(size=(n,M,M))/np.sqrt(M); S=np.tile(I,(n,1,1)); A=C.copy()
for _ in range(12): S=S+A@S@tr(A); A=A@A
Vs=R@np.linalg.inv(I-G*C); e,E=np.linalg.eigh(S); H=np.einsum('nij,nj,nkj->nik',E,np.sqrt(e),E)
base=(( Vs@H)**2).sum((1,2)); opt=(np.linalg.svd(Vs@H,compute_uv=False)[:,:r]**2).sum(1)
sc=lambda T:(base-(((T-Vs)@H)**2).sum((1,2)))/opt
def show(name,T):
    x=np.nan_to_num(sc(T),nan=-9,posinf=-9,neginf=-9); print(f"g {G} {name}: share median {np.median(x):.3f}, tenth worst {np.quantile(x,.1):.3f}, wrong {(x<.99).mean():.2f}",flush=True)
if part=="mean":
    for l in (0,.5,.9,1):
        K=np.linalg.inv(I-G*l*C)                                        # E[delta e'] = (R + gTC - T) S (I - g l C)^-T ... e=sum (gl)^k s_{t-k}
        rng=np.random.default_rng(2); W=rng.normal(size=(n,M,r))*.1; U=rng.normal(size=(n,M,r))*.1; m=[0*W,0*U]; v=[0*W,0*U]
        X=S.copy(); Z=S.copy(); P=G*l*C                                   # E[s_t e_t'] = sum (gl)^k C^k S
        for _ in range(12): X=X+P@X; P=P@P
        X1=C@X                                                          # E[s_{t+1} e_t']
        N=6000
        for i in range(1,N+1):
            T=W@tr(U); Q=R@X+G*T@X1-T@X; g=[Q@U,tr(Q)@W]; lr=.02*min(1,2*(1-i/(N+1)))
            for q,(p,d) in enumerate(zip((W,U),g)):
                m[q]=.9*m[q]+.1*d; v[q]=.999*v[q]+.001*d*d; p+=lr*(m[q]/(1-.9**i))/(np.sqrt(v[q]/(1-.999**i))+1e-9)
        show(f"mean slope, trace {l}",W@tr(U))
else:
    N=150000; Le=np.zeros((n,M)); s=np.einsum('nij,nj->ni',H,rng.normal(size=(n,M)))
    mm=lambda A,x:np.einsum('nij,nj->ni',A,x); mt=lambda A,x:np.einsum('nij,ni->nj',A,x)
    st={}
    for l in (0,1): st[l]=[rng.normal(size=(n,M,r))*.1,rng.normal(size=(n,M,r))*.1,np.zeros((n,M)),np.zeros(n)]
    for t in range(1,N+1):
        s2=mm(C,s)+rng.normal(size=(n,M)); y=mm(R,s)
        for l,z in st.items():
            W,U,ev,b=z; ev*=G*l; ev+=s; d=y+G*mm(W,mt(U,s2))-mm(W,mt(U,s)); gW=d[:,:,None]*mt(U,ev)[:,None,:]; gU=ev[:,:,None]*mt(W,d)[:,None,:]
            b+=(gW**2).sum((1,2))+(gU**2).sum((1,2)); k=(1/np.sqrt(b))[:,None,None]; W+=k*gW; U+=k*gU
        s=s2
        if t in (5000,50000,N):
            for l,z in st.items(): show(f"lived {t} rows, trace {l}",z[0]@tr(z[1]))

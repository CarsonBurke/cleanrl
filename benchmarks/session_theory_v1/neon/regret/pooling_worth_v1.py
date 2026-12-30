"""Is the noise of whole-return credit avoidable, and by what?  Bodies of self_made_answers_v1 (8 numbers seen, keep 2).
Closed-form fits on the same lived rows, each then cut to its best 2 directions with the rows' own spread:
 pooled : solves the one-step equation on the FULL state (what follows a state is pooled over all visits; M x M sums)
 whole  : regression on the whole later pay (trace 1; the same M x M sums, no use of the state's sufficiency)
 blind k: pooled fit when the last k of the 8 numbers are never seen (state no longer enough); same for whole.
Score: share of the best 2 directions' forecast.   Usage: pooling_worth_v1.py G"""
import sys, numpy as np
G=float(sys.argv[1]); M,r,n=8,2,200; rng=np.random.default_rng(1); I=np.eye(M); tr=lambda A:A.transpose(0,2,1)
C=rng.normal(size=(n,M,M)); C*=(rng.uniform(.5,.97,n)/np.abs(np.linalg.eigvals(C)).max(1))[:,None,None]
R=rng.normal(size=(n,M,M))/np.sqrt(M); S=np.tile(I,(n,1,1)); A=C.copy()
for _ in range(12): S=S+A@S@tr(A); A=A@A
Vs=R@np.linalg.inv(I-G*C)
def cut(T,S):
    e,E=np.linalg.eigh(S); e=np.maximum(e,1e-9); h=E*np.sqrt(e)[:,None,:]; U,s,Vt=np.linalg.svd(T@h,full_matrices=False)
    return U[:,:,:r]@(U[:,:,:r].transpose(0,2,1)@T)
def share(T,o):                                                       # o seen numbers; ceiling = best 2 directions given only those
    Soo=S[:,:o,:o]; Vo=Vs@S[:,:,:o]@np.linalg.inv(Soo); e,E=np.linalg.eigh(Soo); h=E*np.sqrt(e)[:,None,:]
    b=((Vo@h)**2).sum((1,2)); return (b-(((T-Vo)@h)**2).sum((1,2)))/(np.linalg.svd(Vo@h,compute_uv=False)[:,:r]**2).sum(1)
e0,E0=np.linalg.eigh(S); s=np.einsum('nij,nj,nj->ni',E0,np.sqrt(e0),rng.normal(size=(n,M))); ev=np.zeros((n,M)); Z=np.zeros
A0,A1,B0,B1,SS=[Z((n,M,M)) for _ in range(5)]
op=lambda a,b:a[:,:,None]*b[:,None,:]
for t in range(1,50001):
    s2=np.einsum('nij,nj->ni',C,s)+rng.normal(size=(n,M)); y=np.einsum('nij,nj->ni',R,s); ev=G*ev+s; d=s-G*s2
    A0+=op(s,d); A1+=op(ev,d); B0+=op(s,y); B1+=op(ev,y); SS+=op(s,s); s=s2
    if t in (200,1000,5000,50000):
        for o in (8,7,4):
            q=[]
            for a,b in ((A0,B0),(A1,B1)):
                x=share(cut(tr(np.linalg.solve(a[:,:o,:o],b[:,:o])),SS[:,:o,:o]/t),o); q.append(f"median {np.median(x):.3f} tenth worst {np.quantile(x,.1):.3f}")
            print(f"g {G} rows {t} sees {o} of 8: pooled {q[0]} | whole {q[1]}",flush=True)

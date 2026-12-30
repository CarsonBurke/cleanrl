"""333: learn M unknown gains from running totals of pay and acts, with a hidden store that delays pay (range B).  No rate, no noise, no discount.
Pay = g_i a - a^2/2 + H_before - H_after, i = what is seen.  Read w = least squares of cumulative (pay + a^2/2) on cumulative acts, act a = w_i in [1,2].
Store: H = clip(d.S, +-B/2), d the part of g that differs between situations, i.e. it hides exactly the difference.  Prints summed loss."""
import numpy as np
def life(M,T,seq,B=1.,seed=1):
    r=np.random.default_rng(seed); d=r.uniform(-.2,.2,M); d-=d.mean(); g=1.5+d; S=np.zeros(M); A=np.zeros((M,M)); b=np.zeros(M); H=P=loss=0.; w=np.ones(M); out=[]
    for t in range(T):
        i=seq[t]; a=w[i]; S[i]+=a; Hn=np.clip(d@S,-B/2,B/2); P+=g[i]*a+H-Hn; H=Hn; loss+=(g[i]-a)**2/2; A+=np.outer(S,S); b+=S*P
        w=np.clip(np.linalg.lstsq(A,b,rcond=1e-13)[0],1,2)
        if t+1 in (300,3000,T): out.append(loss)
    return out
if __name__=="__main__":
    T=30000
    for M in (2,8):
        for n,f in (("in turn",lambda r:np.arange(T)%M),("by chance",lambda r:r.integers(0,M,T))):
            x=np.array([life(M,T,f(np.random.default_rng(100+s)),seed=s) for s in range(4)]); print(f"M {M} visits {n}: loss at 300/3000/{T} mean",x.mean(0).round(2),"worst",x.max(0).round(2),flush=True)

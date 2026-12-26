"""Chances under the lived-episode rule on recorded lives: critic's units |C^-1 S|^2 against basis-free S'C^-1 S; hold of the top episode; what of the start is left; what leaving out broken episodes drops."""
import glob,numpy as np
from concurrent.futures import ProcessPoolExecutor
P=1
def one(f):
    x=np.load(f,mmap_mode="r");n=min(len(x),500000);ch=np.asarray(x["change"][:n]).astype(float);ep=np.asarray(x["episode"][:n]);br=np.asarray(x["broke"][:n])
    cut=np.r_[0,np.flatnonzero(np.diff(ep))+1,n];sp=[(a,b) for a,b in zip(cut,cut[1:]) if ep[a]>=0];L=[f.split("stack_")[1].split("__")[0]]
    for T in(25000,50000,100000,200000,300000,500000):
        s=[(a,b) for a,b in sp if b<=T];ok=[(a,b) for a,b in s if not br[a:b].any()];bad=[(a,b) for a,b in s if br[a:b].any()]
        if not ok:continue
        K=np.concatenate([np.arange(a,b) for a,b in ok]);X=ch[K];z=np.sqrt((X**2).mean(0));C=X.T@X/len(X)/np.outer(z,z);S=np.stack([ch[a:b].sum(0) for a,b in ok])/z;m=S@np.linalg.inv(C)
        qc=(m**2).sum(1);qf=(m*S).sum(1);u=m/np.sqrt(qc)[:,None];pc,pf=qc/qc.sum(),qf/qf.sum();first=np.array([b<=25000 for a,b in ok])
        ev=np.linalg.eigvalsh(C);r=lambda v:np.argsort(np.argsort(v))
        g=lambda p:f"top {p.max():.2f} n {1/(p**2).sum():5.1f} fwd {p@(u[:,P]>0):.2f} pitch {p@u[:,P]**2:.2f} dirs {1/(((u*p[:,None]).T@u)**2).sum():.2f} notpitch {p@(u[:,P]**2<.5):.3f} start {p[first].sum():.4f}"
        turn=lambda e:max((abs(ch[a:b,P].sum())/2/np.pi for a,b in e),default=0)
        perstep=lambda e:np.mean([abs(ch[a:b,P].sum())/(b-a)*1000/2/np.pi for a,b in e]) if e else 0
        L.append(f" {T//1000:4}k ep {len(ok):3} broke {len(bad):3} | critic {g(pc)} | free {g(pf)} | rank corr {np.corrcoef(r(qc),r(qf))[0,1]:.2f} moved {abs(pc-pf).sum()/2:.2f} | eig {ev[0]:.3f}..{ev[-1]:.2f} | most turns ok {turn(ok):.1f} bad {turn(bad):.1f} per 1000 acts {perstep(ok):.1f} {perstep(bad):.1f}")
    return "\n".join(L)
if __name__=="__main__":
    fs=sorted(glob.glob("runs/HalfCheetah-v4__td7_practice_stack_v5_*/steps.npy"))+sorted(glob.glob("runs/HalfCheetah-v4__td7_practice_stack_v4_apart_[12]*/steps.npy"))
    with ProcessPoolExecutor(4) as p:
        for l in p.map(one,fs):print(l,flush=True)

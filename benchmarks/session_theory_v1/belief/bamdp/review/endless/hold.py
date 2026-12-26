"""How fast the lived rule closes: expected picks from the first 25k acts, of backward and of not-mostly-pitch wants after T; growth of the total weight; is it one want."""
import glob,numpy as np
from concurrent.futures import ProcessPoolExecutor
P=1
def one(f):
    x=np.load(f,mmap_mode="r");n=min(len(x),500000);ch=np.asarray(x["change"][:n]).astype(float);ep=np.asarray(x["episode"][:n]);br=np.asarray(x["broke"][:n])
    cut=np.r_[0,np.flatnonzero(np.diff(ep))+1,n];sp=list(zip(cut,cut[1:]));zero=[(int(a),int(b-a),int(ep[a]),bool(br[a-1])) for a,b in sp if (ch[a:b].sum(0)==0).all()]
    ok=[(a,b) for a,b in sp if not br[a:b].any() and (ch[a:b].sum(0)!=0).any()]
    G=np.zeros((17,17));sq=np.zeros(17);N=0;S=[];ends=[];rows=[];us={}
    for a,b in ok:
        X=ch[a:b];G+=X.T@X;N+=b-a;S.append(X.sum(0));ends.append(b)
        if b<25000:continue
        z=np.sqrt(np.diag(G)/N);m=np.array(S)/z@np.linalg.inv(G/N/np.outer(z,z));q=(m**2).sum(1);p=q/q.sum();u=m/np.sqrt(q)[:,None];e=np.array(ends)
        rows.append((b,(b-a)/100*.5,p[e<=25000].sum(),p[u[:,P]<0].sum(),p[u[:,P]**2<.5].sum(),q.sum()))
        for T in(50000,100000,200000,500000):
            if b<=T:us[T]=(p[:,None]*u).sum(0)
    r=np.array(rows);d=r[:,1];out=[f.split("stack_")[1].split("__")[0]+f" zero-change episodes {zero[:3]} of {len(zero)}"]
    for T in(50000,100000,200000):
        k=r[:,0]>T;out.append(f"  after {T//1000}k: drawn wants {d[k].sum():.0f}, of them from first 25k {(d*r[:,2])[k].sum():.3g}, backward {(d*r[:,3])[k].sum():.3g}, not mostly pitch {(d*r[:,4])[k].sum():.3g}")
    w=lambda T:r[r[:,0]<=T][-1,5];out.append("  total weight 25k,50k,100k,200k,500k: "+" ".join(f"{w(T):.3g}" for T in(25000,50000,100000,200000,500000)))
    out.append("  mean want length "+" ".join(f"{T//1000}k {np.linalg.norm(v):.2f}" for T,v in us.items())+"; cos to that at 500k "+" ".join(f"{v@us[500000]/np.linalg.norm(v)/np.linalg.norm(us[500000]):.2f}" for v in us.values())+"; at 500k largest weights "+" ".join(f"{i}:{us[500000][i]:.2f}" for i in np.argsort(-abs(us[500000]))[:4]))
    return "\n".join(out)
if __name__=="__main__":
    fs=sorted(glob.glob("runs/HalfCheetah-v4__td7_practice_stack_v5_*/steps.npy"))+sorted(glob.glob("runs/HalfCheetah-v4__td7_practice_stack_v4_apart_*/steps.npy"))
    with ProcessPoolExecutor(4) as p:
        for l in p.map(one,fs):print(l,flush=True)

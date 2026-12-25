"""DIAGNOSTIC, not part of the method. Catch simulator breaks in the saved v3 policies: warnings, qpos before/after, pay, and huge steps WITHOUT a warning. CPU, measurement only."""
import sys,glob,numpy as np,torch,mujoco,gymnasium as gym,importlib.util
sys.path.insert(0,"."); torch.set_num_threads(1)
s=importlib.util.spec_from_file_location("t","cleanrl/td7/selves/td7_practice_value_v3.py"); T=importlib.util.module_from_spec(s); sys.modules["t"]=T; s.loader.exec_module(T)
D=glob.glob("runs/*practice_value_v3_full__1__*")[0]; N=int(sys.argv[2]) if len(sys.argv)>2 else 100
W=[int(mujoco.mjtWarning.mjWARN_BADQPOS),int(mujoco.mjtWarning.mjWARN_BADQVEL),int(mujoco.mjtWarning.mjWARN_BADQACC)]
envs=[gym.make("HalfCheetah-v4").unwrapped for _ in range(N)]
def run(step,name,want,noisy):
    sv=torch.load(f"{D}/pay_{step}.cleanrl_model",map_location="cpu",weights_only=False); sense=T.make_sense(sv["positions"])
    E=T.Encoder(25,6); A=T.Actor(25,6,18,state_dependent=True); E.load_state_dict(sv["fixed_encoder"]); A.load_state_dict(sv["actor"]); P=T.HostPolicy(E,A); P.refresh(); scale=sv["change_scale"].cpu().numpy()
    rng=np.random.default_rng(int(step)); obs=np.stack([e.reset(seed=9000+i)[0] for i,e in enumerate(envs)]); H=1000; w=np.repeat(want[None].astype(np.float32),N,0)
    pay=np.zeros((H,N)); warn=np.zeros((H,N,3),int); qp=np.zeros((H+1,N,9)); qv=np.zeros((H+1,N)); felt=np.zeros((H,N)); en=np.zeros((H,N))
    qp[0]=[e.data.qpos for e in envs]; qv[0]=[abs(e.data.qvel).max() for e in envs]
    for t in range(H):
        mu,ls=P(sense(obs),w); a=np.clip(mu+noisy*np.exp(ls)*rng.standard_normal(mu.shape),-1,1)
        for i,e in enumerate(envs):
            o,r,_,_,_=e.step(a[i]); d=e.data
            for j,k in enumerate(W): warn[t,i,j]=d.warning[k].number; d.warning[k].number=0
            pay[t,i]=r; felt[t,i]=np.abs((o-obs[i])*scale).max(); obs[i]=o; qp[t+1,i]=d.qpos; qv[t+1,i]=abs(d.qvel).max()
    w_=warn.sum(2)>0; ret=pay.sum(0); br=w_.any(0); normal=np.abs(pay)<100
    print(f"\n== {step} {name} noisy={noisy}: episodes {N}, return mean {ret.mean():.0f} median {np.median(ret):.0f} min {ret.min():.0f} max {ret.max():.0f}")
    print(f"  broken episodes {br.sum()}, broken steps {w_.sum()} (qpos/qvel/qacc {warn.sum((0,1)).tolist()}); |pay|>100 steps {(~normal).sum()} in {(~normal).any(0).sum()} episodes, of which warned {(w_&~normal).sum()}; warned with |pay|<100: {(w_&normal).sum()}")
    print(f"  pay per step: median {np.median(pay):.1f} 99.9% {np.percentile(pay,99.9):.1f} | felt change max: median {np.median(felt):.1f}, unwarned max {felt[~w_].max():.3g}, warned max {(felt[w_].max() if w_.any() else 0):.3g}; speed unwarned 99.9% {np.percentile(qv[1:][~w_],99.9):.0f} max {qv[1:][~w_].max():.3g}")
    for lim in (200,1e3,1e4,1e6): print(f"  unwarned steps with speed>{lim:.0f}: {((qv[1:]>lim)&~w_).sum()} in {((qv[1:]>lim)&~w_).any(0).sum()} episodes (of these broken later: {(((qv[1:]>lim)&~w_).any(0)&br).sum()})",end="")
    print(f"\n  unbroken episodes return mean {ret[~br].mean():.0f}, broken {ret[br].mean() if br.any() else float('nan'):.0f}; z range {qp[:,:,1].min():.3g}..{qp[:,:,1].max():.3g}")
    ev=[(t,i) for t,i in zip(*np.nonzero(w_))][:4]
    ev+=[(t,i) for t,i in zip(*np.nonzero(~normal&~w_)) if not any(j==i for _,j in ev)][:3]
    for t,i in ev:
        print(f"  event ep{i} t={t} warned={bool(w_[t,i])} qpos before {np.round(qp[t,i,:3],2).tolist()} after {np.round(qp[t+1,i,:3],2).tolist()}")
        print("     step:pay/speed/felt "+" ".join(f"{u-t:+d}:{pay[u,i]:.4g}/{qv[u+1,i]:.3g}/{felt[u,i]:.3g}" for u in range(max(0,t-6),min(H,t+4))))
    sys.stdout.flush(); np.savez_compressed(f"/var/tmp/practice/breaks_{step}_{name}_{noisy}.npz",pay=pay,warn=warn,qpos=qp,speed=qv,felt=felt)
e=np.eye(18)
for step in sys.argv[1].split(","):
    for name,w in (("pay",e[0]),("mix45",(e[0]+e[2])*.5**.5),("pitch",e[2])): run(step,name,w,1)
    run(step,"pay",e[0],0)

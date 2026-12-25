"""What does a simulator break cost, at each horizon and in the benchmark, against what faster rolling earns? Pay self of saved checkpoints, from rest.
Learner's view: a break ends the life, so a self paying g per step with break chance h per step is worth about g / (1 - gamma (1 - h)).
Benchmark's view: the episode is not ended. MuJoCo puts the body back at x = 0, so the step pays minus the distance covered, and the episode goes on.
usage: python break_price.py RUN STEPS(,) [EPISODES] [pay|leader]"""
import sys,glob,numpy as np,torch,gymnasium as gym,importlib.util
sys.path.insert(0,"."); torch.set_num_threads(2)
s=importlib.util.spec_from_file_location("t","cleanrl/td7/selves/td7_practice_value_v5.py"); T=importlib.util.module_from_spec(s); sys.modules["t"]=T; s.loader.exec_module(T)
D=glob.glob(f"runs/*{sys.argv[1]}__1__*")[0]; KIND=sys.argv[4] if len(sys.argv)>4 else "pay"; N=int(sys.argv[3]) if len(sys.argv)>3 else 100; envs=[gym.make("HalfCheetah-v4") for _ in range(N)]; [v.reset(seed=7000+i) for i,v in enumerate(envs)]; W=[T.Breaks(v) for v in envs]; H=1000
for st in sys.argv[2].split(","):
    sv=torch.load(f"{D}/{KIND}_{st}.cleanrl_model",map_location="cpu",weights_only=False); sense=T.make_sense(sv["positions"]); E=T.Encoder(25,6);A=T.Actor(25,6,18,state_dependent=True); E.load_state_dict(sv["fixed_encoder"]);A.load_state_dict(sv["actor"]); P=T.HostPolicy(E,A);P.refresh(); w=np.repeat(np.asarray(sv["want"],dtype=np.float32)[None],N,0)
    for lab in ("noiseless","noisy"):
        rng=np.random.default_rng(1); o=np.stack([v.reset()[0] for v in envs]); [b.reset() for b in W]; r=np.zeros((H,N)); br=np.zeros((H,N),bool); p0=o[:,1].copy()
        for t in range(H):
            m,l=P(sense(o),w); a=m if lab=="noiseless" else np.clip(m+np.exp(l)*rng.standard_normal(m.shape),-1,1); x=[v.step(b) for v,b in zip(envs,a)]; o=np.stack([b[0] for b in x]); r[t]=[b[1] for b in x]; br[t]=[b.step(c) for b,c in zip(W,a)]
        first=np.where(br.any(0),br.argmax(0),H); alive=np.arange(H)[:,None]<first; rate=lambda a,b:r[a:b][alive[a:b]].mean(); hz=lambda a,b:(br[a:b]&(np.arange(a,b)[:,None]==first)).sum()/max(alive[a:b].sum(),1); ok=first==H; raw=r.sum(0); kept=np.where(alive,r,0).sum(0); g,h=rate(200,H),hz(200,H); boot=[ (lambda i:(br[200:,i]&(np.arange(200,H)[:,None]==first[i])).sum()/max(alive[200:,i].sum(),1))(rng.integers(0,N,N)) for _ in range(300)]
        print(f"{KIND} {int(st)//1000}k {lab:9s} broken {(~ok).sum():3d}/{N} | hazard {h*1e4:5.2f}e-4 per step (95% {np.percentile(boot,2.5)*1e4:.1f}-{np.percentile(boot,97.5)*1e4:.1f}) | pay/step after 200, before any break {g:.2f} | raw score {raw.mean():6.0f} +- {raw.std(ddof=1)/N**.5:.0f} (unbroken {raw[ok].mean() if ok.any() else np.nan:6.0f}, broken {raw[~ok].mean() if (~ok).any() else np.nan:6.0f}); ended at the break {kept.mean():6.0f} +- {kept.std(ddof=1)/N**.5:.0f} | worth g/(1-gamma(1-h)):  "+"  ".join(f"{x}: {g/(1-x*(1-h)):.0f} (no breaks {g/(1-x):.0f})" for x in (.99,.995,.998,.999)),flush=True)
        if (~ok).any(): i=np.flatnonzero(~ok); print("    first break at step",np.percentile(first[i],[10,50,90]).round(),"| pay up to it",kept[i].mean().round(),"| pay from it on, raw",(raw-kept)[i].mean().round(),"median",np.median((raw-kept)[i]).round(),"| later breaks per broken episode",(br[:,i].sum(0)-1).mean().round(1),flush=True)

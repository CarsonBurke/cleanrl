"""DIAGNOSTIC, not part of the method (starts from chosen simulator states). Where does the paid critic's error on a self come from?
Along a self's own noiseless trajectory, critic(s0) - true discounted pay = sum_t gamma^t delta_t exactly, and each delta_t splits into
  fit     critic(s,a) minus the target it is trained on         (lag, too little data, function approximation)
  min     the target's min of the two critics, against their mean
  noise   the target's policy smoothing noise (sd 0.2, clipped at 0.5)
  become  the target's option to go on as another drawn self
usage: python decompose.py RUN STEPS(,) [TRAINER]"""
import sys,glob,json,numpy as np,torch,gymnasium as gym,importlib.util
sys.path.insert(0,"."); torch.set_num_threads(2)
s=importlib.util.spec_from_file_location("t",sys.argv[3] if len(sys.argv)>3 else "cleanrl/td7/selves/td7_practice_value_v4.py"); T=importlib.util.module_from_spec(s); sys.modules["t"]=T; s.loader.exec_module(T)
D=glob.glob(f"runs/*{sys.argv[1]}__1__*")[0]; N,H,K,G=40,600,8,.99; envs=[gym.make("HalfCheetah-v4").unwrapped for _ in range(N)]; e=np.eye(18)
plans=[json.loads(l) for l in open(D+"/plan.jsonl")]
MEAN='min(1)[0], judge(psi2, q)' not in open(T.__file__).read(); low=(lambda y:y.mean(1)) if MEAN else (lambda y:y.min(1)[0])  # v7 on: targets use the mean of the twins, so the 'min' part is 0
for st in sys.argv[2].split(","):
    sv=torch.load(f"{D}/pay_{st}.cleanrl_model",map_location="cpu",weights_only=False); sense=T.make_sense(sv["positions"]); g=torch.Generator().manual_seed(0); rng=np.random.default_rng(0)
    E=T.Encoder(25,6);A=T.Actor(25,6,18,state_dependent=True);C=T.TwinCritic(25,6,18); E.load_state_dict(sv["fixed_encoder"]);A.load_state_dict(sv["actor"]);C.load_state_dict(sv["critic"])
    share=np.array(min(plans,key=lambda p:abs(p["step"]-int(st)))["share"])
    def draw(n):  # wants as the trainer draws them
        u=rng.random((3,n)); an=(u[0]<.5)*np.minimum(2*u[1],1)*np.pi/2; r=np.searchsorted(np.cumsum(share),u[2]*share.sum()).clip(max=33); w=np.zeros((n,18)); w[:,0]=np.where(an<np.pi/2,np.cos(an),0); w[np.arange(n),1+r%17]=np.sin(an)*np.where(r<17,1,-1); return torch.tensor(w).float()
    @torch.no_grad()
    def act(o,W): x=torch.tensor(sense(o)).float(); z=E.zs(x); return x,z,A(x,z,W)[0]
    @torch.no_grad()
    def psi(x,z,a,W): return C(x,a,E.zsa(z,a),z,W)
    o=np.stack([v.reset(seed=6000+i)[0] for i,v in enumerate(envs)]); snap=lambda:[(v.data.qpos.copy(),v.data.qvel.copy(),v.data.qacc_warmstart.copy()) for v in envs]; rest=snap()
    W0=torch.tensor(e[0]).float().expand(N,-1)
    for t in range(150): o=np.stack([v.step(a)[0] for v,a in zip(envs,act(o,W0)[2].numpy())])
    run=snap()
    for lab,S in (("rest",rest),("running",run)):
        for ang in (0,45,90):
            w=np.cos(np.radians(ang))*e[0]+np.sin(np.radians(ang))*e[2]; W=torch.tensor(w).float().expand(N,-1); WK=W.repeat_interleave(K,0)
            for v,(p,q,ws) in zip(envs,S): v.set_state(p,q); v.data.qacc_warmstart[:]=ws
            o=np.stack([v._get_obs() for v in envs]); part=np.zeros((4,H,N)); R=np.zeros((H,N)); gap=np.zeros((H,N)); beco=0.; x,z,a=act(o,W); q=psi(x,z,a,W)[:,:,0]; q0=q
            for t in range(H):
                out=[v.step(b) for v,b in zip(envs,a.numpy())]; o=np.stack([b[0] for b in out]); r=torch.tensor([b[1] for b in out]).float(); R[t]=r
                x2,z2,a2=act(o,W); q2=psi(x2,z2,a2,W)[:,:,0]
                eps=(torch.randn(N*K,6,generator=g)*.2).clamp(-.5,.5); X,Z=x2.repeat_interleave(K,0),z2.repeat_interleave(K,0)
                stay=psi(X,Z,(a2.repeat_interleave(K,0)+eps).clamp(-1,1),WK); O=draw(N*K)
                with torch.no_grad(): ao=A(X,Z,O)[0]
                turn=psi(X,Z,(ao+eps).clamp(-1,1),O); b=low(T.judge(turn,WK))>low(T.judge(stay,WK))
                mstay=low(stay[:,:,0]); mch=torch.where(b,low(turn[:,:,0]),mstay); beco+=b.float().mean().item()/H
                mean=lambda y:y.view(N,K).mean(1)
                part[1,t]=G*(low(q2)-q2.mean(1)); part[2,t]=G*(mean(mstay)-low(q2)); part[3,t]=G*(mean(mch)-mean(mstay)); part[0,t]=q.mean(1)-r-G*mean(mch); gap[t]=(q[:,0]-q[:,1]).abs()
                a,q,x=a2,q2,x2
            d=G**np.arange(H)[:,None]; ret=(d*R).sum(0); c=(d*part).sum(1) if False else (d[None]*part).sum(1); se=lambda y:y.std(ddof=1)/N**.5
            early=(d[None,:100]*part[:,:100]).sum(1).mean(1); tail=G**H*q.mean(1).numpy()
            print(f"{int(st)//1000}k from {lab:7s} angle {ang:2d}: critic mean {q0.mean():5.0f} min {q0.min(1)[0].mean():5.0f} true {ret.mean():5.0f} | error {q0.mean()-ret.mean():+5.0f} = fit {c[0].mean():+5.0f}±{se(c[0]):.0f} min {c[1].mean():+5.0f} noise {c[2].mean():+5.0f} become {c[3].mean():+5.0f} tail {tail.mean():+.1f} | of which first 100 steps: fit {early[0]:+.0f} min {early[1]:+.0f} noise {early[2]:+.0f} become {early[3]:+.0f} | |Q1-Q2| first 100 {gap[:100].mean():.1f}, later {gap[200:].mean():.1f}; becomes another {beco:.2f}",flush=True)

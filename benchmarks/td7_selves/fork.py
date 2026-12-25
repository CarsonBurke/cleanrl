"""DIAGNOSTIC, not part of the method. What limits a sustained want on its way to level pay? A learner is restarted from v5's saved 300k networks (rolling
turns but pays 5k) with fresh optimizers and 200k steps lived by its 200k and 300k policies, then lives 60k more under one change at a time. The body always
starts from the normal reset. The practice allocation is frozen at v5's 300k plan, so the planner plays no part.
  base     half of life for pay; practice half bare, half on the ray to pay; one update per step; v5's critic
  updates  two updates per step
  data     all of life is practice (twice the practice data); the batches keep their mixture of wants
  mixed    practice only on the ray to pay, lived and in the batches, no bare wants
  nodata   no new steps enter replay: updates alone
  critic   v8's critic (mean of twins, targets copied every 50)
  mean     v7's critic (mean of twins, targets copied every 250)
  third    +pitch gets 0.3 of practice, the other three free wants (-pitch, height up and down) the rest, as the target rule would have it
usage: python fork.py ARMS(,) SEEDS(,)"""
import sys,glob,json,os,time,numpy as np,torch,gymnasium as gym,importlib.util
sys.path.insert(0,"."); torch.set_num_threads(2)
def mod(v): s=importlib.util.spec_from_file_location(f"t{v}",f"cleanrl/td7/selves/td7_practice_value_v{v}.py"); m=importlib.util.module_from_spec(s); sys.modules[f"t{v}"]=m; s.loader.exec_module(m); return m
T,T7,T8=mod(5),mod(7),mod(8); T.configure_runtime(); D=glob.glob("runs/*practice_value_v5__1__*")[0]; dev=torch.device("cuda"); plans=[json.loads(l) for l in open(D+"/plan.jsonl")]
share=lambda st:np.array(min(plans,key=lambda p:abs(p["step"]-st))["share"]); norm=lambda x:x/x.sum(); ck=lambda st:torch.load(f"{D}/pay_{st}.cleanrl_model",map_location="cpu",weights_only=False)
START,LIVE,MAKE=300000,60000,100000; sense=T.make_sense(ck(START)["positions"]); e=np.eye(18,dtype=np.float32); ANG=(0,30,45,60,90)
WE=np.repeat(np.stack([np.cos(np.radians(a))*e[0]*(a<90)+np.sin(np.radians(a))*e[2] for a in ANG]).astype(np.float32),8,0)
def want(rng,sh,arm):
    w,r=T.draw_want(rng,17,True,sh)
    while (arm=="data" and w[0]==1) or (arm=="mixed" and w[0]==0): w,r=T.draw_want(rng,17,True,sh)
    return w
def past():  # the same 200k steps for every arm and seed
    f="/var/tmp/practice/fork_past.npy"
    if os.path.exists(f): return np.load(f)
    rng=np.random.default_rng(0); envs=[gym.make("HalfCheetah-v4").unwrapped for _ in range(50)]; R=[]
    for st in (200000,300000):
        sv=ck(st); E=T.Encoder(25,6);A=T.Actor(25,6,18,state_dependent=True); E.load_state_dict(sv["fixed_encoder"]);A.load_state_dict(sv["actor"]); P=T.HostPolicy(E,A);P.refresh(); sh=norm(share(st))
        for k in range(MAKE//50000):
            o=np.stack([v.reset(seed=int(rng.integers(1<<30)))[0] for v in envs]); W=np.stack([want(rng,sh,"") for _ in envs])
            for t in range(1000):
                for i in np.flatnonzero(rng.random(50)<.01): W[i]=want(rng,sh,"")
                x=sense(o); m,l=P(x,W); a=np.clip(m+np.exp(l)*rng.standard_normal(m.shape),-1,1).astype(np.float32); out=[v.step(b) for v,b in zip(envs,a)]; o2=np.stack([b[0] for b in out]); R.append(np.concatenate([x,a,sense(o2),o2-o,np.array([[b[1],1.] for b in out])],1).astype(np.float32)); o=o2
    R=np.concatenate(R); np.save(f+f".{os.getpid()}.npy",R); os.replace(f+f".{os.getpid()}.npy",f); return R
class Log:  # the trainer's writer, unused here
    def add_scalar(s,*a): pass
def run(arm,seed):
    M={"critic":T8,"mean":T7}.get(arm,T); args=M.Args(); torch.manual_seed(seed); rng=np.random.default_rng(seed); C=M.TD7Agent
    if arm=="mixed":
        class C(M.TD7Agent):
            def _draw_wants(s,n):  # practice half of the batch as before, every angle on the ray, none bare
                u=torch.rand(3,n,device=s.device); an=(u[0]<.5).float()*u[1]*np.pi/2; r=torch.searchsorted(s.allocation,u[2]*s.allocation[-1]).clamp(max=33); w=torch.zeros(n,18,device=s.device); w[:,0]=an.cos(); return w.scatter(1,(1+r%17).unsqueeze(1),(an.sin()*torch.where(r<17,1.,-1.)).unsqueeze(1))
    g=C(25,6,17,1000,args,dev,Log()); sv=ck(START); sh=norm(share(START))
    if arm=="third": sh=np.zeros(34); sh[[1,0,17,18]]=.3,.7/3,.7/3,.7/3
    g.set_allocation(sh)
    with torch.no_grad():
        for n,src in (("actor","actor"),("actor_target","actor"),("critic","critic"),("critic_target","critic"),("encoder","encoder"),("fixed_encoder","fixed_encoder"),("fixed_encoder_target","fixed_encoder")): getattr(g,n).load_state_dict(sv[src])
        g.log_alpha.fill_(-3.7); R=torch.tensor(past(),device=dev); n=len(R); g.storage[:n]=R; g.priority[:n]=1.; g.ptr=g.size=n; g.last.fill_(n-1); s=31+25; g.change_scale.copy_(sv["change_scale"])
        for x,y in ((g.running_max,2100.),(g.max_target,2100.),(g.running_min,-2010.),(g.min_target,-2010.)): x.fill_(y)
    g.policy.refresh(); env=gym.make("HalfCheetah-v4"); env.reset(seed=seed); br=T.Breaks(env); ev=[gym.make("HalfCheetah-v4") for _ in WE]; [v.reset(seed=900+i) for i,v in enumerate(ev)]; eb=[T.Breaks(v) for v in ev]; t0=time.time(); out=[]
    for ep in range(LIVE//1000+1):
        if ep%10==0:
            p,c,_,b=T.evaluate(g.policy,sense,ev,eb,WE,1.); p,tu,b=p.reshape(len(ANG),8).mean(1),c[:,1].reshape(len(ANG),8).mean(1)/6.283,b.reshape(len(ANG),8).sum(1); out.append(np.r_[p,tu]); print(f"{arm:8s} seed {seed} +{ep:2d}k  pay at angle "+"  ".join(f"{a}: {x:6.0f} ({y:4.0f} turns{', broke '+str(k) if k else ''})" for a,x,y,k in zip(ANG,p,tu,b)),f" {time.time()-t0:.0f}s",flush=True)
        if arm!="nodata":
            o,_=env.reset(); br.reset(); w=want(rng,sh,arm)
            for t in range(1000):
                if rng.random()<.01: w=want(rng,sh,arm)
                x=sense(o); a=g.select_action(x,w,rng); o2,r,*_=env.step(a); 
                if br.step(a): g.stage(x,a,x,0.,0.,1.); break
                g.stage(x,a,sense(o2),o2-o,r,0.); o=o2
            g.flush()
        g.train_burst(2000 if arm=="updates" else 1000)
    return np.array(out)
if __name__=="__main__":
    for seed in map(int,sys.argv[2].split(",")):
        for arm in sys.argv[1].split(","): run(arm,seed); torch.cuda.empty_cache()

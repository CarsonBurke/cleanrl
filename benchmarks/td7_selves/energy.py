"""DIAGNOSTIC, not part of the method. Does manufactured energy (dE - motor work, exact because torque is constant over a step) separate broken steps from healthy ones? CPU, measurement only."""
import sys,glob,numpy as np,torch,mujoco,gymnasium as gym,importlib.util
sys.path.insert(0,"."); torch.set_num_threads(1)
s=importlib.util.spec_from_file_location("t","cleanrl/td7/selves/td7_practice_value_v3.py"); T=importlib.util.module_from_spec(s); sys.modules["t"]=T; s.loader.exec_module(T)
D=glob.glob("runs/*practice_value_v3_full__1__*")[0]; N=int(sys.argv[1])
W=[int(getattr(mujoco.mjtWarning,"mjWARN_"+k)) for k in ("BADQPOS","BADQVEL","BADQACC")]
envs=[gym.make("HalfCheetah-v4").unwrapped for _ in range(N)]; m=envs[0].model; me=gym.make('HalfCheetah-v4').unwrapped.model; me.opt.enableflags|=mujoco.mjtEnableBit.mjENBL_ENERGY; scratch=mujoco.MjData(me); gear=m.actuator_gear[:,0]
def energy(d):
    scratch.qpos[:]=d.qpos; scratch.qvel[:]=d.qvel; mujoco.mj_forward(me,scratch); return scratch.energy.copy()
def run(step,name,want,noisy):
    rng=np.random.default_rng(int(step)+1); H=1000
    if step!="0":
        sv=torch.load(f"{D}/pay_{step}.cleanrl_model",map_location="cpu",weights_only=False); sense=T.make_sense(sv["positions"])
        E=T.Encoder(25,6); A=T.Actor(25,6,18,state_dependent=True); E.load_state_dict(sv["fixed_encoder"]); A.load_state_dict(sv["actor"]); P=T.HostPolicy(E,A); P.refresh(); scale=sv["change_scale"].cpu().numpy(); last[0]=scale
    else: scale=np.ones(17)
    obs=np.stack([e.reset(seed=9000+i)[0] for i,e in enumerate(envs)]); w=np.repeat(want[None].astype(np.float32),N,0)
    en=np.array([energy(e.data) for e in envs]); pay,warn,felt,made,ke,wk=[np.zeros((H,N)) for _ in range(6)]
    for t in range(H):
        if step=="0": a=rng.uniform(-1,1,(N,6))
        else: mu,ls=P(sense(obs),w); a=np.clip(mu+noisy*np.exp(ls)*rng.standard_normal(mu.shape),-1,1)
        for i,e in enumerate(envs):
            d=e.data; q=d.qpos[3:].copy(); o,r,*_=e.step(a[i])
            for k in W: warn[t,i]+=d.warning[k].number; d.warning[k].number=0
            n=energy(d); work=gear*a[i]*(d.qpos[3:]-q)
            made[t,i]=n.sum()-en[i].sum()-work.sum(); ke[t,i]=en[i,1]; wk[t,i]=np.abs(work).sum(); en[i]=n
            pay[t,i]=r; felt[t,i]=np.abs((o-obs[i])*scale).max(); obs[i]=o
    b=warn>0; dead=np.cumsum(b,0)>0; r=made/(ke+wk+1e-9)
    print(f"\n== {step} {name} noisy={noisy} eps {N}; broken {b.any(0).sum()}; KE median {np.median(ke):.0f}; change scale {np.round(np.median(scale),2)}, x/z/pitch vel {np.round(scale[[8,9,10]],2)}")
    live=~dead; print("  made/(KE+work) before any break: 50/99/99.9/99.99/max", np.array2string(np.percentile(r[live],[50,99,99.9,99.99,100]),precision=3), " made (J) same:",np.array2string(np.percentile(made[live],[50,99,99.9,99.99,100]),precision=4))
    ub=~b.any(0); print("  unbroken episodes only, five largest ratios:",np.round(np.sort(r[:,ub].ravel())[-5:],3), "with KE+work", np.round((ke+wk)[:,ub].ravel()[np.argsort(r[:,ub].ravel())[-5:]],1))
    for th in (.5,1,2,4,10):
        hit=(r>th); first=np.where(hit.any(0),hit.argmax(0),H); bt=np.where(b.any(0),b.argmax(0),H); first=np.minimum(first,bt)
        keep=np.arange(H)[:,None]<first; lead=(bt-first)[b.any(0)]
        print(f"  cut >{th}: ends {int((first<H).sum())} episodes ({int(((first<H)&ub).sum())} never warned); steps before the warning {np.bincount(lead.astype(int))[:8].tolist() if len(lead) else []}; left in replay: |pay| max {np.abs(pay[keep]).max():.4g}, felt max {felt[keep].max():.4g}, felt 99.99% {np.percentile(felt[keep],99.99):.4g}")
    warnonly=np.arange(H)[:,None]<np.where(b.any(0),b.argmax(0),H); print(f"  cut at the warning only: left |pay| max {np.abs(pay[warnonly]).max():.4g}, felt max {felt[warnonly].max():.4g}, sum of left pay beyond 100/step {pay[warnonly&(np.abs(pay)>100)].sum():.4g}",flush=True)
last=[None]; e=np.eye(18); run("0","random",e[0],1)
for st in ("100000","300000"): run(st,"pay",e[0],1); run(st,"pitch",e[2],1)
for st in ("400000","500000","600000"):
    run(st,"pay",e[0],1); run(st,"mix45",(e[0]+e[2])*.5**.5,1); run(st,"pitch",e[2],1)

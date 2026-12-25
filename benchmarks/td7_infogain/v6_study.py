"""How large would c sqrt(2 log(1 + u x) x) sd(pay + V(next)) be on real agents, and where? Saved policies, critics and beliefs; the simulator
is only stepped to know the truth. No training.  F = pay + gamma V(s'), V(s') = min of the pay critics at the policy's action."""
import importlib.util, sys, numpy as np, torch, gymnasium as gym
sys.path.insert(0,".")
spec=importlib.util.spec_from_file_location("T","cleanrl/td7/infogain/td7_infogain_v4.py"); T=importlib.util.module_from_spec(spec); sys.modules["T"]=T; spec.loader.exec_module(T)
T.configure_runtime(matmul_precision="highest",allow_tf32=False); dev="cuda"; rng=np.random.default_rng(0); torch.manual_seed(0)
env=gym.make("HalfCheetah-v4").unwrapped; C=.7; VX=7
names="z thighB shinB footB thighF shinF footF vx vz vpitch vthB vshB vftB vthF vshF vftF sinp cosp".split()
tt=lambda x:torch.as_tensor(np.asarray(x),dtype=torch.float32,device=dev)
rk=lambda z:z.argsort().argsort().float(); corr=lambda a,b:torch.corrcoef(torch.stack([a.float(),b.float()]))[0,1].item()
for arg in sys.argv[1:]:
    run,step=arg.split("@"); step=int(step); S=torch.load(f"{run}/step_{step}.cleanrl_model",map_location=dev,weights_only=False)
    k=S["fixed_encoder"]["zs1.weight"].shape[1]; circle=S["circle"]; B=S["belief"]; m=B["freq"].shape[1]
    enc,actor,critic=T.Encoder(k,6).to(dev),T.Actor(k,6,state_dependent=True).to(dev),T.Critics(k,6).to(dev)
    enc.load_state_dict(S["fixed_encoder"]),actor.load_state_dict(S["actor"]),critic.load_state_dict(S["critic"])
    host=T.HostPolicy(enc,actor); host.refresh()
    def Q(s,a): zs=enc.zs(s); return critic(s,a,enc.zsa(zs,a),zs)[:,:2]
    def V(s): return Q(s,actor(s,enc.zs(s))[0]).min(1)[0]
    def phi(s,a): z=((torch.cat([s,a],1)-B["mean"])*B["inv_scale"])@B["freq"]; return torch.cat([z.sin(),z.cos()],1)*(1/m)**.5
    def predict(s,a): f=phi(s,a); return s+f@B["coef"]/B["out_inv_scale"]+B["out_mean"],(f@B["white"].T).square().sum(1)
    pay=lambda s,a,s2:.5*(s[:,VX]+s2[:,VX])-.1*a.square().sum(1)
    def F(s,a,s2): return pay(s,a,s2)+.99*V(s2)
    def slope(s,a):
        s2,x=predict(s,a); s2=s2.detach().requires_grad_(); g,=torch.autograd.grad(F(s,a,s2).sum(),s2); return s2.detach(),x.detach(),g
    obs=lambda:np.concatenate([env.data.qpos[1:],env.data.qvel])
    def act(o,noise=1.): mu,ls=host(T.sense(o,circle)[None]); return np.clip(mu+noise*np.exp(ls)*rng.standard_normal(mu.shape),-1,1)[0]
    s,a,r,s2,sims=[],[],[],[],[]
    for e in range(6):
        env.reset(seed=50+e); o=obs()
        for t in range(1000):
            c=act(o)
            if e>=2 and t%20==10: sims.append((env.data.qpos.copy(),env.data.qvel.copy(),env.data.qacc_warmstart.copy()))
            o2,rew,*_=env.step(c); s.append(T.sense(o,circle));a.append(c);r.append(rew);s2.append(T.sense(o2,circle)); o=o2
    s,a,r,s2=map(tt,(s,a,r,s2)); hat,x,g=slope(s,a)
    res=s2-hat; fit=slice(0,2000); use=slice(2000,None); cov=(res[fit].T@res[fit])/2000/(1+x[fit].mean())  # noise: residual spread, held out
    lin=lambda g:((g@cov)*g).sum(1).clamp(min=0).sqrt()
    root=torch.linalg.cholesky(cov+1e-9*torch.eye(k,device=dev)); u=max((1_000_000-step)/1000,1.)
    amp=lambda x,u=u:C*(2*torch.log1p(u*x)*x).sqrt()
    with torch.no_grad():
        sam=torch.stack([F(s[use],a[use],hat[use]+(1+x[use,None]).sqrt()*(torch.randn_like(hat[use])@root.T)) for _ in range(64)]).std(0)
        real=(F(s,a,hat)-F(s,a,s2)).abs(); Vm=V(s[use])
    sd=lin(g)*(1+x).sqrt(); b=amp(x)*sd; sd,xu,b,real=sd[use],x[use],b[use],real[use]
    disc=.99**torch.arange(400,device=dev); worth=torch.stack([(b.view(4,1000)[:,t:t+400]*disc).sum(1) for t in range(0,600,20)]).mean()
    print(f"\n== {run.split('__')[1]} {step} u={u:.0f}: pay/step {r[use].mean():.1f} (approx formula rms err {(pay(s,a,s2)-r).square().mean().sqrt():.2f}) V {Vm.mean():.0f} | x {xu.mean():.4f}")
    print(f" sd(F): slope x spread mean {sd.mean():.2f} | 64 samples {sam.mean():.2f}, rank corr {corr(rk(sd),rk(sam)):.2f}, ratio p10/50/90 {[round(v,2) for v in (sd/sam).quantile(tt([.1,.5,.9])).tolist()]} | real |F error| rms {real.square().mean().sqrt():.2f}, rank corr with sd {corr(rk(sd),rk(real)):.2f}, with doubt sqrt(x) sd {corr(rk(xu.sqrt()*sd),rk(real)):.2f} | doubt alone {(xu.sqrt()*sd).mean():.2f}")
    print(f" bonus/step on own path: mean {b.mean():.2f} p50 {b.median():.2f} p99 {b.quantile(.99):.2f} max {b.max():.2f} = {100*b.mean()/r[use].mean():.1f}% of pay | discounted worth {worth:.0f} = {100*worth/Vm.mean():.1f}% of V | cv {b.std()/b.mean():.2f}",flush=True)
    X=torch.cat([s[use],a[use].abs()],1); cs=[(corr(X[:,j],b),(names+[f"|a{i}|" for i in range(6)])[j]) for j in range(k+6)]
    print("  largest where:",", ".join(f"{n} {c:+.2f}" for c,n in sorted(cs,key=lambda t:-abs(t[0]))[:6]),"| factors: corr with sd %.2f with sqrt(x) %.2f"%(corr(b,sd),corr(b,xu.sqrt())))
    for spread in (.12,.3,1.,"corner"):
        ss,aa,ff=[],[],[]
        for q,v,w in sims:
            env.set_state(q,v); mu=act(obs(),0.)
            for i in range(9):
                c=mu if i==0 else (np.sign(rng.uniform(-1,1,6)) if spread=="corner" else np.clip(mu+spread*rng.standard_normal(6),-1,1))
                env.set_state(q,v); env.data.qacc_warmstart[:]=w; o=obs(); o2,rew,*_=env.step(c); ss.append(T.sense(o,circle));aa.append(c);ff.append(np.append(T.sense(o2,circle),rew))
        ss,aa,ff=map(tt,(ss,aa,ff)); _,xx,gg=slope(ss,aa); bb=(amp(xx)*lin(gg)*(1+xx).sqrt()).view(-1,9)
        with torch.no_grad(): tr=(ff[:,-1]+.99*V(ff[:,:-1])).view(-1,9)
        cost=tr[:,:1]-tr[:,1:]; gain=bb[:,1:]-bb[:,:1]; flip=((tr+bb).argmax(1)!=tr.argmax(1)).float().mean()
        print(f"  actions {str(spread):6s}: bonus {bb[:,1:].mean():.2f} vs own {bb[:,0].mean():.2f} | true cost of the action mean {cost.mean():.1f}, sd {cost.std():.1f} | bonus gain mean {gain.mean():+.2f} sd {gain.std():.2f} | bonus beats a real cost in {100*((gain>cost)&(cost>0)).float().mean():.1f}% | best of 9 changes in {100*flip:.0f}% of states",flush=True)
    rand=lambda o:rng.uniform(-1,1,6); own=lambda o:act(o)
    def st(**w): 
        def f(q,v): q[1]+=w.get('z',0); q[2]+=w.get('pitch',0); v[2]=w.get('w',v[2]); v[0]=w.get('vx',v[0])
        return f
    for n,(i,p,h) in {"upside down":(st(pitch=np.pi,z=.3),rand,60),"rolling w=10":(st(w=10,vx=5,z=.5),rand,60),"rolling w=20":(st(w=20,vx=10,z=.5),rand,60),"vx=20":(st(vx=20),own,20)}.items():
        ss,aa,nn,rr=[],[],[],[]
        for e in range(15):
            env.reset(seed=e); q,v=env.data.qpos.copy(),env.data.qvel.copy(); i(q,v); env.set_state(q,v); o=obs()
            for t in range(h): c=p(o); o2,rew,*_=env.step(c); ss.append(T.sense(o,circle));aa.append(c);nn.append(T.sense(o2,circle));rr.append(rew);o=o2
        ss,aa,nn,rr=map(tt,(ss,aa,nn,rr)); h_,xx,gg=slope(ss,aa); sdd=lin(gg)*(1+xx).sqrt(); bb=amp(xx)*sdd
        with torch.no_grad(): e_=(F(ss,aa,h_)-F(ss,aa,nn)).square().mean().sqrt(); vv=V(ss).mean()
        print(f"  {n:13s} bonus/step {bb.mean():6.2f} p90 {bb.quantile(.9):6.2f} | pay/step {rr.mean():5.1f} | claimed sd(F) {sdd.mean():5.1f} real F error rms {e_:5.1f} | x {xx.mean():.3f} | V there {vv:.0f}",flush=True)

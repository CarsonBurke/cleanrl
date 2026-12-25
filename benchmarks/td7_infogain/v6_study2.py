"""(A) Does the v6 bonus order states and actions differently from v4's and v5's? (B) Would it lead a runner to practice's behaviour, and how long
would it last there? Beliefs and critics from infogain runs; behaviours from saved practice policies (read only)."""
import importlib.util, sys, glob, numpy as np, torch, gymnasium as gym
sys.path.insert(0,".")
def load(n,p): spec=importlib.util.spec_from_file_location(n,p); M=importlib.util.module_from_spec(spec); sys.modules[n]=M; spec.loader.exec_module(M); return M
T=load("T","cleanrl/td7/infogain/td7_infogain_v4.py"); P=load("P","cleanrl/td7/selves/td7_practice_value_v5.py")
T.configure_runtime(matmul_precision="highest",allow_tf32=False); dev="cuda"; rng=np.random.default_rng(0); torch.manual_seed(0); C=.7
tt=lambda x:torch.as_tensor(np.asarray(x),dtype=torch.float32,device=dev)
rk=lambda z:z.argsort().argsort().float(); corr=lambda a,b:torch.corrcoef(torch.stack([a.float(),b.float()]))[0,1].item()
env=gym.make("HalfCheetah-v4").unwrapped; obs=lambda:np.concatenate([env.data.qpos[1:],env.data.qvel])
PR=glob.glob("runs/HalfCheetah-v4__td7_practice_value_v5__1__*")[0]
def practice(f): p=P.load_checkpoint_policy(torch.load(f"{PR}/{f}.cleanrl_model",map_location="cpu",weights_only=False)); return lambda o:np.clip(p(o[None])[0],-1,1)
behaviours={f:practice(f) for f in ("leader_100000","leader_200000","leader_300000","pay_500000","pay_1000000")}
def life(act,episodes,seed0,circle):
    s,a,r,s2,turn=[],[],[],[],[]
    for e in range(episodes):
        env.reset(seed=seed0+e); o=obs(); y=env.data.qpos[2]
        for t in range(1000): c=act(o); o2,rew,*_=env.step(c); s.append(T.sense(o,circle));a.append(c);r.append(rew);s2.append(T.sense(o2,circle)); o=obs()
        turn.append((env.data.qpos[2]-y)/6.2832)
    return (*map(tt,(s,a,r,s2)),np.mean(turn))
for arg in sys.argv[1:]:
    run,step=arg.split("@"); step=int(step); S=torch.load(f"{run}/step_{step}.cleanrl_model",map_location=dev,weights_only=False)
    k=S["fixed_encoder"]["zs1.weight"].shape[1]; circle=S["circle"]; B=S["belief"]; m=B["freq"].shape[1]
    enc,actor,critic=T.Encoder(k,6).to(dev),T.Actor(k,6,state_dependent=True).to(dev),T.Critics(k,6).to(dev)
    enc.load_state_dict(S["fixed_encoder"]),actor.load_state_dict(S["actor"]),critic.load_state_dict(S["critic"]); host=T.HostPolicy(enc,actor); host.refresh()
    def Q(s,a): zs=enc.zs(s); return critic(s,a,enc.zsa(zs,a),zs)[:,:2].min(1)[0]
    V=lambda s:Q(s,actor(s,enc.zs(s))[0])
    def phi(s,a): z=((torch.cat([s,a],1)-B["mean"])*B["inv_scale"])@B["freq"]; return torch.cat([z.sin(),z.cos()],1)*(1/m)**.5
    pay=lambda s,a,s2:.5*(s[:,7]+s2[:,7])-.1*a.square().sum(1)
    def mean_x_g(s,a):
        f=phi(s,a); x=(f@B["white"].T).square().sum(1); s2=(s+f@B["coef"]/B["out_inv_scale"]+B["out_mean"]).detach().requires_grad_()
        g,=torch.autograd.grad((pay(s,a,s2)+.99*V(s2)).sum(),s2); return s2.detach(),x.detach(),g,f.detach()
    def act(o): mu,ls=host(T.sense(o,circle)[None]); return np.clip(mu+np.exp(ls)*rng.standard_normal(mu.shape),-1,1)[0]
    s,a,r,s2,_=life(act,4,50,circle); hat,x,g,_=mean_x_g(s,a); res=s2-hat; cov=(res[:2000].T@res[:2000])/2000/(1+x[:2000].mean())
    u=(1_000_000-step)/1000; sd=lambda x,g:((g@cov)*g).sum(1).clamp(min=0).sqrt()*(1+x).sqrt()
    b6=lambda x,g:C*(2*torch.log1p(u*x)*x).sqrt()*sd(x,g)
    s,a,x,g,r=s[2000:],a[2000:],x[2000:],g[2000:],r[2000:]; b=b6(x,g)
    print(f"\n== {run.split('__')[1]} {step}: own pay/step {r.mean():.1f}, v6 bonus/step {b.mean():.2f}, V {V(s).mean():.0f}\n A own path: rank corr of v6 with v4's log(1+x) {corr(rk(b),rk(x)):.2f}")
    q=s[::10]; n=len(q); cand=torch.rand(n,16,6,device=dev)*2-1; mu=actor(q,enc.zs(q))[0]
    for name,c in {"near (.3)":(mu[:,None]+.3*torch.randn(n,16,6,device=dev)).clamp(-1,1),"uniform":cand}.items():
        qq=q.repeat_interleave(16,0); _,xx,gg,_=mean_x_g(qq,c.reshape(-1,6)); b_=b6(xx,gg).view(n,16); l=xx.view(n,16); R=lambda z:z.argsort(1).argsort(1).float()-7.5
        rho=(R(b_)*R(l)).sum(1)/R(l).square().sum(1); qv=Q(qq,c.reshape(-1,6)).view(n,16)
        print(f"   16 {name} actions at a state: rank corr with x mean {rho.mean():.2f} p10 {rho.quantile(.1):.2f}; same favourite in {100*(b_.argmax(1)==l.argmax(1)).float().mean():.0f}% (chance 6) | spread across actions: bonus {b_.std(1).mean():.2f}, critic {qv.std(1).mean():.2f}")
    P0=(B["white"].T@B["white"]).double()
    for n_,p in behaviours.items():
        ps,pa,pr,ps2,turn=life(p,2,70,circle); h_,xx,gg,ff=mean_x_g(ps,pa); bb=b6(xx,gg)
        first=slice(0,20); w=lambda z,t0:(z[t0:t0+300]*.99**torch.arange(300,device=dev)).sum()
        own=life(act,1,70,circle)[2]
        out=[]; Pn=P0.clone()
        for e in range(1,41):  # live the behaviour e times (fresh starts are near copies; its own two lives are repeated)
            F=ff[:1000].double() if e%2 else ff[1000:].double(); M=torch.eye(1000,device=dev,dtype=torch.float64)+F@Pn@F.T; K=Pn@F.T; Pn=Pn-K@torch.linalg.solve(M,K.T)
            if e in (1,3,10,40): f64=ff.double(); xe=((f64@Pn)*f64).sum(1).float(); out.append(f"{e}: {b6(xe,gg).mean():.2f}")
        print(f" B {n_:14s} turns {turn:5.0f} pay/step first 20 {pr[first].mean():5.1f} all {pr.mean():5.1f} (own {own[first].mean():5.1f}, {own.mean():5.1f}) | v6 bonus/step first 20 {bb[first].mean():6.2f} all {bb.mean():6.2f} p50 {bb.median():6.2f} | from the start, 300 steps discounted: pay {w(pr,0):.0f} + bonus {w(bb,0):.0f} vs own pay {w(own,0):.0f}; from step 500: {w(pr,500):.0f} + {w(bb,500):.0f} vs {w(own,500):.0f} | critic there {V(ps).mean():.0f} | bonus/step after living it n times {', '.join(out)}",flush=True)
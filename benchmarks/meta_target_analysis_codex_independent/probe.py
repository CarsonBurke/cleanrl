"""Root-cause diagnostics, no policy training. Run only through mlq."""
import importlib.util
import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
import torch
from torch.distributions import Beta
from torch.func import functional_call, jvp
from scripts._runs import find_runs, latest_per_variant, load_scalars

OUT = Path(__file__).resolve().parent
RESULTS = {}


def emit(key, value):
    RESULTS[key] = value
    print(key, json.dumps(value), flush=True)
    (OUT / "results.json").write_text(json.dumps(RESULTS, indent=2))


def load_module():
    path = ROOT / "cleanrl/meta_target/ppo_continuous_action_meta_target_v4.py"
    spec = importlib.util.spec_from_file_location("meta_probe_v4", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def policy_geometry():
    rows={}
    for name,tags in RESULTS["logs"].items():
        if "meta_target_v4" not in name:
            continue
        c=tags["policy/concentration"]["last20"]
        ent=tags["policy/entropy"]["last20"]
        r=tags["charts/episodic_return"]["last20"]
        candidates={}
        for label,(a,b) in {"balanced":(c/2,c/2),"one_sided_floor":(c-1,1.)}.items():
            a,b=[torch.tensor(x,device="cuda",dtype=torch.float64) for x in (a,b)]
            predicted_entropy=6*(Beta(a,b).entropy()+np.log(2))
            action_square=((a-b)/(a+b))**2+4*a*b/((a+b)**2*(a+b+1))
            candidates[label]=dict(entropy=float(predicted_entropy),
                                   control_only_return=float(-1000*.1*6*action_square))
        rows[name]=dict(observed_entropy=ent,observed_return=r,concentration=c,candidates=candidates)
    emit("policy_geometry_models",rows)


def logs():
    tags = ["charts/episodic_return", "rule/move_natural_pg_cosine", "rule/move_rms", "rule/log_step",
            "update/kl_old_new", "policy/entropy", "policy/concentration", "meta/grad_norm",
            "meta/outer_loss", "meta/bmg_distance", "target/kl_quadratic", "critic/explained_variance",
            "meta/logp_error", "target/alpha_beta_min"]
    result = {}
    for run in latest_per_variant(find_runs([ROOT / "runs"], ["meta_target_v2", "meta_target_v3", "meta_target_v4"])):
        scalars = load_scalars(run, set(tags))
        row = {}
        for tag, (steps, vals) in scalars.items():
            if not len(vals):
                continue
            row[tag] = {"first": float(vals[0]), "last20": float(np.mean(vals[-20:])),
                        "min": float(np.min(vals)), "max": float(np.max(vals)),
                        "at2M": float(np.mean(vals[np.abs(steps - 2e6) <= 1e5]))
                        if np.any(np.abs(steps - 2e6) <= 1e5) else None}
        result[run.name] = row
    emit("logs", result)


def synthetic(mod):
    torch.manual_seed(1)
    dtype, device = torch.float64, "cuda"
    actor = mod.ResidualMLP(17, 12, 0.01).to(device=device, dtype=dtype)
    mod.normalize_module(actor)
    obs = torch.randn(32, 8, 17, device=device, dtype=dtype)
    with torch.no_grad():
        a0, b0 = mod.beta_parameters(actor(obs))
        native = Beta(a0, b0).sample()
        move = 0.03 * torch.randn(*a0.shape, 2, device=device, dtype=dtype)
    params0 = {n: p.detach().clone() for n, p in actor.named_parameters()}
    baseparams={n:p.clone().requires_grad_() for n,p in params0.items()}
    ba,bb=mod.beta_parameters(functional_call(actor,baseparams,(obs,)))
    bg=torch.autograd.grad(mod.bregman_distillation(ba,bb,a0+move[...,0],b0+move[...,1]).sum(-1).mean(),
                           tuple(baseparams.values()))
    history_grads=dict(zip(baseparams,[g.detach() for g in bg]))

    class ExactAdam(mod.DifferentiableAdam):
        def step(self, params, grads, fresh_moment=False):
            b1, b2 = self.betas
            self.count += 1
            norm = (sum(g.square().sum() for g in grads.values()) + 1e-30).sqrt()
            coef = (self.max_norm / (norm + 1e-6)).clamp(max=1.)
            new, moments = {}, {}
            for name, value in params.items():
                g = grads[name] * coef
                moments[name] = b1 * self.m[name] + (1-b1) * g
                self.v[name] = b2 * self.v[name] + (1-b2) * g.square()
                new[name] = value - self.lr * (moments[name] / (1-b1**self.count)) / (
                    (self.v[name] / (1-b2**self.count)).sqrt() + self.eps)
            self.m = moments
            return new, norm

    rows = []
    for epochs, history_count in ((1,0),(10,0),(10,1000)):
        for direction_name, direction in (("scale", move), ("random", torch.randn_like(move) * .03)):
            def evaluate(k, cls, graph):
                params = {n: v.clone().requires_grad_() for n, v in params0.items()}
                optimizer = cls(params, .0024)
                if history_count:
                    optimizer.count=history_count
                    optimizer.m={n:g.clone() for n,g in history_grads.items()}
                    optimizer.v={n:g.square().clone() for n,g in history_grads.items()}
                target = (a0 + move[..., 0] + k * direction[..., 0],
                          b0 + move[..., 1] + k * direction[..., 1])
                written, _, _ = mod.distil(actor, optimizer, params, obs, target, epochs, create_graph=graph)
                a, b = mod.beta_parameters(functional_call(actor, written, (obs,)))
                # Fixed outer cotangent: concentration and action-dependent fit.
                loss = -Beta(a, b).entropy().sum(-1).mean() - .1 * Beta(a,b).log_prob(native).sum(-1).mean()
                return loss
            k = torch.zeros((), device=device, dtype=dtype, requires_grad=True)
            surrogate = torch.autograd.grad(evaluate(k, mod.DifferentiableAdam, True), k)[0]
            exact = torch.autograd.grad(evaluate(k, ExactAdam, True), k)[0]
            delta = 1e-5
            finite = (evaluate(delta, mod.DifferentiableAdam, False) -
                      evaluate(-delta, mod.DifferentiableAdam, False)) / (2 * delta)
            rows.append(dict(epochs=epochs, history_count=history_count,direction=direction_name, stopped=float(surrogate),
                             exact=float(exact), finite=float(finite), ratio=float(surrogate / finite)))
    emit("adam_derivatives", rows)

    target_grads=[]
    for cls in (mod.DifferentiableAdam,ExactAdam):
        perturb=torch.zeros_like(move,requires_grad=True)
        p={n:v.clone().requires_grad_() for n,v in params0.items()}
        opt=cls(p,.0024)
        pp,_,_=mod.distil(actor,opt,p,obs,(a0+move[...,0]+perturb[...,0],
                         b0+move[...,1]+perturb[...,1]),10)
        aa,bb=mod.beta_parameters(functional_call(actor,pp,(obs,)))
        loss=-Beta(aa,bb).entropy().sum(-1).mean()-.1*Beta(aa,bb).log_prob(native).sum(-1).mean()
        target_grads.append(torch.autograd.grad(loss,perturb)[0])
    stopped,exact=target_grads
    emit("target_gradient_distortion",dict(
        cosine=float(torch.nn.functional.cosine_similarity(stopped.flatten(),exact.flatten(),dim=0)),
        norm_ratio=float(stopped.norm()/exact.norm()),
        relative_error=float((stopped-exact).norm()/exact.norm())))

    distance_rows=[]
    for scale in (.01,.1,1.,10.):
        p={n:v.clone().requires_grad_() for n,v in params0.items()}
        opt=mod.DifferentiableAdam(p,.0024)
        target=(a0+scale*move[...,0],b0+scale*move[...,1])
        pp,_,_=mod.distil(actor,opt,p,obs,target,10,create_graph=False)
        with torch.no_grad():
            aa,bb=mod.beta_parameters(functional_call(actor,pp,(obs,)))
            total=a0+b0
            fa=torch.polygamma(1,a0)-torch.polygamma(1,total)
            fb=torch.polygamma(1,b0)-torch.polygamma(1,total)
            fab=-torch.polygamma(1,total)
            quadratic=.5*scale**2*(fa*move[...,0]**2+fb*move[...,1]**2+
                                    2*fab*move[...,0]*move[...,1])
            distance_rows.append(dict(scale=scale,target_quadratic=float(quadratic.sum(-1).mean()),
                policy_kl=float(mod.beta_kl(a0,b0,aa,bb).sum(-1).mean())))
    emit("target_vs_actor_kl",distance_rows)

    # Exact local formula for one SGD step: d Lout / d target_i = lr F_i J_i gout / B.
    linear = torch.nn.Linear(17,12).to(device=device, dtype=dtype)
    p = {n: v.detach().clone().requires_grad_() for n,v in linear.named_parameters()}
    a,b = mod.beta_parameters(functional_call(linear,p,(obs,)))
    ta = (a.detach()+.01*torch.randn_like(a)).requires_grad_()
    tb = (b.detach()+.01*torch.randn_like(b)).requires_grad_()
    inner = mod.bregman_distillation(a,b,ta,tb).sum(-1).mean()
    gi = torch.autograd.grad(inner,tuple(p.values()),create_graph=True)
    lr=.01
    pp = {n:v-lr*g for (n,v),g in zip(p.items(),gi)}
    aa,bb=mod.beta_parameters(functional_call(linear,pp,(obs,)))
    outer=-Beta(aa,bb).log_prob(native).sum(-1).mean()
    gout=torch.autograd.grad(outer,tuple(pp.values()),retain_graph=True)
    actual=torch.stack(torch.autograd.grad(outer,(ta,tb)),dim=-1)
    tangent={n:g for n,g in zip(p,gout)}
    _, (ja,jb)=jvp(lambda z:mod.beta_parameters(functional_call(linear,z,(obs,))), (p,), (tangent,))
    total=a+b
    faa=torch.polygamma(1,a)-torch.polygamma(1,total)
    fbb=torch.polygamma(1,b)-torch.polygamma(1,total)
    fab=-torch.polygamma(1,total)
    expected=lr/np.prod(obs.shape[:2])*torch.stack((faa*ja+fab*jb,fab*ja+fbb*jb),-1)
    emit("sgd_formula_relative_error",float((actual-expected).norm()/actual.norm()))

    # Reward-free BMG: does continuation alone ask for more of its own update?
    torch.manual_seed(1)
    actor=mod.ResidualMLP(17,12,.01).cuda()
    mod.normalize_module(actor)
    meta=mod.MetaTarget(64,128,1.,.005).cuda()
    obs=obs.float()
    with torch.no_grad():
        logits=actor(obs)
        a,b=mod.beta_parameters(logits)
        native=Beta(a,b).sample()
    z=torch.zeros(obs.shape[:2],device=device)
    data={"logits":logits,"native":native,"advantages":z,"raw_advantages":z,"deltas":z,
          "values":z,"next_values":z,"rewards":z,"terminations":z,"truncations":z,
          "dim_logp":Beta(a,b).log_prob(native)}
    memory=torch.zeros(1,128,device=device)
    target,mem,info=meta(data,memory,z.new_zeros(()))
    p={n:v.detach().clone().requires_grad_() for n,v in actor.named_parameters()}
    opt=mod.DifferentiableAdam(p,.0024)
    pgopt=mod.DifferentiableAdam(p,.0024)
    written,_,_=mod.distil(actor,opt,p,obs,target,10)
    pnew={n:v.detach() for n,v in written.items()}
    opt.detach()
    with torch.no_grad():
        current=functional_call(actor,pnew,(obs,))
        ca,cb=mod.beta_parameters(current)
        data={**data,"logits":current,"dim_logp":Beta(ca,cb).log_prob(native)}
    ar,br=mod.bootstrap_target(actor,meta,opt,pgopt,pnew,mem.detach(),data,obs,z,native,z.new_zeros(()),
                             z.new_zeros(()),SimpleNamespace(bmg_steps=1,update_epochs=10))
    wa,wb=mod.beta_parameters(functional_call(actor,written,(obs,)))
    loss=mod.beta_kl(ar,br,wa,wb).sum(-1).mean()
    scalegrad=torch.autograd.grad(loss,meta.log_step.bias,retain_graph=True)[0]
    pe={n:v.detach().clone().requires_grad_() for n,v in actor.named_parameters()}
    ew,_,_=mod.distil(actor,ExactAdam(pe,.0024),pe,obs,target,10)
    ea,eb=mod.beta_parameters(functional_call(actor,ew,(obs,)))
    eloss=mod.beta_kl(ar,br,ea,eb).sum(-1).mean()
    exact_scalegrad=torch.autograd.grad(eloss,meta.log_step.bias)[0]
    emit("reward_free_bmg",dict(distance=float(loss),scale_gradient=float(scalegrad),
         exact_scale_gradient=float(exact_scalegrad),
         entropy_initial=float(Beta(a,b).entropy().sum(-1).mean()),
         entropy_written=float(Beta(wa,wb).entropy().sum(-1).mean()),
         entropy_bootstrap=float(Beta(ar,br).entropy().sum(-1).mean())))
    return ExactAdam


def real_gradient_signal(mod,exact_adam):
    """One virtual teacher update, then independent fixed-policy gradient replicates; no training."""
    from cleanrl.shared.ppo_loop import compute_gae
    torch.manual_seed(1)
    actor=mod.ResidualMLP(17,12,.01).cuda()
    critic=mod.Critic(17).cuda()
    mod.normalize_module(actor)
    mod.normalize_module(critic.trunk)
    env=mod.make_mujoco_vector_env("HalfCheetah-v4",16,backend="native",num_threads=2)
    norm=mod.VectorObsNorm(16,(17,))
    rnorm=mod.VectorRewardNorm(16,.99)
    host=mod.ResidualHostMirror(actor,16)
    sample=mod.make_beta_sampler(16,6,np.full(6,-1,np.float32),np.ones(6,np.float32))
    rng=np.random.default_rng(1)
    def act(o):
        return sample(host(o),rng)
    warm=mod.run_phase_warmup(env,obs_norm=norm,rew_norm=rnorm,act_fn=lambda o:act(o)[1],
                            horizon=1000,phase_offsets=mod.compute_phase_offsets(16,1000,1),seed=1)
    next_obs=warm.next_obs
    # Freeze normalization as well as network weights for independent stationary replicates.
    means, scales=norm.means.copy(),np.sqrt(norm.variances+norm.epsilon)
    reward_scales=np.sqrt(rnorm.variances+rnorm.epsilon)
    def frozen_obs(raw):
        return np.clip((raw-means)/scales,-10,10).astype(np.float32)
    gradients=[]
    first=None
    try:
        for rep in range(17):
            T=1000
            observations=np.empty((T,16,17),np.float32)
            actions=np.empty((T,16,6),np.float32)
            rewards=np.empty((T,16),np.float32)
            terms=np.empty_like(rewards)
            truncs=np.empty_like(rewards)
            transitions=np.empty_like(observations)
            for t in range(T):
                observations[t]=next_obs
                native,action=act(next_obs)
                actions[t]=native
                raw,reward,term,trunc,infos=env.step(action)
                rewards[t]=np.clip(reward/reward_scales,-10,10)
                terms[t],truncs[t]=term,trunc
                transition_raw=np.array(raw,copy=True)
                for i in np.flatnonzero(np.logical_or(term,trunc)):
                    transition_raw[i]=infos["final_observation"][i]
                next_obs,transition=frozen_obs(raw),frozen_obs(transition_raw)
                transitions[t]=transition
            obs=torch.as_tensor(observations,device="cuda")
            native=torch.as_tensor(actions,device="cuda")
            rew,tm,tr=[torch.as_tensor(x,device="cuda") for x in (rewards,terms,truncs)]
            with torch.no_grad():
                vals=critic(obs)
                tv=critic(torch.as_tensor(transitions,device="cuda"))
                tail=critic(torch.as_tensor(next_obs,device="cuda"))
                rawadv,_=compute_gae(rew,vals,tm,tr,tv,tail,.99,.95)
                adv=(rawadv-rawadv.mean())/(rawadv.std()+1e-8)
            a,b=mod.beta_parameters(actor(obs))
            loss=-(adv*Beta(a,b).log_prob(native).sum(-1)).mean()
            g=torch.autograd.grad(loss,tuple(actor.parameters()))
            if first is None:
                first=(obs,native,adv,rawadv,rew,tm,tr,vals,tv)
                with torch.no_grad():
                    logits=actor(obs)
                    olda,oldb=mod.beta_parameters(logits)
                    n,_,_=mod.natural_score(logits,native)
                    desired=adv[...,None,None]*n
                # Match the protocol's one critic fit before the first meta-evaluation rollout.
                critic_opt=torch.optim.Adam(critic.parameters(),lr=.0024,eps=1e-5,fused=True)
                for _ in range(10):
                    vl=mod.critic_loss(critic,obs.flatten(0,1),(rawadv+vals).flatten(),vals.flatten(),.2)
                    critic_opt.zero_grad(set_to_none=True)
                    vl.backward()
                    torch.nn.utils.clip_grad_norm_(critic.parameters(),.5)
                    critic_opt.step()
                    mod.normalize_module(critic.trunk)
                meta=mod.MetaTarget(64,128,1.,.005).cuda()
                data={"logits":logits,"native":native,"advantages":adv,"raw_advantages":rawadv,
                      "deltas":rew+.99*(1-tm)*tv-vals,"values":vals,"next_values":tv,"rewards":rew,
                      "terminations":tm,"truncations":tr,"dim_logp":Beta(olda,oldb).log_prob(native)}
                target,_,info=meta(data,torch.zeros(1,128,device="cuda"),adv.new_zeros(()))
                p={name:x.detach().clone().requires_grad_() for name,x in actor.named_parameters()}
                initial_params={name:x.detach().clone() for name,x in p.items()}
                opt=mod.DifferentiableAdam(p,.0024)
                written,_,_=mod.distil(actor,opt,p,obs.clone(),target,10)
                opt.detach()
                with torch.no_grad():
                    for name,x in actor.named_parameters():
                        x.copy_(written[name])
                    na,nb=mod.beta_parameters(actor(obs))
                    emit("real_virtual_update",dict(kl=float(mod.beta_kl(olda,oldb,na,nb).sum(-1).mean()),
                         target_quadratic=float(info["target_kl"])))
                host.refresh()
            else:
                gradients.append(torch.cat([x.flatten() for x in g]).detach())
            print("real stationary batch",rep,flush=True)
    finally:
        env.close()
    G=torch.stack(gradients)
    gram=G@G.T
    off=~torch.eye(len(G),device="cuda",dtype=torch.bool)
    norms=G.norm(dim=-1)
    cosine=gram/(norms[:,None]*norms[None,:])
    mean=G.mean(0)
    noise=(G-mean).square().sum(-1).mean()
    signal2=gram[off].mean()
    emit("stationary_policy_gradient_signal",dict(batches=len(G),batch_size=16000,
        independent_dot_mean=float(signal2), independent_dot_positive_fraction=float((gram[off]>0).float().mean()),
        independent_cosine_mean=float(cosine[off].mean()),independent_cosine_std=float(cosine[off].std()),
        signal_norm_over_single_batch_noise=float(torch.sqrt(torch.clamp_min(signal2,0)/noise)),
        gradient_norm_mean=float(norms.mean())))

    # Pull each true fresh-rollout PG cotangent through the same complete v4 teacher/student graph.
    meta_gradients=[]
    rule_directional=[]
    target_gradients=[]
    mp=tuple(meta.parameters())
    for row in G:
        start=0
        linear=0
        for name,p in actor.named_parameters():
            linear=linear+(written[name]*row[start:start+p.numel()].view_as(p)).sum()
            start+=p.numel()
        grad=torch.autograd.grad(linear,(*mp,*target),retain_graph=True,allow_unused=True)
        mg=torch.cat([(x if x is not None else torch.zeros_like(p)).flatten() for x,p in zip(grad,mp)])
        tg=torch.stack(grad[-2:],-1)
        meta_gradients.append(mg.detach())
        rule_directional.append((tg*desired).sum().detach())
        target_gradients.append(tg.detach())
    M=torch.stack(meta_gradients)
    gram=M@M.T
    off=~torch.eye(len(M),device="cuda",dtype=torch.bool)
    noise=(M-M.mean(0)).square().sum(-1).mean()
    sig=gram[off].mean()
    rd=torch.stack(rule_directional)
    emit("fresh_rollout_meta_signal",dict(
        gradient_norm_mean=float(M.norm(dim=-1).mean()),
        independent_dot_positive_fraction=float((gram[off]>0).float().mean()),
        signal_norm_over_single_batch_noise=float(torch.sqrt(torch.clamp_min(sig,0)/noise)),
        natural_rule_direction_gradient_mean=float(rd.mean()),
        natural_rule_direction_gradient_std=float(rd.std()),
        natural_rule_direction_improves_fraction=float((rd<0).float().mean())))
    tg=torch.stack(target_gradients).mean(0)
    emit("target_label_cosine_with_sample_natural_pg",float(torch.nn.functional.cosine_similarity(
         (-tg).flatten(),desired.flatten(),dim=0)))
    p={name:x.clone().requires_grad_() for name,x in initial_params.items()}
    exact_written,_,_=mod.distil(actor,exact_adam(p,.0024),p,first[0].clone(),target,10)
    linear=0
    start=0
    mean=G.mean(0)
    for name,x in actor.named_parameters():
        linear=linear+(exact_written[name]*mean[start:start+x.numel()].view_as(x)).sum()
        start+=x.numel()
    eg=torch.autograd.grad(linear,mp,allow_unused=True)
    eg=torch.cat([(x if x is not None else torch.zeros_like(p)).flatten() for x,p in zip(eg,mp)])
    mg=M.mean(0)
    emit("real_teacher_gradient_distortion",dict(
        cosine=float(torch.nn.functional.cosine_similarity(eg,mg,dim=0)),
        stopped_over_exact_norm=float(mg.norm()/eg.norm()),
        relative_error=float((mg-eg).norm()/eg.norm())))


if __name__=="__main__":
    logs()
    mod=load_module()
    mod.configure_runtime(matmul_precision="highest",allow_tf32=False)
    policy_geometry()
    exact_adam=synthetic(mod)
    real_gradient_signal(mod,exact_adam)
    tests=subprocess.run([str(ROOT/".venv/bin/python"),"-m","pytest","-q",
                          "tests/test_meta_target_v2.py","tests/test_meta_target_v3.py",
                          "tests/test_meta_target_v4.py"],cwd=ROOT,text=True,capture_output=True)
    emit("existing_tests",dict(returncode=tests.returncode,stdout=tests.stdout,stderr=tests.stderr))

"""DIAGNOSTIC, not part of the method (starts from chosen simulator states). Why does the paid critic refuse the better-paid roll at 300k? True discounted pay of each self from rest and from the paid self's own running states, at several horizons, next to the critic. States restored for measurement only."""
import sys,glob,numpy as np,torch,gymnasium as gym,importlib.util
sys.path.insert(0,"."); torch.set_num_threads(2)
s=importlib.util.spec_from_file_location("t","cleanrl/td7/selves/td7_practice_value_v4.py"); T=importlib.util.module_from_spec(s); sys.modules["t"]=T; s.loader.exec_module(T)
D=glob.glob(f"runs/*{sys.argv[1]}__1__*")[0]; N=40; envs=[gym.make("HalfCheetah-v4").unwrapped for _ in range(N)]; H=1000
ang=[0,22.5,45,90]; e=np.eye(18)
for st in sys.argv[2].split(","):
    sv=torch.load(f"{D}/pay_{st}.cleanrl_model",map_location="cpu",weights_only=False); sense=T.make_sense(sv["positions"])
    E=T.Encoder(25,6);A=T.Actor(25,6,18,state_dependent=True);Q=T.TwinCritic(25,6,18); E.load_state_dict(sv["fixed_encoder"]);A.load_state_dict(sv["actor"]);Q.load_state_dict(sv["critic"])
    def act(o,w):
        with torch.no_grad():
            x=torch.tensor(sense(o)).float(); z=E.zs(x); W=torch.tensor(w).float().expand(len(x),-1); a,_=A(x,z,W); return a.numpy(),Q(x,a,E.zsa(z,a),z,W)[:,:,0].min(1)[0].numpy()
    o=np.stack([v.reset(seed=6000+i)[0] for i,v in enumerate(envs)]); rest=[(v.data.qpos.copy(),v.data.qvel.copy(),v.data.qacc_warmstart.copy()) for v in envs]
    for t in range(150):
        a,_=act(o,e[0]); o=np.stack([v.step(x)[0] for v,x in zip(envs,a)])
    run=[(v.data.qpos.copy(),v.data.qvel.copy(),v.data.qacc_warmstart.copy()) for v in envs]
    for lab,S in (("rest",rest),("running",run)):
        base=None
        for g in ang:
            w=np.cos(np.radians(g))*e[0]+np.sin(np.radians(g))*e[2]
            for v,(p,q,ws) in zip(envs,S): v.set_state(p,q); v.data.qacc_warmstart[:]=ws
            o=np.stack([v._get_obs() for v in envs]); pi0=np.array([v.data.qpos[2] for v in envs]); R=np.zeros((H,N))
            for t in range(H):
                a,q=act(o,w)
                if t==0: q0=q
                out=[v.step(x) for v,x in zip(envs,a)]; o=np.stack([x[0] for x in out]); R[t]=[x[1] for x in out]
            tu=(np.array([v.data.qpos[2] for v in envs])-pi0)/6.283
            d={g_:(g_**np.arange(H)[:,None]*R).sum(0) for g_ in (.99,.995,.998)}; base=base or {k:x for k,x in d.items()}|{"q":q0}
            f=lambda k:f"{d[k].mean():6.0f} ({(d[k]-base[k]).mean():+5.0f}±{(d[k]-base[k]).std()/N**.5:3.0f})"
            print(f"{int(st)//1000}k from {lab:7s} angle {g:4.1f}: critic {q0.mean():6.0f} ({(q0-base['q']).mean():+5.0f}) | true gamma .99 {f(.99)}  .995 {f(.995)}  .998 {f(.998)} | pay/1000 steps {R.mean()*1000:6.0f}, first 100 {R[:100].mean():5.1f}, 100-200 {R[100:200].mean():5.1f}, last 500 {R[500:].mean():5.1f}; turns {tu.mean():5.0f}",flush=True)

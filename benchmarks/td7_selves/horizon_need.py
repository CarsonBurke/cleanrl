"""DIAGNOSTIC, not part of the method (starts from chosen simulator states). Which horizon ranks running against rolling as the benchmark does?
Pay per step of two selves from the same starts gives d(t) = roll - run. The spin-up d(t<200) is kept as measured; the steady gain g after it is the
unknown that grows with skill. g_min(gamma) is the gain at which each criterion first prefers rolling; 'benchmark' weighs the steps left equally.
usage: python horizon_need.py RUN STEPS(,) [ANGLE]"""
import sys,glob,numpy as np,torch,gymnasium as gym,importlib.util
sys.path.insert(0,"."); torch.set_num_threads(2)
s=importlib.util.spec_from_file_location("t","cleanrl/td7/selves/td7_practice_value_v4.py"); T=importlib.util.module_from_spec(s); sys.modules["t"]=T; s.loader.exec_module(T)
D=glob.glob(f"runs/*{sys.argv[1]}__1__*")[0]; N,H,M=40,1000,200; envs=[gym.make("HalfCheetah-v4").unwrapped for _ in range(N)]; e=np.eye(18); ANG=float(sys.argv[3]) if len(sys.argv)>3 else 45
for st in sys.argv[2].split(","):
    sv=torch.load(f"{D}/pay_{st}.cleanrl_model",map_location="cpu",weights_only=False); sense=T.make_sense(sv["positions"])
    E=T.Encoder(25,6);A=T.Actor(25,6,18,state_dependent=True); E.load_state_dict(sv["fixed_encoder"]);A.load_state_dict(sv["actor"]); P=T.HostPolicy(E,A);P.refresh()
    act=lambda o,w:P(sense(o),np.repeat(w[None].astype(np.float32),N,0))[0]
    o=np.stack([v.reset(seed=6000+i)[0] for i,v in enumerate(envs)]); snap=lambda:[(v.data.qpos.copy(),v.data.qvel.copy(),v.data.qacc_warmstart.copy()) for v in envs]; rest=snap()
    for t in range(150): o=np.stack([v.step(a)[0] for v,a in zip(envs,act(o,e[0]))])
    run=snap()
    for lab,S,left in (("rest",rest,1000),("running",run,850)):
        R={}
        for ang in (0,ANG):
            w=np.cos(np.radians(ang))*e[0]+np.sin(np.radians(ang))*e[2]
            for v,(p,q,ws) in zip(envs,S): v.set_state(p,q); v.data.qacc_warmstart[:]=ws
            o=np.stack([v._get_obs() for v in envs]); r=np.zeros((H,N)); p0=np.array([v.data.qpos[2] for v in envs])
            for t in range(H): out=[v.step(a) for v,a in zip(envs,act(o,w))]; o=np.stack([x[0] for x in out]); r[t]=[x[1] for x in out]
            R[ang]=r; turns=np.mean([v.data.qpos[2] for v in envs]-p0)/6.283
        d=(R[ANG]-R[0]).mean(1); cost=-d[:M].sum(); g=d[M:].mean(); t=np.arange(100000)
        need=lambda f:-(f[:M]*d[:M]).sum()/f[M:].sum()
        row=[f"gamma {x}: {need(x**t):5.2f}" for x in (.99,.995,.998,.999,.9995)]
        bench=need((t<left).astype(float)); H_=np.arange(20,3000); n=np.array([need((1-1/h)**t) for h in H_]); match=H_[np.argmax(n<=bench)] if (n<=bench).any() else -1
        print(f"{int(st)//1000}k {lab:7s} roll {turns:4.0f} turns: spin-up costs {cost:5.0f}, steady gain {g:+.2f}/step | gain needed: {'  '.join(row)}  benchmark {bench:5.2f} -> horizon that agrees {match}; pay/step running {R[0][M:].mean():.1f} rolling {R[ANG][M:].mean():.1f}",flush=True)

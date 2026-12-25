"""DIAGNOSTIC, not part of the method. Pay and own change of every want at every angle to pay, for saved checkpoints: what a perfect critic would know.
Noiseless episodes from the normal reset, two per self. usage: python want_grid.py OUT RUN:STEP ..."""
import sys,glob,os,numpy as np,torch,gymnasium as gym,importlib.util
sys.path.insert(0,"."); torch.set_num_threads(2)
s=importlib.util.spec_from_file_location("t","cleanrl/td7/selves/td7_practice_value_v5.py"); T=importlib.util.module_from_spec(s); sys.modules["t"]=T; s.loader.exec_module(T)
ANG=np.array([15,30,45,60,75,90]); W=np.zeros((205,18),np.float32); W[0,0]=1
for k in range(34):
    for j,a in enumerate(ANG): r=1+6*k+j; W[r,0]=np.cos(np.radians(a))*(a<90); W[r,1+k%17]=np.sin(np.radians(a))*(1 if k<17 else -1)
envs=[gym.make("HalfCheetah-v4") for _ in W]; [v.reset(seed=8000+i) for i,v in enumerate(envs)]; B=[T.Breaks(v) for v in envs]; res={}
for job in sys.argv[2:]:
    run,st=job.split(":"); D=glob.glob(f"runs/*practice_value_{run}__1__*")[0]; sv=torch.load(f"{D}/pay_{st}.cleanrl_model",map_location="cpu",weights_only=False); sense=T.make_sense(sv["positions"])
    E=T.Encoder(17+len(sv["positions"]),6);A=T.Actor(17+len(sv["positions"]),6,18,state_dependent=True); E.load_state_dict(sv["fixed_encoder"]);A.load_state_dict(sv["actor"]); P=T.HostPolicy(E,A);P.refresh()
    x=[T.evaluate(P,sense,envs,B,W,1.) for _ in range(2)]; pay=np.stack([y[0] for y in x]); ch=np.stack([y[1] for y in x]); br=np.stack([y[3] for y in x]); res[job+":pay"],res[job+":change"],res[job+":broke"]=pay,ch,br
    print(job,"pay self",pay[:,0].round(),"+pitch by angle",pay[:,7:13].mean(0).round(),"broken",br.sum(),flush=True); np.savez(sys.argv[1],**res)

"""With the simulator's own landings, average over places of  pay + h(landing) - h(place)  for different acts. On the path a rule really
walks this telescopes to its true pay for ANY h. Where it does not, h is credited at places that are never walked. Measurement only."""
import sys,glob,os,numpy as np,torch,gymnasium as gym
sys.path.insert(0,'/var/tmp/oab/neon')
from one_life_neural_every_step_v1 import ActorNet,BodyNet,ValueNet
torch.set_grad_enabled(False);dev='cuda';d=sys.argv[1]
R=torch.load(d+'/life_rows.pt',map_location='cpu',weights_only=False);env=gym.make('HalfCheetah-v4').unwrapped
S,A,Rw,Sn=[R[k].numpy() for k in('S','A','R','Sn')];T=lambda x:torch.as_tensor(np.asarray(x),dtype=torch.float32,device=dev)
def step(o,a):
    env.set_state(np.r_[0.,o[:8]].astype(np.float64),o[8:].astype(np.float64));n,r,*_=env.step(a);return n,r
for p in sorted(glob.glob(d+'/ckpt_ep*.pt')):
    C=torch.load(p,map_location=dev,weights_only=False);n=C['step'];a=C['args'];st=[C[k].to(dev).float() for k in('obs_mean','obs_std','y_mean','y_std')]
    pi=ActorNet(17,6,a['act_width']).to(dev);V=ValueNet(17,a['h_width']).to(dev);B=BodyNet(17,6,a['body_width']).to(dev)
    for net,k in((pi,'actor'),(V,'value'),(B,'body')):net.load_state_dict(C[k])
    act=lambda s:pi(T(s),*st[:2]).cpu().numpy();h=lambda s:V(T(s),*st[:2]).cpu().numpy();g=np.random.default_rng(1)
    def rows(s,x):
        z=[step(si,xi) for si,xi in zip(s,x)];return np.array([v[1] for v in z])+h(np.array([v[0] for v in z]))-h(s)
    I=np.arange(n-1000,n);s=S[I];m=act(s);ns=lambda c:np.clip(m+c*g.standard_normal(m.shape),-1,1).astype(np.float32)
    out={'m':rows(s,m).mean()};
    for c in(.03,.1,.2):out['m+noise %.2f'%c]=np.mean([rows(s,ns(c)).mean() for _ in range(3)])
    out['issued']=(Rw[I]+h(Sn[I])-h(s)).mean()
    # the rule's own path: noise-free and noisy, 6 fresh starts of 500 turns
    for c in(0,.1):
        v=[]
        for k in range(6):
            env.reset(seed=k);o=env._get_obs();P=[];r=0
            for t in range(500):
                u=np.clip(act(o[None])[0]+c*g.standard_normal(6),-1,1).astype(np.float32);P.append(o);o,rr,*_=env.step(u);r+=rr
            P=np.array(P);v.append((r/500,rows(P,act(P)).mean()))
        v=np.array(v).mean(0);out['own path, noise %.1f'%c]='true pay %.2f, row at m %.2f'%tuple(v)
    print(os.path.basename(p)[5:9],'rho %.2f |'%C['rho'],' | '.join(k+' '+(v if isinstance(v,str) else '%.2f'%v) for k,v in out.items()),end='')
    if n<20000:   # the next 1000 rows, not yet seen: how wrong was the value there?
        J=np.arange(n,n+1000);s=S[J];mm=act(s);r1,f1=B.predict(T(s),T(mm),*st);r0,f0=B.predict(T(s),T(A[J]),*st)
        e=Rw[J]+h(Sn[J])+(r1-r0).cpu().numpy()+h(f1.cpu())-h(f0.cpu())-C['rho']-h(s);print(' | miss on the next 1,000 unseen rows: mean %.2f rms %.2f'%(e.mean(),np.sqrt((e**2).mean())),end='')
    print(flush=True)

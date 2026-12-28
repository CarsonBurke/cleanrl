"""Measurement only, frozen nets. From lived places, play 200 real turns with (0) the shared actor m, (k) m moved up the agent's own one-step
curve r^(s,a)+h(f^(s,a)) at the place it is in, by k ascent steps on the act alone, within the act limits. Does the act fitted to this place do better?"""
import sys,os,numpy as np,torch,gymnasium as gym,time
sys.path.insert(0,'/var/tmp/oab/neon')
from one_life_neural_every_step_v1 import ActorNet,BodyNet,ValueNet
dev='cuda';p=sys.argv[1];d=os.path.dirname(p);t0=time.time();N=32;H=200
R=torch.load(d+'/life_rows.pt',map_location='cpu',weights_only=False);S=R['S'].numpy()
C=torch.load(p,map_location=dev,weights_only=False);n=C['step'];a=C['args'];st=[C[k].to(dev).float() for k in('obs_mean','obs_std','y_mean','y_std')]
pi=ActorNet(17,6,a['act_width']).to(dev);V=ValueNet(17,a['h_width']).to(dev);B=BodyNet(17,6,a['body_width']).to(dev)
for net,k in((pi,'actor'),(V,'value'),(B,'body')):
    net.load_state_dict(C[k]);net.requires_grad_(False)
back=np.cos(S[:n,1])<0;g=np.random.default_rng(3);E=[gym.make('HalfCheetah-v4').unwrapped for _ in range(N)]
for e in E:e.reset(seed=0)
pool={'back':np.flatnonzero(back)[-1500:],'up':np.flatnonzero(~back)[-1500:]}
start={k:g.choice(v,N,replace=len(v)<N) for k,v in pool.items() if len(v)>20}
def act(o,k,lr):
    s=torch.as_tensor(o,dtype=torch.float32,device=dev);m=pi(s,*st[:2])
    if k==0:return m.cpu().numpy(),0.,0.
    x=m.clone().requires_grad_(True);opt=torch.optim.Adam([x],lr=lr)
    f=lambda z:(lambda r,y:r+V(y,*st[:2]))(*B.predict(s,z,*st));q0=f(m)
    for _ in range(k):
        gr,=torch.autograd.grad(-f(x).sum(),x);x.grad=gr;opt.step()
        with torch.no_grad():x.clamp_(-1,1)
    x=x.detach();q=f(x);x=torch.where((q>q0)[:,None],x,m)
    return x.cpu().numpy(),float((q-q0).clamp(min=0).mean()),float((x-m).square().mean().sqrt())
print(os.path.basename(p),'rho %.2f'%C['rho'])
for w,I in start.items():
    base=None
    for k,lr in((0,0),(2,.05),(8,.05),(30,.05)):
        o=S[I].astype(np.float64).copy();ret=np.zeros(N);got=np.zeros(N,bool);G=[];M=[]
        for e,s in zip(E,o):e.set_state(np.r_[0.,s[:8]],s[8:])
        for t in range(H):
            u,dq,mv=act(o,k,lr);G.append(dq);M.append(mv)
            for i,e in enumerate(E):
                o[i],r,*_=e.step(u[i].astype(np.float32));ret[i]+=r
            c=np.cos(o[:,1])>0;got|=c
        base=ret if k==0 else base;df=ret-base
        print('  from %-4s ascent %2d: return over 200 turns %7.1f (gain %+.1f +- %.1f) | ever upright %d/%d, upright at end %d | curve promises %.2f a turn, act moved rms %.2f'%(w,k,ret.mean(),df.mean(),df.std()/N**.5,got.sum(),N,c.sum(),np.mean(G),np.mean(M)),flush=True)
print('t',round(time.time()-t0))

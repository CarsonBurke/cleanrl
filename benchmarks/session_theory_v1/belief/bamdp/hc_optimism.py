"""Why does rho exceed real pay? Measurement only. At lived places compare the curve r^(s,x)+h(f^(s,x)) with the same h at the
simulator's true landing, for x = act issued then, current act m, m+noise. Then the true average pay of the current rule."""
import sys,glob,os,numpy as np,torch,gymnasium as gym,time
sys.path.insert(0,'/var/tmp/oab/neon')
from one_life_neural_every_step_v1 import ActorNet,BodyNet,ValueNet
torch.set_grad_enabled(False);dev='cuda';d=sys.argv[1];t0=time.time()
R=torch.load(d+'/life_rows.pt',map_location='cpu',weights_only=False);env=gym.make('HalfCheetah-v4').unwrapped
def step(o,a):
    env.set_state(np.r_[0.,o[:8]].astype(np.float64),o[8:].astype(np.float64));n,r,*_=env.step(a);return n,r
S,A,Rw,Sn=[R[k].numpy() for k in('S','A','R','Sn')]
q=np.random.default_rng(0).integers(0,20000,300);z=[step(S[i],A[i]) for i in q]
print('replay check: median and max landing miss',np.median([abs(x[0]-Sn[i]).max() for x,i in zip(z,q)]),max(abs(x[0]-Sn[i]).max() for x,i in zip(z,q)),'pay miss',max(abs(x[1]-Rw[i]) for x,i in zip(z,q)))
T=lambda x:torch.as_tensor(np.asarray(x),dtype=torch.float32,device=dev)
for p in sorted(glob.glob(d+'/ckpt_ep*.pt')):
    C=torch.load(p,map_location=dev,weights_only=False);n=C['step'];a=C['args'];st=[C[k].to(dev).float() for k in('obs_mean','obs_std','y_mean','y_std')]
    pi=ActorNet(17,6,a['act_width']).to(dev);V=ValueNet(17,a['h_width']).to(dev);B=BodyNet(17,6,a['body_width']).to(dev)
    for net,k in((pi,'actor'),(V,'value'),(B,'body')):net.load_state_dict(C[k])
    act=lambda s:pi(T(s),*st[:2]).cpu().numpy();h=lambda s:V(T(s),*st[:2]).cpu().numpy()
    g=np.random.default_rng(1)
    def roll(std,starts,H):
        # independent copies stepped one by one so that the actor runs in one batch
        E=[gym.make('HalfCheetah-v4').unwrapped for _ in starts];o=[]
        for k,(e,s) in enumerate(zip(E,starts)):
            o0,_=e.reset(seed=k)
            if s is not None:e.set_state(np.r_[0.,s[:8]].astype(np.float64),s[8:].astype(np.float64));o0=e._get_obs()
            o.append(o0)
        o=np.array(o);out=np.zeros((len(E),H))
        for t in range(H):
            u=np.clip(act(o)+std*g.standard_normal((len(E),6)),-1,1).astype(np.float32)
            for k,e in enumerate(E):
                o[k],out[k,t],*_=e.step(u[k])
        return out
    det,noi=roll(0,[None]*8,1000),roll(a['act_std'],[None]*8,1000)
    print('%s rho %.2f | true pay a turn from 8 fresh starts: no noise %.2f, with noise %.2f (each %s)'%(os.path.basename(p),C['rho'],det.mean(),noi.mean(),np.round(det.mean(1),1)))
    for name,I in(('last 1000 rows',g.integers(n-1000,n,400)),('whole life',g.integers(0,n,400))):
        s=S[I];m=act(s);res=[]
        for lab,x in(('issued',A[I]),('m',m),('m+noise',np.clip(m+.1*g.standard_normal(m.shape),-1,1).astype(np.float32))):
            r,f=[v.cpu().numpy() for v in B.predict(T(s),T(x),*st)];tr=[step(si,xi) for si,xi in zip(s,x)]
            hn=h(np.array([v[0] for v in tr]));dr=r-np.array([v[1] for v in tr]);dh=h(f)-hn
            res.append('%s: pay %+.2f value %+.2f (sd %.2f, 90%% %.2f)'%(lab,dr.mean(),dh.mean(),dh.std(),np.quantile(abs(dh),.9)))
            if lab=='m':true=np.array([v[1] for v in tr])+hn-h(s)
        print('   %-15s curve minus truth |'%name,' | '.join(res),'| rows would give rho %.2f with true landings'%true.mean(),'| |issued-m| rms %.2f'%np.sqrt(((A[I]-m)**2).mean()))
    print('   t',round(time.time()-t0),flush=True)

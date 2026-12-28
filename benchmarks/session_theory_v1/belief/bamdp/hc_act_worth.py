"""Measurement only. True effect of one changed act on later pay: at real recent places the act m(s) is moved by +-.1 on one joint for one turn, then the
frozen rule goes on. Half the difference in summed pay after H turns, against what the agent's own model says. One place, six joints."""
import sys,time,numpy as np,torch,gymnasium as gym,warnings
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0,'.');dev='cuda';d,ep=sys.argv[1],int(sys.argv[2]);t0=time.time();N,T,c=160,200,.1
L=torch.load(d+'/life_rows.pt',map_location=dev,weights_only=False);C=torch.load(d+'/ckpt_ep%02d.pt'%ep,map_location=dev,weights_only=False);n=C['step'];a=C['args'];st=[C[k].to(dev).float() for k in('obs_mean','obs_std','y_mean','y_std')]
from cleanrl.one_life_neural_v5 import WorthNet,ActorNet
from cleanrl.one_life_neural_v4 import BodyNet,ValueNet
pi=ActorNet(17,6,a['act_width']).to(dev);pi.load_state_dict(C['actor']);z=lambda s:((s-st[0])/st[1]).clamp(-10,10)
if 'worth' in C:
    q=WorthNet(17,6,a['q_width']).to(dev);q.load_state_dict(C['worth']);Q=lambda s,x:q.net(torch.cat([z(s),x],-1))[:,0]
else:
    B=BodyNet(17,6,a['body_width']).to(dev);B.load_state_dict(C['body']);V=ValueNet(17,a['h_width']).to(dev);V.load_state_dict(C['value'])
    def Q(s,x):r,f=B.predict(s,x,*st);return r+V(f,*st[:2])
torch.set_grad_enabled(False);g=np.random.default_rng(3);s=L['S'].float()[n-3000:n][torch.as_tensor(g.choice(3000,N,replace=False),device=dev)];m=pi(s,*st[:2])
I=c*torch.eye(6,device=dev);U=torch.stack([(m[:,None]+I).clamp(-1,1),(m[:,None]-I).clamp(-1,1)],1).reshape(-1,6);S0=s.repeat_interleave(12,0);M=len(U)
K=6;E=[gym.make('HalfCheetah-v4').unwrapped for _ in range(M)];o=S0.double().cpu().numpy();G=np.zeros((T,M))
for e in E:e.reset(seed=0)
def one(k,u,t):
    for i in range(k,M,K):o[i],G[t,i],*_=E[i].step(u[i])
for e,x in zip(E,o):e.set_state(np.r_[0.,x[:8]],x[8:])
with ThreadPoolExecutor(K) as pool:
    for t in range(T):
        u=(U if t==0 else pi(torch.as_tensor(o,dtype=torch.float32,device=dev),*st[:2])).cpu().numpy();list(pool.map(lambda k:one(k,u,t),range(K)))
w=lambda x:(x.reshape(N,2,6)[:,0]-x.reshape(N,2,6)[:,1])/2
D=np.array([w(x) for x in G.cumsum(0)]);p=w(Q(S0,U).cpu().numpy());cc=lambda x,y:np.corrcoef(x.ravel(),y.ravel())[0,1]
print('%s ep%02d | pay a turn %.2f | model: size of effect %.2f'%(d.split('/')[-1],ep,G[-50:].mean(),p.std()))
for H in(1,2,5,10,20,50,100,200):
    x=D[H-1];print('  after %3d turns: true effect rms %6.2f (median |.| %.2f) | corr with model %+.2f, sign agrees %.2f | corr with effect after 200 %+.2f | mean over places, joints: %s'%(H,(x**2).mean()**.5,np.median(abs(x)),cc(x,p),(np.sign(x)==np.sign(p)).mean(),cc(x,D[-1]),np.round(x.mean(0),2)),flush=True)
print('  model, mean over places, joints:',np.round(p.mean(0),2),'| %.0fs'%(time.time()-t0))

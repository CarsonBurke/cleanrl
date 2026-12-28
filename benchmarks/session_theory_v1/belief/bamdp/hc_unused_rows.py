"""Measurement only. Of what a stalled life loses, how much is knowledge its rows held and it did not use? The life stops at n rows; the same agent goes on
learning from those rows alone, no new turn, from its weights then. True return of its rule (no noise, 1,000 turns, 8 real starts) as it goes on.
A rise shows unused knowledge. No rise does not prove the rows lack it: learning on fixed rows can also mislead itself."""
import sys,time,importlib,numpy as np,torch,gymnasium as gym
sys.path.insert(0,'.');mod=importlib.import_module('cleanrl.'+sys.argv[1]);d,ep,turns=sys.argv[2],int(sys.argv[3]),int(sys.argv[4]);dev=torch.device('cuda')
L=torch.load(d+'/life_rows.pt',map_location=dev,weights_only=False);C=torch.load(d+'/ckpt_ep%02d.pt'%ep,map_location=dev,weights_only=False);n=C['step']
a=mod.Args(**{k:v for k,v in C['args'].items() if k in mod.Args.__dataclass_fields__});mod.configure_runtime(cudnn_deterministic=True,matmul_precision='highest',allow_tf32=False)
torch.manual_seed(1);G=mod.Agent(a,17,6,dev,capture=False);m=list(G.modules)
if 'worth' in C:m[0].load_state_dict(C['worth']);m[1].load_state_dict(C['actor']);nets=[G.worth,G.actor];pi=m[1]
else:
    m[0][0].load_state_dict(C['body']);m[1].load_state_dict(C['value']);m[2].load_state_dict(C['actor']);nets=[*G.bodies,G.value,G.actor];pi=m[2]
for f in nets:f.sync()
st=[C[k].cpu().numpy().ravel() for k in('obs_mean','obs_std','y_mean','y_std')];S,A,R,Sn=[L[k][:n].float() for k in('S','A','R','Sn')]
row=torch.cat([S,A,Sn,Sn-S,R[:,None]],1);last=torch.cat([row[-1].cpu(),Sn[-1].cpu(),torch.as_tensor(np.concatenate(st)),torch.tensor([float(n)])]).float()
G.inbox[:]=last.numpy();G.rho.fill_(float(C['rho']));G.life[:n]=row
E=[gym.make('HalfCheetah-v4').unwrapped for _ in range(8)]
@torch.no_grad()
def score():
    o=np.array([e.reset(seed=100+i)[0] for i,e in enumerate(E)]);g=np.zeros(8)
    for t in range(1000):
        u=pi(torch.as_tensor(o,dtype=torch.float32,device=dev),torch.as_tensor(st[0],device=dev),torch.as_tensor(st[1],device=dev)).cpu().numpy()
        for i,e in enumerate(E):o[i],r,*_=e.step(u[i]);g[i]+=r
    return g
r=L['ep_returns'];print('%s ep%02d, %d rows; it earned %.0f in the last 5 episodes, %.0f in the 10 after, %.0f in the last 10 of its life'%(d.split('/')[-1],ep,n,np.mean(r[ep-4:ep+1]),np.mean(r[ep+1:ep+11]),np.mean(r[-10:])))
g=score();print('  more learning turns %6d: return %6.0f (worst %.0f, best %.0f)'%(0,g.mean(),g.min(),g.max()),flush=True);t0=time.time()
for k in range(5):
    for _ in range(turns//5):G.draw();G.turn()
    g=score();print('  more learning turns %6d: return %6.0f (worst %.0f, best %.0f) rho %.2f, %.0fs'%((k+1)*turns//5,g.mean(),g.min(),g.max(),float(G.rho),time.time()-t0),flush=True)

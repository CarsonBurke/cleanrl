"""Item 242. Lead's own reading of Neon's noise wall from the saved 50216 lives: spread of (pay after turn t - forecast), forecast from the past
only (pay a turn in the last finished episode times turns counted), for pay counted to the life's end, the episode's end, or k turns.
Turns for 2 SE on one shared slope of size A=4 a unit of act luck = 4 RMS^2/A^2. Also 224's trap: slope of loss in |W|^2 at nought."""
import torch, numpy as np
d=torch.load('/var/tmp/oab/neon/one_life_shared_q_v2/one_life_shared_q_v2_b256/traj_life.pt',map_location='cpu',weights_only=False)
x=d if torch.is_tensor(d) else next(v for v in d.values() if torch.is_tensor(v) and v.ndim==3 and v.shape[-1]==41)
r=x[...,40].double().numpy(); r=r if r.shape[0]==8 else r.T; T=r.shape[1]; L=1000; ep=r.reshape(8,-1,L).sum(2)/L; prev=np.repeat(np.concatenate([np.zeros((8,1)),ep[:,:-1]],1),L,1)
c=np.concatenate([np.zeros((8,1)),np.cumsum(r,1)],1); t=np.arange(T)
def row(name,end):
    e=c[:,end]-c[:,t]-(end-t)*prev; m=np.sqrt((e[:,L:]**2).mean()); n=4*m*m/16; print(f"{name:14s} RMS {m:9.1f}  turns for 2 SE {n:14.0f}  lives {n/T:10.3f}")
print('shape',r.shape,'last episodes',np.round(ep[:,-1]*L)); row('life end',np.full(T,T)); row('episode end',(t//L+1)*L)
for k in(10,30,100): row(f'{k} turns',np.minimum(t+k,(t//L+1)*L))
for pr in(.04,.1):
    w=1e-4; s=40; print('price',pr,'loss change per |W|^2 at nought %.3f'%((-w/(w*(1+s)+1)+pr*.5*np.log(1+w*(1+s)))/w))

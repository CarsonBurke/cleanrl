import sys,torch,numpy as np,glob
from torch.func import functional_call
sys.path.insert(0,'.')
from cleanrl.td7.encoderdoubt.td7_encoder_tape_v1 import Actor,Encoder
P='runs/HalfCheetah-v4__td7_encoder_tape_v1__1__1798200259/'
A=Actor(18,6,state_dependent=True);N=Encoder(18,6);c=torch.load(P+'step_700000.cleanrl_model',map_location='cpu',weights_only=False);N.load_state_dict(c['fixed_encoder'])
f=lambda p,s:'%.4f'%functional_call(A,p,(s,N.zs(s)))[1].exp().mean().item()
with torch.no_grad():
    for a in('price','small'):
        for r in('3e-05','3e-04'):
            C=torch.load(f'/var/tmp/oab/leak/crit_{a}_{r}_0.pt',map_location='cpu');SN=torch.load(f'/var/tmp/oab/leak/snap_{a}_{r}_0.pt',map_location='cpu');s=C['X'][-2000:,:18]
            print(a,r,'spread at turns 0,1k,3k,6k,9k,12k',[f(SN[i],s) for i in(0,10,30,60,90,120)])
    L=np.memmap(P+'life.f32',dtype='f4',mode='r').reshape(-1,44)
    E=Encoder(18,6)
    for k in range(100,1100,100):
        try:c=torch.load(P+f'step_{k*1000}.cleanrl_model',map_location='cpu',weights_only=False)
        except FileNotFoundError:continue
        E.load_state_dict(c['fixed_encoder']);A.load_state_dict(c['actor']);x=torch.tensor(np.array(L[k*1000-2000:k*1000]));m,l=A(x[:,:18],E.zs(x[:,:18]));print('run',k,'k spread %.4f, pay %.2f'%(l.exp().mean(),x[:,42].mean()))

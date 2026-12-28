"""Is a Gaussian memory over the body's own last-layer features honest about its next errors? Rows only, no simulator.
Weights prior sd and leftover sd come from the evidence of the lived rows (no hand-set value). Scored on the next 1,000 unseen rows."""
import sys,os,numpy as np,torch
sys.path.insert(0,'/var/tmp/oab/neon')
from one_life_neural_every_step_v1 import BodyNet
torch.set_grad_enabled(False);dev='cuda'
def rank(x):return x.argsort().argsort().double()
def corr(a,b):a=a-a.mean();b=b-b.mean();return float((a*b).sum()/(a.norm()*b.norm()))
for arm in('A','B'):
    d='/var/tmp/oab/neon/one_life_neural_v1_%s_s1_std0.1'%arm;R=torch.load(d+'/life_rows.pt',map_location=dev,weights_only=False)
    S,A,Y=R['S'].float(),R['A'].float(),torch.cat([R['Sn'].float()-R['S'].float(),R['R'].float()[:,None]],1)
    for ep in(2,5,10,15):
        C=torch.load(d+'/ckpt_ep%02d.pt'%ep,map_location=dev,weights_only=False);n=C['step'];om,os_,ym,ys=[C[k].to(dev).float() for k in('obs_mean','obs_std','y_mean','y_std')]
        B=BodyNet(17,6,C['args']['body_width']).to(dev);B.load_state_dict(C['body']);last=[m for m in B.modules() if isinstance(m,torch.nn.Linear)][-1];box={}
        last.register_forward_hook(lambda m,i,o:box.__setitem__('f',i[0]))
        def feat(q):
            p=B.forward_norm(S[q],A[q],om,os_);return torch.cat([box['f'],torch.ones(len(p),1,device=dev)],1).double(),p.double()
        new=slice(n,n+1000);F,p=feat(slice(0,n));Fn,pn=feat(new);y=((Y[:n]-ym)/ys).double();yn=((Y[new]-ym)/ys).double()
        L,U=torch.linalg.eigh(F.T@F);L=L.clamp(min=0);Z=U.T@F.T@y;yy=(y*y).sum(0);best=None
        # evidence for each output over prior precision ratio r=noise/prior variance; noise variance profiled out
        rs=torch.logspace(-8,6,85,device=dev,dtype=torch.float64);k=len(L)
        s2=(yy[None]-((Z**2)[None]/(L[None,:,None]+rs[:,None,None])).sum(1)).clamp(min=1e-12)/n
        ev=-.5*n*torch.log(s2)-.5*(torch.log(L[None]+rs[:,None]).sum(1)-k*torch.log(rs))[:,None];j=ev.argmax(0)
        r=rs[j];s=s2[j,torch.arange(18,device=dev)];W=Z/(L[:,None]+r[None]);G=(Fn@U)**2
        epi=(G@(1/(L[:,None]+r[None])))*s[None];mean=(Fn@U)@W;e=(mean-yn)**2;en=(pn-yn)**2;v=epi+s[None]
        back=torch.cos(S[new][:,1])<0;tot=e.sum(1);te=epi.sum(1);tv=v.sum(1);f=lambda x,m:float(x[m].mean()) if m.any() else float('nan')
        print('%s ep%02d | next-row err^2 a turn: net %.3f, memory %.3f | memory expected %.3f (weights %.3f, leftover %.3f) | rank corr of weight-uncertainty with real err^2 %+.2f | err^2 / expected: up %.1f, back %.1f (n %d) | top tenth by uncertainty holds %.0f%% of the error'%(
          arm,ep,en.sum(1).mean(),tot.mean(),tv.mean(),te.mean(),s.sum(),corr(rank(te),rank(tot)),f(tot,~back)/f(tv,~back),f(tot,back)/f(tv,back),int(back.sum()),100*float(tot[te.topk(100).indices].sum()/tot.sum())),flush=True)

"""Can the belief level itself by scoring its own misses before learning from them? Misses on the 1,000 rows after one checkpoint set the
confidence (variance = a + b * weight uncertainty, by likelihood); it is then used, unchanged, after the NEXT checkpoint. Rows only."""
import sys,numpy as np,torch
sys.path.insert(0,'/var/tmp/oab/neon')
from one_life_neural_every_step_v1 import BodyNet
torch.set_grad_enabled(False);dev='cuda'
def stats(arm,ep):
    d='/var/tmp/oab/neon/one_life_neural_v1_%s_s1_std0.1'%arm;R=torch.load(d+'/life_rows.pt',map_location=dev,weights_only=False)
    S,A,Y=R['S'].float(),R['A'].float(),torch.cat([R['Sn'].float()-R['S'].float(),R['R'].float()[:,None]],1)
    C=torch.load(d+'/ckpt_ep%02d.pt'%ep,map_location=dev,weights_only=False);n=C['step'];om,os_,ym,ys=[C[k].to(dev).float() for k in('obs_mean','obs_std','y_mean','y_std')]
    B=BodyNet(17,6,C['args']['body_width']).to(dev);B.load_state_dict(C['body']);last=[m for m in B.modules() if isinstance(m,torch.nn.Linear)][-1];box={}
    last.register_forward_hook(lambda m,i,o:box.__setitem__('f',i[0]));q=slice(n,n+1000)
    ft=lambda q:(B.forward_norm(S[q],A[q],om,os_).double(),torch.cat([box['f'],torch.ones(len(box['f']),1,device=dev)],1).double())
    p,F=ft(slice(0,n));pn,Fn=ft(q);y=((Y[:n]-ym)/ys).double();yn=((Y[q]-ym)/ys).double();G=F.T@F;L,U=torch.linalg.eigh(G);L=L.clamp(min=0);k=len(L)
    Z=U.T@F.T@y;yy=(y*y).sum(0);rs=torch.logspace(-8,6,85,device=dev,dtype=torch.float64)
    s2=(yy[None]-((Z**2)[None]/(L[None,:,None]+rs[:,None,None])).sum(1)).clamp(min=1e-12)/n
    ev=(-.5*n*torch.log(s2)).sum(1)-9*(torch.log(L[None]+rs[:,None]).sum(1)-k*torch.log(rs));r=rs[ev.argmax()]
    lev=((Fn@U)**2/(L+r)).sum(1);s=s2[ev.argmax()]           # one shape for all outputs: covariance lev, times a size per output
    return lev,(pn-yn)**2,s,torch.cos(S[q][:,1])<0,((p-y)**2).mean(0)
def fit(lev,e2):                                             # a,b per output by Gaussian log score on misses
    x=torch.stack([torch.log(e2.mean(0)*.5+1e-9),torch.log(e2.mean(0)*.5/lev.mean()+1e-9)]).requires_grad_(True);o=torch.optim.LBFGS([x],max_iter=200,line_search_fn='strong_wolfe')
    def c():
        o.zero_grad();v=x[0].exp()+x[1].exp()*lev[:,None];l=(v.log()+e2/v).mean();l.backward();return l
    with torch.enable_grad():o.step(c)
    return x.detach().exp()
def score(v,e2):return float(-.5*(v.log()+e2/v).sum(1).mean())
for arm in('A','B'):
    D={ep:stats(arm,ep) for ep in(2,5,10,15)}
    for i,ep in enumerate((5,10,15)):
        lev,e2,s,back,tr=D[ep];pe=(2,5,10)[i];pl,p2,*_=D[pe]
        a,b=fit(pl,p2);cand={'own evidence':s[None]*(1+lev[:,None]),'one level from past misses':p2.mean(0)[None].expand_as(e2),'levelled belief':a[None]+b[None]*lev[:,None]}
        P=[fit(D[e][0],D[e][1]) for e in(2,5,10)[:i+1]]
        r=lambda v,m:float((e2[m]/v[m]).mean()) if m.any() else float('nan')
        t=lev.argsort();q=t[-100:]
        print('%s trained on misses after ep%02d, judged after ep%02d (back %d)'%(arm,pe,ep,back.sum()))
        for k,v in cand.items():print('   %-28s log score %9.1f | err^2/expected (1 is honest): up %7.2f back %7.2f | most uncertain tenth %7.2f, least %6.2f'%(k,score(v,e2),r(v,~back),r(v,back),r(v,q),r(v,t[:100])),flush=True)

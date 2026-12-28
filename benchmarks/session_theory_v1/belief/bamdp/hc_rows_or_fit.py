"""Measurement only. What do the body's slopes in the act lack: varied acts, more rows, or more fitting? From one checkpoint, train the WHOLE body
2,000 further steps (fresh Adam, batch 256, replay of all rows) after adding 1,000 one-turn rows at real places with act = issued act + departure.
Slopes are judged at 300 of the next 1,000 places, whose lived rows are never trained on except in the row 'the lived rows there'."""
import sys,copy,numpy as np,torch
sys.argv=[sys.argv[0]]+sys.argv[1:]
src=open(__file__.rsplit('/',1)[0]+'/hc_belief_slopes.py').read().split("rk=lambda")[0];exec(src)
ep=int(sys.argv[2]);C=torch.load(d+'/ckpt_ep%02d.pt'%ep,map_location=dev,weights_only=False);n=C['step'];om,os_,ym,ys=[C[k].to(dev).float() for k in('obs_mean','obs_std','y_mean','y_std')]
B0=BodyNet(17,6,C['args']['body_width']).to(dev);B0.load_state_dict(C['body']);V=ValueNet(17,C['args']['h_width']).to(dev);V.load_state_dict(C['value'])
torch.manual_seed(0);j=n+1000+torch.randperm(1000,device=dev)[:300];sj,mj=S[j],A[j];Tj=true_slope(sj,mj).float()/ys;back=torch.cos(sj[:,1])<0
with torch.enable_grad():l=(sj+Y[j][:,:-1]).requires_grad_(True);w=torch.cat([torch.autograd.grad(V(l,om,os_).sum(),l)[0],torch.ones(300,1,device=dev)],1)*ys
yt=(Y[j]-ym)/ys
def judge(B):
    Jb=vmap(jacfwd(lambda s,a:B.net(torch.cat([((s-om)/os_).clamp(-10,10),a])),1))(sj,mj).transpose(1,2);e=Jb-Tj;q,t=torch.einsum('rao,ro->ra',Jb,w),torch.einsum('rao,ro->ra',Tj,w)
    c=torch.nn.functional.cosine_similarity(q,t);return 'slope err/size %.2f | cos of pay slope %.2f | landing miss rms %.2f'%(float((e**2).sum()/(Tj**2).sum())**.5,float(c.mean()),float((B.forward_norm(sj,mj,om,os_)-yt).square().mean())**.5)
def train(xs,xa,xy,steps=2000):
    B=copy.deepcopy(B0);s,a,y=torch.cat([S[:n],xs]),torch.cat([A[:n],xa]),torch.cat([Y[:n],xy]);y=(y-ym)/ys;o=torch.optim.AdamW(B.parameters(),1e-3,weight_decay=1e-4,fused=True);idx=torch.randint(len(s),(steps,256),device=dev)
    with torch.enable_grad():
        for u in range(steps):
            k=idx[u];l=(B.forward_norm(s[k],a[k],om,os_)-y[k]).square().mean();o.zero_grad();l.backward();torch.nn.utils.clip_grad_norm_(B.parameters(),.5);o.step()
    return B
i=torch.arange(n,n+1000,device=dev);z=lambda k:(S[:0],A[:0],Y[:0]);print('%s ep%02d, %d rows, judged places on back %.2f'%(arm,ep,n,back.float().mean()));print('  %-28s'%'as it was',judge(B0),flush=True)
def go(k,x,st=2000):torch.manual_seed(1);print('  %-28s'%k,judge(train(*x,st)),flush=True)
go('no new rows',z(0))
u=torch.randn(1000,6,device=dev)
for c in(0,.1,.3,1.):x=(A[i]+c*u).clamp(-1,1);go('new rows, departure %.1f'%c,(S[i],x,true(S[i],x).float()))
X=torch.cat([S[i]]*4);x=(A[i].repeat(4,1)+.3*torch.randn(4000,6,device=dev)).clamp(-1,1);go('4 acts at each place, .3',(X,x,true(X,x).float()))
o=n+2000+torch.randperm(max(1,20000-n-2000),device=dev)[:4000] if n<16000 else None
if o is not None:go('4,000 later lived rows',(S[o],A[o],Y[o]))
go('the lived rows there',(S[n+1000:n+2000],A[n+1000:n+2000],Y[n+1000:n+2000]))

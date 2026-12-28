"""Measurement only. The actor climbs a slope of the body. Is the slope of the MEAN of many fits better than the slope of one fit? All nets see
only the first n lived rows (fresh start, AdamW 1e-3, batch 256). True slopes from the simulator at 300 of the next 1,000 places."""
import sys,math,numpy as np,torch
src=open(__file__.rsplit('/',1)[0]+'/hc_belief_slopes.py').read().split("rk=lambda")[0];exec(src)
ep,form=int(sys.argv[2]),sys.argv[3];M,steps=16,12000;C=torch.load(d+'/ckpt_ep%02d.pt'%ep,map_location=dev,weights_only=False);n=C['step'];om,os_,ym,ys=[C[k].to(dev).float() for k in('obs_mean','obs_std','y_mean','y_std')]
V=ValueNet(17,C['args']['h_width']).to(dev);V.load_state_dict(C['value']);torch.manual_seed(0)
j=n+torch.randperm(1000,device=dev)[:300];sj,mj=S[j],A[j];Tj=true_slope(sj,mj).float()/ys;Tw=true_slope(sj,mj,.3).float()/ys;back=torch.cos(sj[:,1])<0
with torch.enable_grad():l=(sj+Y[j][:,:-1]).requires_grad_(True);w=torch.cat([torch.autograd.grad(V(l,om,os_).sum(),l)[0],torch.ones(300,1,device=dev)],1)*ys
yt=(Y[j]-ym)/ys;X=torch.cat([((S[:n]-om)/os_).clamp(-10,10),A[:n]],1);yn=(Y[:n]-ym)/ys;xj=torch.cat([((sj-om)/os_).clamp(-10,10),mj],1)
def judge(Jb,y,k):
    q,t=torch.einsum('rao,ro->ra',Jb,w),torch.einsum('rao,ro->ra',Tj,w);c=torch.nn.functional.cosine_similarity(q,t,dim=1)
    print('  %-34s slope err/size %.2f | cos of pay slope %.2f | landing miss rms %.3f'%(k,float(((Jb-Tj)**2).sum()/(Tj**2).sum())**.5,float(c.mean()),float((y-yt).square().mean())**.5),flush=True)
# M nets at once
W=256;act=torch.nn.functional.silu;ln=lambda z,g,b:torch.nn.functional.layer_norm(z,(W,))*g+b
def init():
    P=[];pr=23 if form!='affine' else 17
    for _ in range(3):P+=[torch.stack([torch.nn.init.orthogonal_(torch.empty(pr,W,device=dev),2**.5) for _ in range(M)]),torch.zeros(M,1,W,device=dev),torch.ones(M,1,W,device=dev),torch.zeros(M,1,W,device=dev)];pr=W
    o=18*(7 if form=='affine' else 1);return [p.requires_grad_(True) for p in P+[torch.zeros(M,W,o,device=dev),torch.zeros(M,1,o,device=dev)]]
def net(P,x):                                                # x: M,batch,23
    a=x[...,17:];z=x if form!='affine' else x[...,:17]
    for i in range(3):z=act(ln(z@P[4*i]+P[4*i+1],P[4*i+2],P[4*i+3]))
    o=z@P[-2]+P[-1]
    if form=='affine':o=o.reshape(*o.shape[:-1],7,18);o=o[...,0,:]+(a[...,None]*o[...,1:,:]).sum(-2)
    return o
def slopes(P):
    out=[];x=xj.expand(M,-1,-1).clone()
    for c in range(18):
        with torch.enable_grad():x.requires_grad_(True);out.append(torch.autograd.grad(net(P,x)[...,c].sum(),x)[0][...,17:])
    return torch.stack(out,-1),net(P,x.detach())             # M,rows,acts,outputs
P=init();opt=torch.optim.AdamW(P,1e-3,weight_decay=1e-4,fused=True);avg=[p.detach().clone() for p in P]
print('%s ep%02d %s, %d rows, judged places on back %.2f | slope over +-.05 against over +-.3: err/size %.2f'%(arm,ep,form,n,back.float().mean(),float(((Tj-Tw)**2).sum()/(Tj**2).sum())**.5));B0=Ck(ep)
judge(B0.J(sj,mj).float()@B0.W[:, :].float(),(B0.feat(sj,mj)@B0.W).float(),"the agent's own body")
for u in range(steps):
    k=torch.randint(n,(M,256),device=dev)
    with torch.enable_grad():l=(net(P,X[k])-yn[k]).square().mean((1,2)).sum()
    g=torch.autograd.grad(l,P);nm=torch.sqrt(sum(z.square().flatten(1).sum(1) for z in g));cl=(.5/(nm+1e-6)).clamp(max=1)
    for p,z in zip(P,g):p.grad=z*cl.view(-1,*[1]*(z.dim()-1))
    opt.step();r=min(1-1/(u+1),.9995)
    torch._foreach_mul_(avg,r);torch._foreach_add_(avg,[p.detach() for p in P],alpha=1-r)
for k,Q in(('newest weights',P),('averaged weights',avg)):
    J,y=slopes(Q);judge(J[0],y[0],k+', one net')
    for m in(2,4,16):judge(J[:m].mean(0),y[:m].mean(0),k+', mean of %d'%m)

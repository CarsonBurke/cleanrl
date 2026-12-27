# What the price with doubt over all weights is on kept lives: slopes and bends in the acts, leverage, how many directions of Omega matter, seconds.
import sys, time, numpy as np, torch
from cleanrl.shared.runtime import configure_runtime
from cleanrl.shared.td7_stack import NETS, actor_net, kind, layouts, views, zs_net, zsa_net
from cleanrl.shared.td7_tangent import tangent, spreads
from cleanrl.shared.td7_whole_life import clock, omega
configure_runtime(); dev="cuda"; G=.99; LIFE=400000
tab={n:t for n,(t,_) in layouts(17,6,18,256,256).items()}
def tic(): torch.cuda.synchronize(); return time.time()
for n in (30000,100000,300000):
  kept=torch.load(f"/var/tmp/oab/leak/kept_{n}.pt",weights_only=False)
  for D in (4096,):
    net={k:views(kept[k].to(dev),tab[kind(k)],4 if kind(k)=="critic" else 2) for k in NETS}
    cr,en,ac=net["critic"],net["fixed_encoder"],net["actor"]; rows=kept["rows"].to(dev) if torch.is_tensor(kept["rows"]) else torch.stack([x.to(dev) for x in kept["rows"]]); sp=spreads(cr); T=tangent(17,6,18,256,256,D)
    want=lambda s: torch.eye(18,device=dev)[0].expand(*s.shape[:2],-1)
    act=lambda s: actor_net(ac,s,zs_net(en,s),want(s))[0]
    def f(s,a,zs=None):
      zs=zs_net(en,s) if zs is None else zs; return T(cr,sp,s,a,zsa_net(en,zs,a),zs,want(s))
    dice=np.random.default_rng(7); ep=dice.permutation(n//1000)[:30]
    with torch.no_grad():
      if n==30000:  # against autograd
        s,a=rows[:, :64,:17].double(),rows[:, :64,17:23].double(); crd=[x.double().requires_grad_() for x in cr]; end=[x.double() for x in en]; zs=zs_net(end,s); w=want(s).double()
        from cleanrl.shared.td7_stack import critic_net
        with torch.enable_grad():
          g=[torch.autograd.grad(critic_net(crd,s,a,zsa_net(end,zs,a),zs,w)[0,0,i,0],crd) for i in range(12)]
        g=torch.stack([torch.cat([((x[0][...,:256] if j in (0,4) else x[0])*sp[0,j]).reshape(-1) for j,x in enumerate(gi)]) for gi in g]); K=g@g.T
        P=f(s.float(),a.float())[1][0,:12].double(); print("squeeze vs autograd, relative", ((P@P.T-K).abs()/K.diagonal().mean()).mean().item(), "diag ratio", (P.square().sum(1)/K.diagonal()).mean().item())
      t0=tic(); info=torch.zeros(2,D,D,device=dev); err=[];psis=[]
      for e in ep:
        for h in (0,500):
          r=rows[:,e*1000+h:e*1000+h+500]; q,p1=f(r[...,:17],r[...,17:23]); s2=r[...,23:40]; q2,p2=f(s2,act(s2)); psi=p1-G*p2; info+=psi.mT@psi; err.append(r[...,-2]+G*q2-q); psis.append(psi)
      err=torch.stack(err,1).view(2,30,1000); by=torch.stack([psis[2*i].mT@err[:,i,:500,None]+psis[2*i+1].mT@err[:,i,500:,None] for i in range(30)],1)[...,0]
      each=info.diagonal(dim1=1,dim2=2); size=sum((p*err.reshape(2,-1,500)[:,i,:,None]).square().sum(1) for i,p in enumerate(psis))
      hang=(((by.square().sum(1)-by.sum(1).square()/30)*30/29/each).sum(1)/(size/each).sum(1)); v=err.square().mean((1,2)); miss=v*hang.clamp(min=1); info=info/30000/miss[:,None,None]; t1=tic()
      mid,length=clock(n,LIFE-n); eye=torch.eye(D,device=dev); ts=np.concatenate([[0.],mid])
      Cs=torch.stack([torch.stack([torch.cholesky_inverse(torch.linalg.cholesky(eye+(n+s)*info[k])) for k in range(2)]) for s in ts]); t2=tic()
      PL=256; idx=torch.tensor(dice.integers(0,n,PL),device=dev); s=rows[:,idx,:17]; mu=act(s); zs=zs_net(en,s); hh=.03; J=[];m=[];b=[]
      q0,phi=f(s,mu,zs)
      with torch.enable_grad():
        ma=mu.clone().requires_grad_(); g0,=torch.autograd.grad(f(s,ma,zs)[0].sum(),ma)
      for e in torch.eye(6,device=dev):
        qp,fp=f(s,mu+hh*e,zs); qm,fm=f(s,mu-hh*e,zs); J.append((fp-fm)/(2*hh)); b.append(-(qp+qm-2*q0)/hh**2)
      J=torch.stack(J,2); bend=torch.stack(b,2); m=g0; t3=tic()
      Om=omega(Cs[0],Cs[1:],torch.from_numpy(length),info,J,(1-G)*phi,m,mu,bend,miss); t4=tic()
      ev=torch.linalg.eigvalsh(Om); evs=ev.flip(1).clamp(min=0); cap={r:(evs[:,:r].sum(1)/ev.abs().sum(1)).tolist() for r in (128,256,512,1024)}
    psi=torch.cat(psis[:8],1); told=((psi@Om)*psi).sum(-1)/miss[:,None]; lev=((psi@Cs[0])*psi).sum(-1)/miss[:,None]
    a=mu.clone().requires_grad_(); q,ph=f(s,a,zs); stay=G*phi; d=ph-stay; lv=((d@Cs[0])*d).sum(-1); b=((d@Om)*d).sum(-1)/(miss[:,None]+lv); gb,=torch.autograd.grad(b.sum(),a,retain_graph=True); sd=((ph@Cs[0])*ph).sum(-1).sqrt(); gs,=torch.autograd.grad(sd.sum(),a)
    bt=2*torch.einsum("kpjd,kde,kpje->kpj",J,Om,J)/miss[:,None,None]; ss=torch.einsum("kpjd,kde,kpje->kpj",J,Cs[0],J).sqrt()
    rm=lambda x:[round(y,4) for y in x.square().mean((1,2)).sqrt().tolist()]
    print(f"n {n}: hang {hang.tolist()} v {v.tolist()} | a turn teaches {(info*Om).sum((1,2)).tolist()} lived told {told.mean(1).tolist()} | leverage lived mean {lev.mean(1).tolist()} max {lev.amax(1).tolist()}, at actor {(lv/miss[:,None]).mean(1).tolist()}")
    print(f"   slopes in acts, rms: pay {rm(m)} price {rm(gb)} sd {rm(gs)}, sd of slope {rm(ss)} | bend pay median {bend.flatten(1).median(1)[0].tolist()} telling {bt.flatten(1).median(1)[0].tolist()} mean {bt.mean((1,2)).tolist()} | b {b.mean(1).tolist()} Q {q.mean(1).tolist()} sd Q {sd.mean(1).tolist()}")
    print(f"   kept by rank {cap}; seconds info {t1-t0:.2f} memories {t2-t1:.2f} J {t3-t2:.2f} omega {t4-t3:.2f}",flush=True)

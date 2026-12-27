# which term pushes b? act slopes of Q, R and disagreement of R's twins, on lived places (v1's six lives at 400k; tellers last)
import glob, torch
from cleanrl.shared.td7_stack import layouts, views, kind, zs_net, zsa_net, actor_net, critic_net
dev="cuda"; f=sorted(glob.glob("runs/HalfCheetah-v4__td7_two_acts_stack_v1_pay_0__1__*/last.pt"))[-1]; S=torch.load(f); tab={n:t for n,(t,_) in layouts(17,6,18,256,256).items()}
v=lambda n,k,m: [x[-(x.shape[0]//m)*3:] if False else x for x in views(S[n].to(dev),tab[k],m)]
tail=lambda xs,K: [x[-(x.shape[0]//K)*3:] for x in xs]
Q=tail(v("critic","critic",12),6); mu=tail(v("actor","actor",6),6); en=tail(v("fixed_encoder","encoder",6),6); b=v("doer","actor",3); L=v("later","critic",6)
rows=torch.load("/var/tmp/oab/leak/kept_300000.pt",weights_only=False)["rows"][0][-20000::10,:17].to(dev).expand(3,-1,-1); w=torch.eye(18,device=dev)[0].expand(3,rows.shape[1],-1); zs=zs_net(en,rows)
for name,net in (("at mu",mu),("at b",b)):
    a=actor_net(net,rows,zs,w)[0].detach().requires_grad_()
    out={}
    for lab,p,c in (("Q",Q,0),("R",L,1),("D",L,0)):
        y=critic_net(p,rows,a,zsa_net(en,zs,a),zs,w)[...,c]; g=[torch.autograd.grad(y[:,i].sum(),a,retain_graph=True)[0] for i in (0,1)]
        out[lab]=(y.mean((1,2)).tolist(),((g[0]+g[1])/2).square().mean((1,2)).sqrt().tolist(),((g[0]-g[1])/2).square().mean((1,2)).sqrt().tolist())
    print(name,"at limits",(a.abs()>.99).float().mean((1,2)).tolist()); [print("  ",k,"value",[round(x,1) for x in o[0]],"slope rms",[round(x,2) for x in o[1]],"half gap of twins' slopes",[round(x,2) for x in o[2]]) for k,o in out.items()]

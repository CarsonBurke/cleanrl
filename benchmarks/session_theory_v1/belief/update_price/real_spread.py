# How much act spread would the weights' own doubt ask for at the stall, on the real body's rows? All actor weights, one number of doubt each: 1/q = 1/prior + sum over rows (J'H a)^2/tau^2. J slope of the mean act in the weights, H the critic's own bend in the act (downward part), a a draw of the held spread, tau^2 the critic's residual squared.
# Spread asked for: S = J diag(q) J'. Compared with the held spread, at one bend and at 2.5 times it (the critic understates bends). Reads the saved life only, no simulator.
import sys,math,numpy as np,torch
from torch.func import functional_call,vjp,vmap,hessian,jacrev
R='/home/marvin/Documents/repositories/cleanrl/';sys.path.insert(0,R)
from cleanrl.td7.encoderdoubt.td7_encoder_tape_v1 import Actor,Encoder,Critics
P=R+'runs/HalfCheetah-v4__td7_encoder_tape_v1__1__1798200259/';dev='cuda';torch.manual_seed(1)
c=torch.load(P+'step_700000.cleanrl_model',map_location=dev,weights_only=False);A=Actor(18,6,state_dependent=True).to(dev);N=Encoder(18,6).to(dev);N.load_state_dict(c['fixed_encoder']);Q=Critics(18,6).to(dev)
for arm in('price','small'):
    B=torch.load('/var/tmp/oab/leak/w_700_%s.pt'%arm,map_location=dev);w={k:v.detach() for k,v in B['last'].items()};Q.load_state_dict(B['Q'])
    for p in[*N.parameters(),*Q.parameters()]:p.requires_grad_(False)
    X=B['X'];s,u,s2,r=X[:,:18],X[:,18:24],X[:,24:42],X[:,42]
    def pi(p,s):return functional_call(A,p,(s,N.zs(s)))
    def val(s,a):z=N.zs(s);return Q(s,a,N.zsa(z,a),z).mean(1)
    with torch.no_grad():
        d=[]
        for i in range(0,len(X),2048):
            m,l=pi(w,s2[i:i+2048]);v=sum(val(s2[i:i+2048],(m+l.exp()*torch.randn_like(m)).clamp(-1,1)) for _ in range(8))/8;d.append(r[i:i+2048]+.99*v-val(s[i:i+2048],u[i:i+2048]))
        d=torch.cat(d);tau2=d.pow(2).mean()
    names=[k for k in w if 'logstd' not in k];wm={k:w[k] for k in names};rest={k:w[k] for k in w if k not in names}
    mean1=lambda p,s:functional_call(A,{**p,**rest},(s[None],N.zs(s[None])))[0][0]
    q1=lambda a,s:val(s[None],a[None])[0]
    def bend(s,a):
        h=vmap(hessian(q1))(a,s);e,v=torch.linalg.eigh(-(h+h.transpose(1,2))/2);return (v*e.clamp_min(0)[:,None])@v.transpose(1,2)
    I=torch.randperm(len(X),device=dev);info={k:torch.zeros_like(v) for k,v in wm.items()};M=16384;C=256
    def pull(p,s,v):return vjp(lambda p:mean1(p,s),p)[1](v)[0]
    for i in range(0,M,C):
        x=s[I[i:i+C]]
        with torch.no_grad():m,l=pi(w,x)
        H=bend(x,m);a=l.exp()*torch.randn_like(m);g=vmap(pull,(None,0,0))(wm,x,(H@a[...,None])[...,0])
        for k in info:info[k]+=g[k].detach().pow(2).sum(0)/M
    pr={k:(v.var() if v.numel()>1 else v.pow(2).mean()) for k,v in wm.items()}
    x=s[I[-768:]]
    with torch.no_grad():m,l=pi(w,x)
    H=bend(x,m);held=.5*(torch.diagonal(H,0,1,2)*(2*l).exp()).sum(1)
    J=[vmap(jacrev(mean1),(None,0))(wm,x[i:i+64]) for i in range(0,768,64)]
    print('%s | rows %d, residual rms %.2f, weights %d | held spread %.4f, its price by the critic %.3f a turn, 2.5 times the bend %.3f'%(arm,len(X),tau2.sqrt(),sum(v.numel() for v in wm.values()),l.exp().mean(),held.mean(),2.5*held.mean()),flush=True)
    for f in(1.,2.5):
        for n in(50_000,700_000):
            for y in(1.,.1,.01):
                T_={k:sum(0 for _ in())or torch.cat([torch.einsum('bi...,bj...,...->bij',j[k],j[k],1/(1/(y*pr[k])+n*f*f*info[k]/tau2)) for j in J]) for k in wm};S=sum(T_.values());pz=lambda S:.5*f*torch.einsum('bij,bji->b',H,S).mean().item();t=pz(S)
                print('   bend x%.1f, %7d rows, prior variance x%-4g: spread asked for %.4f, price %.4f a turn | share of the price by layer '%(f,n,y,torch.diagonal(S,0,1,2).mean().sqrt(),t)+' '.join('%s %.2f'%(b,sum(pz(T_[k]) for k in wm if k.startswith(b))/t) for b in('l0','l1','l2','l3')),flush=True)

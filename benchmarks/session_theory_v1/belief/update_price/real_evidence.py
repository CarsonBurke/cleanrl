# Do the rows' own surprises say how far the best weights lie from the present ones? Row model: residual d = x.(best - now) + noise, x = J'H a, a the act really taken less the present mean act.
# If the weights were off by a random step of variance q a weight, |sum x d|^2 without its self terms has mean q sum_{i!=j}(x_i.x_j)^2. So q is read off by one ratio per layer; the null comes from 200 random sign flips of d. No simulator. Critic and actor were fitted on these rows, so what is left is what they could not take up.
import sys,math,numpy as np,torch
from torch.func import functional_call,vjp,vmap,hessian,jacrev
R='/home/marvin/Documents/repositories/cleanrl/';sys.path.insert(0,R)
from cleanrl.td7.encoderdoubt.td7_encoder_tape_v1 import Actor,Encoder,Critics
P=R+'runs/HalfCheetah-v4__td7_encoder_tape_v1__1__1798200259/';dev='cuda';torch.manual_seed(1)
c=torch.load(P+'step_700000.cleanrl_model',map_location=dev,weights_only=False);A=Actor(18,6,state_dependent=True).to(dev);N=Encoder(18,6).to(dev);N.load_state_dict(c['fixed_encoder']);Q=Critics(18,6).to(dev)
M=int(sys.argv[1]);torch.manual_seed(2)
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
    G=('l0','l1','l2','l3');of={g:[k for k in names if k.startswith(g)] for g in G};I=torch.randperm(len(X),device=dev)
    def pull(p,s,v):return vjp(lambda p:mean1(p,s),p)[1](v)[0]
    a_=[];R_=200;rs=torch.Generator(dev).manual_seed(5);n=len(X)
    pd={g:sum(wm[k].numel() for k in of[g]) for g in G}
    keep=torch.arange(n,device=dev) if M==0 else torch.arange(n-M,n,device=dev);n=len(keep)
    with torch.no_grad():a_=torch.cat([u[keep[i:i+4096]]-pi(w,s[keep[i:i+4096]])[0] for i in range(0,n,4096)])
    tot={g:torch.zeros(R_+1,pd[g],device=dev) for g in G};self_={g:0. for g in G};sub={g:[] for g in G};pick=torch.zeros(n,dtype=torch.bool,device=dev);pick[torch.randperm(n,device=dev,generator=rs)[:3072]]=True
    d0=d[keep]-d[keep].mean()
    for i in range(0,n,256):
        x=s[keep[i:i+256]];e=d0[i:i+256]
        with torch.no_grad():m,_=pi(w,x)
        H=bend(x,m);y=vmap(pull,(None,0,0))(wm,x,(H@a_[i:i+256,:,None])[...,0]);sg=torch.cat([torch.ones(1,len(x),device=dev),(torch.randint(0,2,(R_,len(x)),device=dev,generator=rs)*2-1).float()])*e
        for g in G:
            z=torch.cat([y[k].detach().flatten(1) for k in of[g]],1);tot[g]+=sg@z;self_[g]+=(z.pow(2).sum(1)*e*e).sum().item()
            if pick[i:i+256].any():sub[g].append(z[pick[i:i+256]])
    x=s[keep[torch.randperm(n,device=dev,generator=rs)[:256]]]
    with torch.no_grad():m,l=pi(w,x)
    H=bend(x,m);J=[vmap(jacrev(mean1),(None,0))(wm,x[i:i+64]) for i in range(0,256,64)]
    print('%s | last %d rows, acts off the present mean by %.3f rms, residual rms %.2f, held spread %.4f'%(arm,n,a_.pow(2).mean().sqrt(),d0.pow(2).mean().sqrt(),l.exp().mean()),flush=True)
    for g in G:
        Kg=sub[g]=torch.cat(sub[g]);Kg=Kg@Kg.T;m_=len(Kg);pair=(Kg.pow(2).sum()-Kg.diagonal().pow(2).sum())/(m_*(m_-1))*n*(n-1);U=(tot[g].pow(2).sum(1)-self_[g]);q=(U[0]/pair).item();sd=(U[1:].std()/pair).item()
        j=torch.cat([torch.cat([jj[k].detach().flatten(2) for k in of[g]],2) for jj in J]);sp=j.pow(2).sum(2).mean().sqrt().item()
        o=[(max(v,0)**.5*sp) for v in(q,q+2*sd)]
        print('   %s: |sum x d|^2 over chance %+.1f sd (chance share above it %.2f) | step variance read %.2e +- %.1e, as acts off by %.3f, at most (2 sd) %.3f'%(g,U[0]/U[1:].std(),(U[1:]>=U[0]).float().mean(),q,sd,*o),flush=True)
    del tot,sub,J;torch.cuda.empty_cache()

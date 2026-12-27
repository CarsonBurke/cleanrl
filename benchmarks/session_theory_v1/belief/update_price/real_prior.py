# The prior of real_spread.py from the tape's own evidence (Astra's identity): each layer's prior variance q = |net move from birth|^2 / (directions read), read = trace of what the rows took off the prior. Exact doubt over all mean-act weights through the overlap of M rows, each standing for n/M. One prior a layer. No simulator.
import sys,math,numpy as np,torch
from torch.func import functional_call,vjp,vmap,hessian,jacrev
R='/home/marvin/Documents/repositories/cleanrl/';sys.path.insert(0,R)
from cleanrl.td7.encoderdoubt.td7_encoder_tape_v1 import Actor,Encoder,Critics
P=R+'runs/HalfCheetah-v4__td7_encoder_tape_v1__1__1798200259/';dev='cuda';torch.manual_seed(1)
c=torch.load(P+'step_700000.cleanrl_model',map_location=dev,weights_only=False);A=Actor(18,6,state_dependent=True).to(dev);N=Encoder(18,6).to(dev);N.load_state_dict(c['fixed_encoder']);Q=Critics(18,6).to(dev)
torch.manual_seed(1);birth={k:v.detach().to(dev) for k,v in Actor(18,6,256,256,state_dependent=True).named_parameters()}
c1=torch.load(P+'step_100000.cleanrl_model',map_location=dev,weights_only=False)['actor'];cor=lambda a,b:torch.corrcoef(torch.stack([a.flatten(),b.flatten()]))[0,1].item()
print('birth weights rebuilt from the seed, correlation with the run at 100k and 700k turns: '+' '.join('%s %.2f %.2f'%(k[:2],cor(birth[k],c1[k]),cor(birth[k],c['actor'][k])) for k in('l0.weight','l1.weight','l2.weight','l3.weight')),flush=True)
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
    Z={g:[] for g in G}
    for i in range(0,M,256):
        x=s[I[i:i+256]]
        with torch.no_grad():m,l=pi(w,x)
        H=bend(x,m);a=l.exp()*torch.randn_like(m);y=vmap(pull,(None,0,0))(wm,x,(H@a[...,None])[...,0])
        for g in G:Z[g].append(torch.cat([y[k].detach().flatten(1) for k in of[g]],1))
    Z={g:torch.cat(z) for g,z in Z.items()};x=s[I[-256:]]
    with torch.no_grad():m,l=pi(w,x)
    H=bend(x,m);J=[vmap(jacrev(mean1),(None,0))(wm,x[i:i+64]) for i in range(0,256,64)];J={g:torch.cat([torch.cat([j[k].detach().flatten(2) for k in of[g]],2) for j in J]).flatten(0,1) for g in G}
    K={g:(Z[g]@Z[g].T).double() for g in G};C={g:(J[g]@Z[g].T).double() for g in G};V={g:(J[g].pow(2)).sum(1).double() for g in G};move={g:sum((wm[k]-birth[k]).pow(2).sum() for k in of[g]).item() for g in G};size={g:sum(birth[k].pow(2).sum() for k in of[g]).item()/J[g].shape[1] for g in G};pc={g:J[g].shape[1] for g in G}
    BB={g:torch.einsum('bix,bjx->bij',J[g].view(256,6,-1),J[g].view(256,6,-1)).double() for g in G}
    print('%s | rows used %d, residual rms %.2f, held spread %.4f | net move from birth over birth size, by layer '%(arm,M,tau2.sqrt(),l.exp().mean())+' '.join('%s %.2f'%(g,(move[g]/pc[g]/size[g])**.5) for g in G),flush=True)
    for f in(1.,2.5):
        for n in(50_000,700_000):
            for q0 in(1.,1e-4):
                q={g:q0*size[g] for g in G};noise=tau2.double()*M/n/f**2;I_=torch.eye(M,device=dev,dtype=torch.double)
                for it in range(400):
                    Ki=torch.cholesky_inverse(torch.linalg.cholesky(sum(q[g]*K[g] for g in G)+noise*I_));rd={g:(q[g]*(Ki*K[g]).sum()).item() for g in G};new={g:move[g]/max(rd[g],1e-12) for g in G};gap=max(abs(np.log(new[g]/q[g])) for g in G);q={g:float(np.sqrt(q[g]*new[g])) for g in G}
                    if gap<1e-3:break
                Ki=torch.cholesky_inverse(torch.linalg.cholesky(sum(q[g]*K[g] for g in G)+noise*I_));U=sum(q[g]*C[g] for g in G);W=U@Ki;S=sum(q[g]*BB[g] for g in G)-torch.einsum('bix,bjx->bij',W.view(256,6,-1),U.view(256,6,-1))
                print('   bend x%.1f, %7d rows, begun at x%-6g (%3d rounds): spread asked for %.4f, price %.4f a turn | prior over birth variance '%(f,n,q0,it+1,torch.diagonal(S,0,1,2).mean().sqrt(),.5*f*torch.einsum('bij,bji->b',H.double(),S).mean())+' '.join('%.2g'%(q[g]/size[g]) for g in G)+' | directions read '+' '.join('%.0f of %d'%(rd[g],pc[g]) for g in G),flush=True)
    del Z,K,C,J,BB;torch.cuda.empty_cache()

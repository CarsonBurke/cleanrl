# Can one real life mend the critic's slope? Critic refitted on the last 200 recorded episodes for the held weights, (a) squares of one-turn mistakes, (b) the same plus the squared MEAN mistake of each 500-turn stretch (what the price of an update is wrong by).
# Judged on directions the refit never sees: true slopes from 16 separate lives a side, acts moved .01.
import sys,copy,numpy as np
src=open('/home/marvin/Documents/repositories/cleanrl/benchmarks/session_theory_v1/belief/update_price/price.py').read().replace('E,T,T0=32,1500,500','E,T,T0=16,1200,400');exec(src[:src.index("print('held at %dk, pay a turn")])
D=dict(ascent=dirs['ascent'],adam=dirs['adam-like']);r=torch.Generator(dev).manual_seed(11)
for i in range(6):D['rand%d'%i]={k:torch.randn(v.shape,device=dev,generator=r)*v.std() for k,v in g.items()}
truth=[];err=[];step={}
for name,d in D.items():
    e=1e-6/max(x.abs().max().item() for x in d.values())
    for _ in range(12):
        with torch.no_grad():rms=(act({k:w[k]+e*d[k] for k in w},S0)-act(w,S0)).pow(2).mean().sqrt().item()
        e*=np.clip(.01/max(rms,1e-9),.02,50)
    step[name]={k:e*d[k] for k in w};x=(live({k:w[k]+step[name][k] for k in w})[1]-live({k:w[k]-step[name][k] for k in w})[1])/2;truth.append(x.mean());err.append(x.std()/E**.5)
truth=np.array(truth)
def slopes():return np.array([jvp(lambda x:q(x,S0).mean(),(w,),(step[n],))[1].item() for n in D])
def show(tag):
    s=slopes();print('  %-22s'%tag,s.round(3),'| random ones: right sign %d/6 corr %+.2f err %.3f'%((np.sign(s[2:])==np.sign(truth[2:])).sum(),np.corrcoef(s[2:],truth[2:])[0,1],abs(s-truth)[2:].mean()),flush=True)
print('held at %dk'%at,list(D));print('  true                  ',truth.round(3),'+-',np.round(err,3));show('critic as it was')
M=200_000;n=500;X=torch.tensor(np.array(np.memmap(P+'life.f32',dtype='f4',mode='r').reshape(-1,44)[at*1000-M:at*1000]),device=dev)
with torch.no_grad():
    Z=torch.cat([N.zs(b) for b in X[:,:18].split(20000)]);Z2=torch.cat([N.zs(b) for b in X[:,24:42].split(20000)]);ZA=torch.cat([N.zsa(b,u) for b,u in zip(Z.split(20000),X[:,18:24].split(20000))])
    mu2,l2=zip(*[functional_call(A,w,(b,z)) for b,z in zip(X[:,24:42].split(20000),Z2.split(20000))]);mu2,l2=torch.cat(mu2),torch.cat(l2)
Q0=copy.deepcopy(Q.state_dict())
for tag,lam in(('squares',0.),('squares + stretch mean',1.)):
    Q.load_state_dict(Q0);T_=copy.deepcopy(Q);ps=list(Q.parameters())
    for p_ in ps:p_.requires_grad_(True)
    opt=torch.optim.Adam(ps,3e-4,fused=True);gen=torch.Generator(dev).manual_seed(5)
    for it in range(3000):
        i=(torch.randint(M//n,(8,1),device=dev,generator=gen)*n+torch.arange(n,device=dev)).flatten();x=X[i]
        with torch.no_grad():
            a2=(mu2[i]+l2[i].exp()*torch.randn_like(mu2[i])).clamp(-1,1);y=x[:,42:43]+.99*T_(x[:,24:42],a2,N.zsa(Z2[i],a2),Z2[i]).mean(1,keepdim=True)
        dl=y-Q(x[:,:18],x[:,18:24],ZA[i],Z[i]);loss=dl.pow(2).mean()+lam*n*dl.view(8,n,2).mean(1).pow(2).mean()
        opt.zero_grad();loss.backward();opt.step()
        with torch.no_grad():torch._foreach_lerp_(list(T_.parameters()),ps,.005)
    for p_ in ps:p_.requires_grad_(False)
    show(tag)

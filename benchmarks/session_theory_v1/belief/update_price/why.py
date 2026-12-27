# Which part of the refit mends the slope: mean against min of the two critics, recent data against the whole life, squares against Huber, how long the weights are held.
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
M=at*1000;X=torch.tensor(np.array(np.memmap(P+'life.f32',dtype='f4',mode='r').reshape(-1,44)[:M]),device=dev)
with torch.no_grad():
    Z=torch.cat([N.zs(b) for b in X[:,:18].split(20000)]);Z2=torch.cat([N.zs(b) for b in X[:,24:42].split(20000)]);ZA=torch.cat([N.zsa(b,u) for b,u in zip(Z.split(20000),X[:,18:24].split(20000))])
    mu2,l2=zip(*[functional_call(A,w,(b,z)) for b,z in zip(X[:,24:42].split(20000),Z2.split(20000))]);mu2,l2=torch.cat(mu2),torch.cat(l2)
Q0=copy.deepcopy(Q.state_dict())
for tag,low,W_,hub in(('mean recent sq',0,200_000,0),('MIN recent sq',1,200_000,0),('mean ALL sq',0,M,0),('mean recent HUBER',0,200_000,1),('MIN ALL HUBER',1,M,1),('mean LAST 50k sq',0,50_000,0)):
    Q.load_state_dict(Q0);T_=copy.deepcopy(Q);ps=list(Q.parameters())
    for p_ in ps:p_.requires_grad_(True)
    opt=torch.optim.Adam(ps,3e-4,fused=True);gen=torch.Generator(dev).manual_seed(5)
    for it in range(1,3001):
        i=torch.randint(M-W_,M,(1024,),device=dev,generator=gen);x=X[i]
        with torch.no_grad():
            a2=(mu2[i]+l2[i].exp()*torch.randn_like(mu2[i])).clamp(-1,1);t=T_(x[:,24:42],a2,N.zsa(Z2[i],a2),Z2[i]);y=x[:,42:43]+.99*(t.min(1,keepdim=True)[0] if low else t.mean(1,keepdim=True))
        dl=y-Q(x[:,:18],x[:,18:24],ZA[i],Z[i]);h=dl.abs();loss=(torch.where(h<1,.5*h*h,h) if hub else dl*dl).mean()
        opt.zero_grad();loss.backward();opt.step()
        with torch.no_grad():torch._foreach_lerp_(list(T_.parameters()),ps,.005)
        if it in((300,1000,3000) if tag=='mean recent sq' else (3000,)):
            for p_ in ps:p_.requires_grad_(False)
            show(tag+' %d'%it)
            for p_ in ps:p_.requires_grad_(True)

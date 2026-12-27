import copy
# Does the price of an update match what it really earned? Truth: pay a turn with old and new weights in 32 separate lives each (measurement only).
# Prices use the agent's own critic for the OLD weights: slope = first order on old states; old = finite change on old states; new = finite change on the states the new weights visit; new+v adds (1-g)(V on new - V on old), exact if the critic is.
import sys,numpy as np,torch,gymnasium as gym
from concurrent.futures import ThreadPoolExecutor
from torch.func import functional_call,jvp
R='/home/marvin/Documents/repositories/cleanrl/';sys.path.insert(0,R)
from cleanrl.td7.encoderdoubt.td7_encoder_tape_v1 import Actor,Encoder,Critics,circle_coordinates,sense
P=R+'runs/HalfCheetah-v4__td7_encoder_tape_v1__1__1798200259/';dev='cuda';torch.manual_seed(1);at=int(sys.argv[1]);E,T,T0=32,1500,500
c=torch.load(P+'step_%d.cleanrl_model'%(at*1000),map_location=dev,weights_only=False)
A=Actor(18,6,state_dependent=True).to(dev);A.load_state_dict(c['actor']);N=Encoder(18,6).to(dev);N.load_state_dict(c['fixed_encoder']);Q=Critics(18,6).to(dev);Q.load_state_dict(c['critic'])
for p in[*N.parameters(),*Q.parameters()]:p.requires_grad_(False)
w={k:v.detach().clone() for k,v in A.named_parameters()};envs=[gym.make('HalfCheetah-v4',max_episode_steps=10**9) for _ in range(E)];circ=circle_coordinates(envs[0].unwrapped.model);pool=ThreadPoolExecutor(2)
noise=torch.randn(T,E,6,device=dev)
@torch.no_grad()
def live(p):
    o=np.stack([e.reset(seed=1000+i)[0] for i,e in enumerate(envs)]);S=np.zeros((T,E,18),'f4');W=np.zeros((T,E))
    for t in range(T):
        S[t]=sense(o,circ);x=torch.tensor(S[t],device=dev);m,l=functional_call(A,p,(x,N.zs(x)));a=(m+l.exp()*noise[t]).clamp(-1,1).cpu().numpy()
        z=[f for q in pool.map(lambda I:[envs[i].step(a[i]) for i in I],(range(0,E//2),range(E//2,E))) for f in q];W[t]=[f[1] for f in z];o=np.stack([f[0] for f in z])
    return torch.tensor(S[T0:].reshape(-1,18),device=dev),W[T0:].mean(0)
import json
lay=json.load(open(P+'tape.json'))['layout'];size=sum(int(np.prod(s)) for _,s in lay);sw=np.fromfile(P+'swaps.i64',dtype='i8').reshape(-1,2);tape=np.memmap(P+'encoders.f32',dtype='f4',mode='r').reshape(-1,size)
M_=Encoder(18,6).to(dev);j=np.nonzero(sw[:,0]<=at*1000)[0][-1]-1;o=0;d_={}  # the critic is judged with the encoder it was trained under: the saved one was swapped in at the very end
for k,s in lay:n_=int(np.prod(s));d_[k]=torch.tensor(np.array(tape[j,o:o+n_]),device=dev).view(s);o+=n_
M_.load_state_dict(d_);M_.requires_grad_(False)
eps=torch.randn((T-T0)*E,6,device=dev)
def q(p,s):
    m,l=functional_call(A,p,(s,N.zs(s)));a=(m+l.exp()*eps).clamp(-1,1);z=M_.zs(s);return Q(s,a,M_.zsa(z,a),z).mean(1)
def act(p,s):return functional_call(A,p,(s,N.zs(s)))[0]
S0,r0=live(w)
p={k:v.clone().requires_grad_(True) for k,v in w.items()};g=dict(zip(p,torch.autograd.grad(q(p,S0).mean(),list(p.values()))))
r=torch.Generator(dev).manual_seed(3)
dirs={'ascent':{k:v for k,v in g.items()},'adam-like':{k:v.sign() for k,v in g.items()},'random':{k:torch.randn(v.shape,device=dev,generator=r)*v.std() for k,v in g.items()}}
print('held at %dk, pay a turn %.2f'%(at,r0.mean()))
M=at*1000;X=torch.tensor(np.array(np.memmap(P+'life.f32',dtype='f4',mode='r').reshape(-1,44)[:M]),device=dev)
with torch.no_grad():
    Z=torch.cat([N.zs(b) for b in X[:,:18].split(20000)]);Z2=torch.cat([N.zs(b) for b in X[:,24:42].split(20000)]);ZA=torch.cat([N.zsa(b,u) for b,u in zip(Z.split(20000),X[:,18:24].split(20000))])
    mu2,l2=zip(*[functional_call(A,w,(b,z)) for b,z in zip(X[:,24:42].split(20000),Z2.split(20000))]);mu2,l2=torch.cat(mu2),torch.cat(l2)
Q0=copy.deepcopy(Q.state_dict())
W_=200_000;T_=copy.deepcopy(Q);ps=list(Q.parameters())
for p_ in ps:p_.requires_grad_(True)
opt=torch.optim.Adam(ps,3e-4,fused=True);gen=torch.Generator(dev).manual_seed(5)
for it in range(6000):
    if it==4000:
        for z_ in opt.param_groups:z_['lr']=1e-4
    i=torch.randint(M-W_,M,(1024,),device=dev,generator=gen);x=X[i]
    with torch.no_grad():
        a2=(mu2[i]+l2[i].exp()*torch.randn_like(mu2[i])).clamp(-1,1);y=x[:,42:43]+.99*T_(x[:,24:42],a2,N.zsa(Z2[i],a2),Z2[i]).mean(1,keepdim=True)
    loss=(y-Q(x[:,:18],x[:,18:24],ZA[i],Z[i])).pow(2).mean();opt.zero_grad();loss.backward();opt.step()
    with torch.no_grad():torch._foreach_lerp_(list(T_.parameters()),ps,.005)
for p_ in ps:p_.requires_grad_(False)
M_=N
grid=[.0025,.005,.01,.015,.02,.03,.04,.06,.08,.12]
for name,d in dirs.items():
    if name=='random' and sum((d[k]*g[k]).sum() for k in d)<0:d={k:-v for k,v in d.items()}
    e=1e-6/max(x.abs().max().item() for x in d.values());best=(0,0,0)
    for size in grid:
        for _ in range(10):
            with torch.no_grad():rms=(act({k:w[k]+e*d[k] for k in w},S0)-act(w,S0)).pow(2).mean().sqrt().item()
            e*=np.clip(size/max(rms,1e-9),.02,50)
        with torch.no_grad():z=(q({k:w[k]+e*d[k] for k in w},S0).mean()-q(w,S0).mean()).item()
        best=max(best,(z,size,e))
    z,size,e=best;out=[]
    for m in(1,2):
        x=live({k:w[k]+m*e*d[k] for k in w})[1]-r0;out.append('x%d %+.3f (+-%.3f)'%(m,x.mean(),x.std()/E**.5))
    print('  %-9s price picks act change %.4f, foretells %+.3f | really earned at'%(name,size,z),', '.join(out),flush=True)

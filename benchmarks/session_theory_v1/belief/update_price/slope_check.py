# hill.py's climb alone, at a chosen step. Is the ~19 plateau a hilltop, or a place where only the critic's pull is zero? From the mean weights of the flowing learner's last 2,000 turns:
# the true pull, by nudging the act both ways in branched simulator bodies on the same luck (measurement only, never part of a method), set against the critic's; pay along each; then a climb on the true pull alone.
import sys,time,copy,numpy as np,torch,gymnasium as gym,mujoco
from mujoco import rollout
from concurrent.futures import ThreadPoolExecutor
from torch.func import functional_call
R='/home/marvin/Documents/repositories/cleanrl/';sys.path.insert(0,R)
from cleanrl.td7.encoderdoubt.td7_encoder_tape_v1 import Actor,Encoder,Critics,circle_coordinates,sense
P=R+'runs/HalfCheetah-v4__td7_encoder_tape_v1__1__1798200259/';dev='cuda';torch.manual_seed(1)
arm,rate,IT,TH,LR,lab=sys.argv[1],sys.argv[2],int(sys.argv[3]),int(sys.argv[4]),float(sys.argv[5]),sys.argv[6];B,H=2048,128
c=torch.load(P+'step_700000.cleanrl_model',map_location=dev,weights_only=False)
A=Actor(18,6,state_dependent=True).to(dev);N=Encoder(18,6).to(dev);N.load_state_dict(c['fixed_encoder']);Q=Critics(18,6).to(dev)
C=torch.load('/var/tmp/oab/leak/crit_%s_%s_0.pt'%(arm,rate),map_location=dev);Q.load_state_dict(C['Q'])
for p in[*N.parameters(),*Q.parameters()]:p.requires_grad_(False)
SN=torch.load('/var/tmp/oab/leak/snap_%s_%s_0.pt'%(arm,rate),map_location=dev);w={a:torch.stack([s[a] for s in SN[-21:]]).mean(0) for a in SN[-1]}
env=gym.make('HalfCheetah-v4').unwrapped;M=env.model;circ=circle_coordinates(M);D=[mujoco.MjData(M) for _ in range(TH)];pool=ThreadPoolExecutor(TH);dt=env.dt;nq,nv=M.nq,M.nv
def step(x,a):
    """many bodies one act: state rows [qpos,qvel]"""
    n=len(x);cut=np.linspace(0,n,TH+1).astype(int);u=np.repeat(a[:,None].astype('f8'),env.frame_skip,1)
    f=lambda i:rollout.rollout(M,D[i],x[cut[i]:cut[i+1]],u[cut[i]:cut[i+1]])[0].reshape(cut[i+1]-cut[i],env.frame_skip,-1)[:,-1].copy()
    y=np.concatenate(list(pool.map(f,[i for i in range(TH) if cut[i+1]>cut[i]])));return y,(y[:,0]-x[:,0])/dt-.1*np.square(a).sum(1)
see=lambda x:torch.tensor(sense(np.concatenate([x[:,1:nq],x[:,nq:nq+nv]],1),circ),dtype=torch.float32,device=dev)
def pi(p,s):return functional_call(A,p,(s,N.zs(s)))
def fresh(n,seed):return np.stack([np.concatenate([*(lambda e:(e.data.qpos,e.data.qvel))((env.reset(seed=seed+i),env)[1])]) for i in range(n)])
@torch.no_grad()
def run(p,x,T,r,first=None):
    R_=[]
    for t in range(T):
        m,l=pi(p,see(x));z=torch.randn(m.shape,device=dev,generator=r) if first is None else torch.randn((len(x)//2,6),device=dev,generator=r).repeat(2,1);a=m+l.exp()*z
        if t==0 and first is not None:a=a+first
        x,q=step(x,a.clamp(-1,1).cpu().numpy().astype('f8'));R_.append(q)
    return x,np.array(R_)
G=lambda s:torch.Generator(dev).manual_seed(s)
# the many-body stepper against gym
o=env.reset(seed=5)[0];x=np.concatenate([env.data.qpos,env.data.qvel])[None];d=0;rs=np.random.RandomState(0)
for t in range(20):a=rs.uniform(-1,1,(1,6));o,r1,*_=env.step(a[0]);x,r2=step(x,a);d=max(d,abs(r1-r2[0]),np.abs(o-np.concatenate([x[0,1:nq],x[0,nq:nq+nv]])).max())
print('stepper against gym, 20 turns, largest gap %.1e'%d,flush=True)
x0=fresh(B,10_000)
def pay(p,seed=1,T=400,skip=200):
    q=run(p,x0,T+skip,G(seed))[1][skip:].mean(0);return q
tap=np.arange(H)
def truth(p,x,r,c_=.05):
    """d pay / d act at visited states, one random direction each, for several ways of cutting the sum"""
    s=see(x);u=torch.randn(len(x),6,device=dev,generator=r);sd=int(torch.randint(1<<30,(1,),device=dev,generator=r))
    _,q=run(p,np.concatenate([x,x]),H,G(sd),torch.cat([u,-u])*c_);z=torch.randn((len(x),6),device=dev,generator=G(sd))
    d=(q[:,:len(x)]-q[:,len(x):])/(2*c_);cuts={'taper 32':np.clip(1-tap/32,0,1),'taper 64':np.clip(1-tap/64,0,1),'taper 128':1-tap/128,'.99':.99**tap}
    return s,z,{k:torch.tensor(v@d,dtype=torch.float32,device=dev)[:,None]*u for k,v in cuts.items()}
def pull(p,s,z,g):
    p={k:v.detach().requires_grad_(True) for k,v in p.items()};m,l=pi(p,s);return torch.autograd.grad(((m+l.exp()*z)*g).sum(1).mean(),list(p.values()))
def critic(p,s,z):
    with torch.no_grad():m,l=pi(p,s);a=(m+l.exp()*z)
    a=a.detach().requires_grad_(True);b=a.clamp(-1,1);zs=N.zs(s);return torch.autograd.grad(Q(s,b,N.zsa(zs,b),zs).mean(1).sum(),a)[0]
dot=lambda a,b:sum((x*y).sum() for x,y in zip(a,b)).item()
dot=lambda a,b:sum((x*y).sum() for x,y in zip(a,b)).item()
t0=time.time();P0=pay(w);print('%s %s | mean weights pay %.3f +- %.3f, end weights %.3f | %.0f s'%(arm,rate,P0.mean(),P0.std()/B**.5,pay(SN[-1]).mean(),time.time()-t0),flush=True)
r=G(7);x=run(w,x0,300,r)[0];S_=[]
x_=x
for k in range(4):x_=run(w,x_,10,r)[0];S_.append(see(x_))
S_=torch.cat(S_)[::2]
def moved(p,q_):
    with torch.no_grad():return (pi(p,S_)[0]-pi(q_,S_)[0]).pow(2).mean().sqrt().item()
sp=pi(w,S_)[1].exp();print('spread of the acts: mean %.4f, rms %.4f, by joint'%(sp.mean(),sp.pow(2).mean().sqrt()),np.round(sp.mean(0).detach().cpu().numpy(),4))
half=[{},{}];tail=[]
for k in range(8):
    x=run(w,x,10,r)[0]
    s,z,g=truth(w,x,r,LR)
    for n,v in g.items():
        if n=='taper 64':tail.append(v.norm(dim=1))
        h=pull(w,s,z,v);half[k%2][n]=[a+b/4 for a,b in zip(half[k%2].get(n,[0]*len(h)),h)]
tail=torch.cat(tail).pow(2).sort(descending=True)[0];print('nudge %.3f | share of the squared readings in the top 1%% of rows %.2f, top .1%% %.2f'%(LR,tail[:len(tail)//100].sum()/tail.sum(),tail[:len(tail)//1000].sum()/tail.sum()))
x0=np.concatenate([x0,fresh(B,50_000)]);P1=pay(w)
for n in('taper 32','taper 64','taper 128'):
    a,b=half[0][n],half[1][n];d=[(u+v)/2 for u,v in zip(a,b)];nn=max(dot(a,b),1e-12)**.5;print('%s: size %.2f, halves agree %.2f'%(n,nn,dot(a,b)/(dot(a,a)*dot(b,b))**.5),flush=True);L_=dot(d,d)**.5
    if n=='taper 32':continue
    for f in(-.03,-.01,-.003,.003,.01,.03):
        q_={k:v+f/nn*y/L_ for (k,v),y in zip(w.items(),d)};q=pay(q_)-P1;print('   gain foretold %+.3f | got %+.3f (%.3f), median life %+.3f | acts moved %.4f'%(f*dot(a,b)/nn/L_,q.mean(),q.std()/len(q)**.5,np.median(q),moved(q_,w)),flush=True)

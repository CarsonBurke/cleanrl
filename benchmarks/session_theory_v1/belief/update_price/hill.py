# Is the ~19 plateau a hilltop, or a place where only the critic's pull is zero? From the mean weights of the flowing learner's last 2,000 turns:
# the true pull, by nudging the act both ways in branched simulator bodies on the same luck (measurement only, never part of a method), set against the critic's; pay along each; then a climb on the true pull alone.
import sys,time,copy,numpy as np,torch,gymnasium as gym,mujoco
from mujoco import rollout
from concurrent.futures import ThreadPoolExecutor
from torch.func import functional_call
R='/home/marvin/Documents/repositories/cleanrl/';sys.path.insert(0,R)
from cleanrl.td7.encoderdoubt.td7_encoder_tape_v1 import Actor,Encoder,Critics,circle_coordinates,sense
P=R+'runs/HalfCheetah-v4__td7_encoder_tape_v1__1__1798200259/';dev='cuda';torch.manual_seed(1)
arm,rate,IT,TH=sys.argv[1],sys.argv[2],int(sys.argv[3]),int(sys.argv[4]);B,H=2048,128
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
t0=time.time();P0=pay(w);print('%s %s | mean weights pay %.3f +- %.3f, end weights %.3f | %.0f s'%(arm,rate,P0.mean(),P0.std()/B**.5,pay(SN[-1]).mean(),time.time()-t0),flush=True)
r=G(7);x=run(w,x0,300,r)[0];half=[{},{}];S_=[]
for k in range(16):
    x=run(w,x,10,r)[0];s,z,g=truth(w,x,r);g['critic']=critic(w,s,z);S_.append(s)
    for n,v in g.items():
        h=pull(w,s,z,v);half[k%2][n]=[a+b/8 for a,b in zip(half[k%2].get(n,[0]*len(h)),h)]
print('pulls from %d nudged states | %.0f s'%(16*B,time.time()-t0))
for n in half[0]:
    q2=dot(half[0][n],half[1][n]);c0,c1=half[0]['critic'],half[1]['critic'];cc=dot(c0,c1);x_=(dot(half[0][n],c1)+dot(half[1][n],c0))/2
    print('  %-9s size %.3f (halves agree %.2f) | cosine with the critic pull, noise taken out %.2f'%(n,np.sign(q2)*abs(q2)**.5,q2/(dot(half[0][n],half[0][n])*dot(half[1][n],half[1][n]))**.5,x_/(abs(q2)*cc)**.5),flush=True)
S_=torch.cat(S_)[::8]
def moved(p,q_):
    with torch.no_grad():return (pi(p,S_)[0]-pi(q_,S_)[0]).pow(2).mean().sqrt().item()
def along(d,size):
    e=1e-4
    for _ in range(14):
        n={k:v+e*y for (k,v),y in zip(w.items(),d)};e*=np.clip(size/max(moved(n,w),1e-9),.02,50)
    return n
for n in('taper 64','critic'):
    d=[(a+b)/2 for a,b in zip(half[0][n],half[1][n])];o=[]
    for z in(-.02,.01,.02,.04,.08):
        q=pay(along([np.sign(z)*y for y in d],abs(z)))-P0;o.append('%+.2f: %+.3f'%(z,q.mean())+' (%.3f)'%(q.std()/B**.5))
    print('  pay along the %s pull, acts moved '%('true' if 't' in n[:1] else 'critic'),' '.join(o),flush=True)
for lab in('true','critic'):
    p={k:v.clone().requires_grad_(True) for k,v in w.items()};op=torch.optim.Adam(p.values(),3e-4);r=G(11);y=run(w,x0,300,r)[0];line=[]
    for i in range(1,IT+1):
        q_={k:v.detach() for k,v in p.items()};y=run(q_,y,10,r)[0]
        if lab=='true':s,z,g=truth(q_,y,r);g=g['taper 64']
        else:s=see(y);z=torch.randn(len(s),6,device=dev,generator=r);g=critic(q_,s,z)
        for v,h in zip(p.values(),pull(q_,s,z,g)):v.grad=-h
        op.step()
        if i in(5,10,20,40,80,120,160,200,300,400):q_={k:v.detach().clone() for k,v in p.items()};line.append('%d: %.2f (%.3f)'%(i,pay(q_).mean(),moved(q_,w)));print('  climb on the',lab,'pull, step: pay (acts moved)',line[-1],'| %.0f s'%(time.time()-t0),flush=True)
    torch.save({k:v.detach() for k,v in p.items()},'/var/tmp/oab/leak/hill_%s_%s_%s.pt'%(arm,rate,lab))

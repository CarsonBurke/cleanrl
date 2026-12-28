"""Costate test: p(s)=dh/ds learnt from the DERIVATIVE of the value row through the learnt body at lived places, against the slope of h.
Measurement only. One small write of the shared actor along the agent's own slopes of r^+h(f^), taken from different lived places, scaled to
the same .05 rms change of the act over recent places. True change of a 250-turn return (half the difference of + and -), 96 real starts."""
import sys,os,copy,numpy as np,torch,gymnasium as gym,time
sys.path.insert(0,'/var/tmp/oab/neon')
from one_life_neural_every_step_v1 import ActorNet,BodyNet,ValueNet
dev='cuda';arm,ep=sys.argv[1],int(sys.argv[2]);d='/var/tmp/oab/neon/one_life_neural_v1_%s_s1_std0.1'%arm;t0=time.time();N=96;H=250
S=torch.load(d+'/life_rows.pt',map_location=dev,weights_only=False)['S'].float();C=torch.load(d+'/ckpt_ep%02d.pt'%ep,map_location=dev,weights_only=False);n=C['step'];a=C['args']
st=[C[k].to(dev).float() for k in('obs_mean','obs_std','y_mean','y_std')];pi=ActorNet(17,6,a['act_width']).to(dev);V=ValueNet(17,a['h_width']).to(dev);B=BodyNet(17,6,a['body_width']).to(dev)
for net,k in((pi,'actor'),(V,'value'),(B,'body')):net.load_state_dict(C[k])
V.requires_grad_(False);B.requires_grad_(False);P=list(pi.parameters());g=np.random.default_rng(5);E=[gym.make('HalfCheetah-v4').unwrapped for _ in range(N)]
rec=S[n-1000:n];start=rec[torch.as_tensor(g.choice(1000,N,replace=False),device=dev)].double().cpu().numpy()
for e in E:e.reset(seed=0)
def slope(s):
    out=[torch.zeros_like(p) for p in P]
    for c in s.split(2500):
        r,f=B.predict(c,pi(c,*st[:2]),*st);G=torch.autograd.grad((r+V(f,*st[:2])).sum(),P)
        for o,x in zip(out,G):o+=x
    return out
def moved(D,c):
    q=copy.deepcopy(pi)
    with torch.no_grad():
        for p,x in zip(q.parameters(),D):p+=c*x
    return q
@torch.no_grad()
def scaled(D):
    m=pi(rec,*st[:2]);c=1e-3/torch.sqrt(sum((x**2).sum() for x in D))
    for _ in range(40):
        z=float((moved(D,c)(rec,*st[:2])-m).square().mean().sqrt());c=c*min(4,.05/max(z,1e-12))
        if abs(z-.05)<5e-4:break
    return [x*c for x in D]
@torch.no_grad()
def play(q):
    o=start.copy();R=np.zeros(N)
    for e,s in zip(E,o):e.set_state(np.r_[0.,s[:8]],s[8:])
    for t in range(H):
        u=q(torch.as_tensor(o,dtype=torch.float32,device=dev),*st[:2]).cpu().numpy()
        for i,e in enumerate(E):o[i],r,*_=e.step(u[i]);R[i]+=r
    return R

from torch.func import vmap,jacrev
om,sd=st[0],st[1];Pi=lambda x:pi(x[None],*st[:2])[0]
def one(x):
    r,f=B.predict(x[None],Pi(x)[None],*st);return torch.cat([r,f[0]])
S0=S[:n]
with torch.no_grad():
    J=torch.cat([vmap(jacrev(one))(c) for c in S0.split(1000)]);out=torch.cat([torch.cat([r[:,None],f],1) for r,f in (B.predict(c,pi(c,*st[:2]),*st) for c in S0.split(2500))])
rs=J[:,0]*sd;M=J[:,1:]*sd[None,None]/sd[None,:,None];land=out[:,1:]            # everything in units of the places' spread
print('%s ep%02d closed-loop one-step Jacobian: largest singular value median %.2f, 90%% %.2f'%(arm,ep,*torch.quantile(torch.linalg.matrix_norm(M[::7],2),torch.tensor([.5,.9],device=dev))))
nn=torch.nn;torch.manual_seed(1)
net=nn.Sequential(nn.Linear(17,256),nn.LayerNorm(256),nn.SiLU(),nn.Linear(256,256),nn.LayerNorm(256),nn.SiLU(),nn.Linear(256,17)).to(dev);nn.init.zeros_(net[-1].weight);nn.init.zeros_(net[-1].bias)
nz=lambda x:((x-om)/sd).clamp(-10,10);opt=torch.optim.Adam(net.parameters(),3e-4,betas=(0.,.999),fused=True);X,Xl=nz(S0),nz(land);U=12000;tr=[]
def upd(i):
    with torch.no_grad():tg=rs[i]+torch.einsum('bji,bj->bi',M[i],net(Xl[i]))
    l=(net(X[i])-tg).square().mean();return l,torch.autograd.grad(l,list(net.parameters()))
updc=torch.compile(upd)
for k in range(U):
    l,G=updc(torch.randint(0,n,(256,),device=dev))
    for q,x in zip(net.parameters(),G):q.grad=x
    opt.step()
    if k%2000==1999:tr.append((round(float(l),3),round(float(net(X[::9]).detach().square().mean().sqrt()),2)))
print('   costate fit (loss, rms p) every 2000 updates',tr,'t %d'%(time.time()-t0),flush=True)
net.requires_grad_(False)
def slope_p(s):
    out=[torch.zeros_like(q) for q in P]
    for c in s.split(2500):
        r,f=B.predict(c,pi(c,*st[:2]),*st);w=net(nz(f.detach()))/sd
        for o,x in zip(out,torch.autograd.grad((r.sum()+(f*w).sum()),P)):o+=x
    return out
with torch.enable_grad():
    y=land.clone().requires_grad_(True);gh=torch.autograd.grad(V(y,*st[:2]).sum(),y)[0]*sd;gp=net(Xl)
print('   slope of h: rms %.2f; costate rms %.2f; cosine over lived landings %.2f'%(gh.square().mean().sqrt(),gp.square().mean().sqrt(),torch.nn.functional.cosine_similarity(gh.flatten(),gp.flatten(),dim=0)))
b=play(pi);print('   base %.1f'%b.mean())
for k,s0 in {'whole life':S0,'last 1000':rec}.items():
    for nm,fn in (('h',slope),('costate',slope_p)):
        D=scaled(fn(s0));x,y=play(moved(D,1)),play(moved(D,-1));w=(x-y)/2;print('   %-10s %-8s along %+6.1f, half difference %+6.1f +- %.1f'%(k,nm,(x-b).mean(),w.mean(),w.std()/N**.5),flush=True)
print('   t %d'%(time.time()-t0))

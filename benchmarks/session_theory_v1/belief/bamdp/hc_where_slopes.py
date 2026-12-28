"""Measurement only. One small write of the shared actor along the agent's own slopes of r^+h(f^), taken from different lived places, scaled to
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
b=play(pi);print('%s ep%02d base %.1f'%(arm,ep,b.mean()));z={}
torch.manual_seed(0);back=torch.cos(rec[:,1])<0
Q={'whole life':S[:n],'last 5000':S[max(0,n-5000):n],'last 1000':rec,'last 200':S[n-200:n]}
for k,s in Q.items():
    D=scaled(slope(s));z[k]=D;x,y=play(moved(D,1)),play(moved(D,-1));w=(x-y)/2;print('   %-11s along %+6.1f, half difference %+6.1f +- %.1f'%(k,(x-b).mean(),w.mean(),w.std()/N**.5),flush=True)
f=[]
for j in range(4):
    D=scaled([torch.randn_like(p) for p in P]);f.append(((play(moved(D,1))-play(moved(D,-1)))/2).mean())
print('   random writes, half differences',np.round(f,1),'| cosine of whole-life and last-1000 writes %.2f | recent on back %.2f | t %d'%(float(sum((x*y).sum() for x,y in zip(z['whole life'],z['last 1000']))/torch.sqrt(sum((x*x).sum() for x in z['whole life'])*sum((x*x).sum() for x in z['last 1000']))),back.float().mean(),time.time()-t0))

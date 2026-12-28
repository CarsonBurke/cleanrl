"""Slope of the fitted average pay in the actor, through the value equations: the usual act slopes, reweighted by w_i (sum 1) from one
linear solve over the last-layer features of h at all lived rows. No window, no threshold.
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

R=torch.load(d+'/life_rows.pt',map_location=dev,weights_only=False);A_,Rw,Sn=R['A'][:n].float(),R['R'][:n].float(),R['Sn'][:n].float();S0=S[:n]
lin=[m for m in V.modules() if isinstance(m,torch.nn.Linear)][-1];box={};lin.register_forward_hook(lambda m,i,o:box.__setitem__('f',i[0]))
@torch.no_grad()
def phi(x):V(x,*st[:2]);return box['f'].double()
with torch.no_grad():
    m=pi(S0,*st[:2]);rm,fm=B.predict(S0,m,*st);ra,fa=B.predict(S0,A_,*st);F0=phi(S0);mu=F0.mean(0);F0=F0-mu
    one=torch.ones(n,1,device=dev,dtype=torch.float64);Psi=torch.cat([one,F0],1);D=torch.cat([one,F0-((phi(Sn)-mu)+phi(fm)-phi(fa))],1);y=(Rw+rm-ra).double()
    A=Psi.T@D/n;U,sv,Vh=torch.linalg.svd(A);res=[]
    e=torch.zeros(len(A),device=dev,dtype=torch.float64);e[0]=1
    Ai=torch.linalg.pinv(A,rtol=1e-10);u=Ai@(Psi.T@y/n);lam=Ai.T@e;w=(Psi@lam)/n
b=play(pi);wr=w[n-1000:].sum();bk=torch.cos(S0[:,1])<0
print('%s ep%02d base %.1f (%.2f a turn) | rho: learnt %.2f, solved %.2f | sum w %.2f, sum|w| %.2f, rows it amounts to 1/sum w^2 = %.0f of %d | weight on last 1000 rows %.2f (uniform %.2f), on back %.2f (rows %.2f) | cond %.0e'%(arm,ep,b.mean(),b.mean()/H,C['rho'],float(u[0]),float(w.sum()),float(w.abs().sum()),float(1/(w**2).sum()),n,float(wr),1000/n,float(w[bk].sum()),float(bk.float().mean()),float(sv[0]/sv[-1])),flush=True)
W2=copy.deepcopy(V)
with torch.no_grad():[m for m in W2.modules() if isinstance(m,torch.nn.Linear)][-1].weight.copy_(u[1:][None].float())
def wslope(wt,val):
    out=[torch.zeros_like(p) for p in P]
    for c,q in zip(S0.split(2500),wt.float().split(2500)):
        r,f=B.predict(c,pi(c,*st[:2]),*st)
        for o,x in zip(out,torch.autograd.grad((q*(r+val(f,*st[:2]))).sum(),P)):o+=x
    return out
un=torch.full((n,),1/n,device=dev)
for nm,wt,val in(('uniform, learnt h',un,V),('weights, learnt h',w,V),('uniform, solved h',un,W2),('weights, solved h',w,W2)):
    D=scaled(wslope(wt,val));x,y=play(moved(D,1)),play(moved(D,-1));z=(x-y)/2;print('   %-18s along %+6.1f, half difference %+6.1f +- %.1f'%(nm,(x-b).mean(),z.mean(),z.std()/N**.5),flush=True)
print('   t %d'%(time.time()-t0))

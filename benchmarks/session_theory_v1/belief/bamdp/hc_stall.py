"""Measurement only. Why does the one-net agent (v5) stall? At one checkpoint: (1) how well does q(s,m(s)) follow the frozen rule's own later pay;
(2) the same for the last layer solved exactly (mean-pay LSTD, all lived rows, today's features and rule); (3) true change of a 250-turn return when the
actor makes one write of .05 rms along each one's slope, against random writes. 96 real starts from recent places."""
import sys,copy,glob,time,numpy as np,torch,gymnasium as gym
sys.path.insert(0,'.')
from cleanrl.one_life_neural_v5 import WorthNet,ActorNet
dev='cuda';d,ep=sys.argv[1],int(sys.argv[2]);t0=time.time();N=96
L=torch.load(d+'/life_rows.pt',map_location=dev,weights_only=False);C=torch.load(d+'/ckpt_ep%02d.pt'%ep,map_location=dev,weights_only=False);n=C['step']
S,A,R,Sn=[L[k].float()[:n] for k in('S','A','R','Sn')];st=[C[k].to(dev).float() for k in('obs_mean','obs_std')];ar=C['args']
q=WorthNet(17,6,ar['q_width']).to(dev);q.load_state_dict(C['worth']);pi=ActorNet(17,6,ar['act_width']).to(dev);pi.load_state_dict(C['actor']);q.requires_grad_(False)
z=lambda s:((s-st[0])/st[1]).clamp(-10,10);f=lambda s,a:torch.cat([q.net[:-1](torch.cat([z(s),a],-1)),torch.ones(len(s),1,device=dev)],1);W0=torch.cat([q.net[-1].weight[0],q.net[-1].bias])
@torch.no_grad()
def solve(ridge,noise):
    g=torch.Generator(dev).manual_seed(0);AA=torch.zeros(257,257,device=dev,dtype=torch.float64);b=torch.zeros(257,device=dev,dtype=torch.float64);mu=0
    F=[(f(S[i],A[i]).double(),f(Sn[i],(pi(Sn[i],*st)+noise*torch.randn(len(i),6,device=dev,generator=g)).clamp(-1,1)).double(),R[i].double()) for i in torch.arange(n,device=dev).split(8192)]
    P,Q,r=[torch.cat(x) for x in zip(*F)];mu=P[:,:-1].mean(0);X=torch.cat([torch.ones(n,1,device=dev,dtype=torch.float64),P[:,:-1]-mu],1)      # Z = 1, centred features
    M=X.T@torch.cat([torch.ones(n,1,device=dev,dtype=torch.float64),(P-Q)[:,:-1]],1)/n;v=X.T@r/n;D=ridge*torch.diag(X.square().mean(0));D[0]=0
    w=torch.linalg.solve(M+D,v);return float(w[0]),torch.cat([w[1:],-(w[1:]@mu)[None]]).float(),float((r-w[0]-(P-Q)[:,:-1]@w[1:]).square().mean().sqrt())
E=[gym.make('HalfCheetah-v4').unwrapped for _ in range(N)];g=np.random.default_rng(5)
for e in E:e.reset(seed=0)
start=S[n-3000:][torch.as_tensor(g.choice(3000,N,replace=False),device=dev)].double().cpu().numpy()
@torch.no_grad()
def play(p,H,keep=False):
    o=start.copy();G=np.zeros(N);O=[];Rw=[]
    for e,s in zip(E,o):e.set_state(np.r_[0.,s[:8]],s[8:])
    for t in range(H):
        if keep:O.append(o.copy())
        u=p(torch.as_tensor(o,dtype=torch.float32,device=dev),*st).cpu().numpy();r=np.zeros(N)
        for i,e in enumerate(E):o[i],r[i],*_=e.step(u[i])
        G+=r;Rw.append(r)
    return (np.array(O),np.array(Rw)) if keep else G
O,Rw=play(pi,500,True);rt=Rw[250:].mean();true=np.array([(Rw[t:t+250]-rt).sum(0) for t in(0,50,100,200)]).ravel();so=torch.as_tensor(np.concatenate([O[t] for t in(0,50,100,200)]),dtype=torch.float32,device=dev)
H={'the agent\'s own q':(float(C['rho']),W0,float('nan'))}
for rg in(1e-6,1e-4,1e-3):H['solved, ridge %.0e'%rg]=solve(rg,ar['act_std'])
print('%s ep%02d | true pay a turn, frozen rule without noise: first 250 %.2f, later %.2f | true worth: std %.1f'%(d.split('/')[-1],ep,Rw[:250].mean(),rt,true.std()))
P=list(pi.parameters());rec=S[n-5000:]
def slope(w,s):
    out=[torch.zeros_like(p) for p in P]
    for c in s.split(2500):
        for o,x in zip(out,torch.autograd.grad((f(c,pi(c,*st))@w).sum(),P)):o+=x
    return out
def moved(D,c):
    p2=copy.deepcopy(pi)
    with torch.no_grad():
        for p,x in zip(p2.parameters(),D):p+=c*x
    return p2
@torch.no_grad()
def scaled(D):
    m=pi(rec,*st);lo,hi=0.,1/float(torch.sqrt(sum((x**2).sum() for x in D)))
    size=lambda c:float((moved(D,c)(rec,*st)-m).square().mean().sqrt())
    while size(hi)<.05:hi*=2
    for _ in range(25):
        c=(lo+hi)/2
        if size(c)<.05:lo=c
        else:hi=c
    return [x*lo for x in D]
base=play(pi,250);gains=lambda D:((lambda x,y:'along %+6.1f, half difference %+6.1f +- %.1f'%((x-base).mean(),((x-y)/2).mean(),((x-y)/2).std()/N**.5))(play(moved(D,1),250),play(moved(D,-1),250)))
for k,(rho,w,ms) in H.items():
    v=(f(so,pi(so,*st).detach())@w).detach().cpu().numpy()
    print('  %-20s rho %5.2f row miss %.2f | worth: std %5.1f, corr with true %+.2f, slope of true on it %+.2f | return %.0f: %s'%(k,rho,ms,v.std(),np.corrcoef(v,true)[0,1],np.polyfit(v,true,1)[0],base.mean(),gains(scaled(slope(w,rec)))),flush=True)
torch.manual_seed(0);print('  random writes:',*[gains(scaled([torch.randn_like(p) for p in P])) for _ in range(3)],sep='\n      ');print('  %.0fs'%(time.time()-t0))

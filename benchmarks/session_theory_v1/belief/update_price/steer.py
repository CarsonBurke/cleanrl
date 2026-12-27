# How many kinds of change in the critic's level can an act steer into? The level is V(y)= mean of Q over acts at the landing y. A change dV of it moves the worth of an act by .99 dV(y(s,a)); only its slope in the act matters, a change shared by all landings drops out (Astra).
# Critic taught 3,000 updates on the life's rows (Adam 3e-4, 256 a turn); the level's change over every 50 updates is one column. Rows: 512 places on the held weights' path x 6 act coordinates, slope by stepping the body with the act nudged +-.02 (measurement only), times the act spread, so in units of pay.
# Share of the square kept by the best k directions; and by directions found in the first half of the training for the changes of the second half (k from the past only).
import mujoco
from mujoco import rollout
from concurrent.futures import ThreadPoolExecutor
TH=6
import sys,copy
src=open('/home/marvin/Documents/repositories/cleanrl/benchmarks/session_theory_v1/belief/update_price/price.py').read().replace('E,T,T0=32,1500,500','E,T,T0=8,1000,300');exec(src[:src.index("S0,r0=live(w)")])
arm=sys.argv[2];K=12;W_=50_000;grid=[.0025,.005,.01,.015,.02,.03,.04,.06,.08,.12]
X=torch.tensor(np.array(np.memmap(P+'life.f32',dtype='f4',mode='r').reshape(-1,44)[at*1000-W_:at*1000]),device=dev);one=gym.make('HalfCheetah-v4',max_episode_steps=10**9);rng=torch.Generator(dev).manual_seed(9+100*int(sys.argv[4]))
@torch.no_grad()
def stretch(p,k):
    o=one.reset(seed=5000+100*int(sys.argv[4])+k)[0];R_=[]
    for t in range(1000):
        s=sense(o[None],circ);x=torch.tensor(s,device=dev);m,l=functional_call(A,p,(x,N.zs(x)));a=(m+l.exp()*torch.randn(m.shape,device=dev,generator=rng)).clamp(-1,1).cpu().numpy()
        o,r,*_=one.step(a[0]);R_.append(np.concatenate([s[0],a[0],sense(o[None],circ)[0],[r,1.]]))
    return torch.tensor(np.array(R_,'f4'),device=dev)
ps=list(Q.parameters());opt=torch.optim.Adam(ps,3e-4,fused=True);T_=copy.deepcopy(Q)
def refit(p,n):
    with torch.no_grad():
        s,u,s2=X[:,:18],X[:,18:24],X[:,24:42];z,z2=N.zs(s),N.zs(s2);za=N.zsa(z,u);m2,l2=functional_call(A,p,(s2,z2));l2=l2.exp()
    for q_ in ps:q_.requires_grad_(True)
    for it in range(n):
        for h in opt.param_groups:h['lr']=3e-4 if it<n*2//3 else 1e-4
        i=torch.randint(0,len(X),(1024,),device=dev,generator=rng)
        with torch.no_grad():a2=(m2[i]+l2[i]*torch.randn_like(m2[i])).clamp(-1,1);y=X[i,42:43]+.99*T_(s2[i],a2,N.zsa(z2[i],a2),z2[i]).mean(1,keepdim=True)
        loss=(y-Q(s[i],u[i],za[i],z[i])).pow(2).mean();opt.zero_grad();loss.backward();opt.step()
        with torch.no_grad():torch._foreach_lerp_(list(T_.parameters()),ps,.005)
    for q_ in ps:q_.requires_grad_(False)
eps=torch.randn(1000,6,device=dev)
def q(p,s):
    zs=N.zs(s);m,l=functional_call(A,p,(s,zs));a=(m+l.exp()*eps).clamp(-1,1);return Q(s,a,N.zsa(zs,a),zs).mean(1)
def act(p,s):return functional_call(A,p,(s,N.zs(s)))[0]
w={k:v.detach().clone() for k,v in A.named_parameters()};b=w;refit(w,6000);x=stretch(w,99);X=torch.cat([X[1000:],x]);S0=x[:,:18]
E,T,T0=8,1500,500;noise=torch.randn(T,E,6,device=dev)
at_=lambda f:{a:w[a]+f*(b[a]-w[a]) for a in w}
def lived(p):
    o=np.stack([e.reset(seed=1000+i)[0] for i,e in enumerate(envs)]);r_=[]
    with torch.no_grad():
        for t in range(T):
            s=sense(o,circ);x=torch.tensor(s,device=dev);m,l=functional_call(A,p,(x,N.zs(x)));a=(m+l.exp()*noise[t]).clamp(-1,1).cpu().numpy();z=[envs[i].step(a[i]) for i in range(E)];o=np.stack([k[0] for k in z])
            if t>=T0:r_.append(np.concatenate([s,a,sense(o,circ),np.array([[k[1]] for k in z])],1))
    return torch.tensor(np.concatenate(r_).astype('f4'),device=dev)
eps=torch.randn((T-T0)*E,6,device=dev)
def V(p,s):
    zs=N.zs(s);m,l=functional_call(A,p,(s,zs));return sum(Q(s,(a:=(m+l.exp()*torch.randn_like(m)).clamp(-1,1)),N.zsa(zs,a),zs).mean(1) for _ in range(8))/8
def miss(x):
    s,u,s2,r_=x[:,:18],x[:,18:24],x[:,24:42],x[:,42];zs=N.zs(s);return (r_+.99*V(w,s2)-Q(s,u,N.zsa(zs,u),zs).mean(1)).mean().item()
from torch.func import hessian,vjp
arm,sd_,AGE=sys.argv[2],int(sys.argv[4]),at*1000;TT=12000;W_=len(X);M=torch.cat([X,torch.zeros(TT,44,device=dev)]);n=W_
envs=envs[:8];E,T,T0=8,1000,300;noise=torch.randn(T,E,6,device=dev,generator=torch.Generator(dev).manual_seed(77))
names=[k for k in w if 'logstd' not in k];rest={k:w[k] for k in w if k not in names};wm={k:w[k].detach().clone() for k in names};shp=[(k,wm[k].shape,wm[k].numel()) for k in names]
def tree(v):
    o={};i=0
    for k,sh,c in shp:o[k]=v[i:i+c].view(sh);i+=c
    return o
m_=torch.cat([wm[k].flatten() for k in names]);p=len(m_)
def mean_(v,s,z):return functional_call(A,{**tree(v),**rest},(s,z))[0]
qs=torch.cat([torch.zeros(1,device=dev),torch.logspace(-16,-6,21,device=dev)]);G=len(qs);off=torch.zeros(G,p,device=dev);Pd=(qs*AGE)[:,None].repeat(1,p);wt=torch.full((G,),1/G,device=dev,dtype=torch.double)
def qa(a,s,z):return Q(s,a[None],N.zsa(z,a[None]),z).mean()
with torch.no_grad():
    d=[]
    for i in range(0,W_,4096):
        x=X[i:i+4096];z=N.zs(x[:,:18]);d.append(x[:,42]+.99*V(w,x[:,24:42])-Q(x[:,:18],x[:,18:24],N.zsa(z,x[:,18:24]),z).mean(1))
    ss=torch.cat(d).pow(2).sum().item();sn=W_
quiet=lambda v:(lambda pp:live(pp)[1].mean())({**tree(v),**{k:(torch.full_like(b,0.) if 'weight' in k else torch.full_like(b,-10.)) for k,b in rest.items()}})
begin=0.;first=m_.clone();SB=X[-1000:,:18];zB=N.zs(SB);a0=mean_(m_,SB,zB)
ps=list(Q.parameters());tp=list(T_.parameters())
def read(xx,dl,tau2,h):
    global off,Pd,wt
    with torch.no_grad():
        Px=Pd*xx;S=tau2+(Px*xx).sum(1);zz=dl-(off@xx);lw=wt.log()+(-.5*zz*zz/S-.5*S.log()).double();wt=torch.softmax(lw,0);k=Px/S[:,None];off+=k*zz[:,None];Pd-=k*Px
        nw=(1-h)*wt+h/G;f=((1-h)*wt/nw).float()[:,None];wf=wt.float()
        gm=wf@off;v=(wf@Pd)+(wf@(off-gm).pow(2));nm=f*off+(1-f)*gm;Pd=f*(Pd+(off-nm).pow(2))+(1-f)*(v+(gm-nm).pow(2))+qs[:,None];off=nm;wt=nw/nw.sum()
PAST=int(sys.argv[5]);tau2=ss/sn;spread=lambda:(lambda jj:[(torch.einsum('bip,p,bip->bi',jj,(wt.float()@Pd),jj).mean()**.5).item(),(torch.einsum('bip,p->bi',jj,wt.float()@off).pow(2).mean()**.5).item()])(JJ)
JJ=torch.func.vmap(torch.func.jacrev(lambda v,s,z:mean_(v,s[None],z[None])[0]),(None,0,0))(m_,SB[::20],zB[::20]).detach();dd=torch.cat(d)

xs=None
env=gym.make('HalfCheetah-v4').unwrapped;MM=env.model;circ=circle_coordinates(MM);D_=[mujoco.MjData(MM) for _ in range(TH)];pool_=ThreadPoolExecutor(TH);dt=env.dt;nq,nv=MM.nq,MM.nv
def step(x,a):
    """many bodies one act: state rows [qpos,qvel]"""
    n=len(x);cut=np.linspace(0,n,TH+1).astype(int);u=np.repeat(a[:,None].astype('f8'),env.frame_skip,1)
    f=lambda i:rollout.rollout(MM,D_[i],x[cut[i]:cut[i+1]],u[cut[i]:cut[i+1]])[0].reshape(cut[i+1]-cut[i],env.frame_skip,-1)[:,-1].copy()
    y=np.concatenate(list(pool_.map(f,[i for i in range(TH) if cut[i+1]>cut[i]])));return y,(y[:,0]-x[:,0])/dt-.1*np.square(a).sum(1)
see=lambda x:torch.tensor(sense(np.concatenate([x[:,1:nq],x[:,nq:nq+nv]],1),circ),dtype=torch.float32,device=dev)
def fresh(n,seed):return np.stack([np.concatenate([*(lambda e:(e.data.qpos,e.data.qvel))((env.reset(seed=seed+i),env)[1])]) for i in range(n)])
import math
def drive(v,ls,x,T,r,keep=False):
    R_=[];K_=[]
    pp={**tree(v),**rest}
    for t in range(T):
        s=see(x)
        with torch.no_grad():m,l=functional_call(A,pp,(s,N.zs(s)))
        l=l if ls is None else torch.full_like(l,math.log(ls));a=(m+l.exp()*torch.randn(m.shape,device=dev,generator=r)).clamp(-1,1);x,q_=step(x,a.cpu().numpy().astype('f8'));R_.append(q_)
        if keep:K_.append(torch.cat([s,a,see(x),torch.tensor(q_,dtype=torch.float32,device=dev)[:,None]],1))
    return x,np.array(R_),K_
GG=lambda k:torch.Generator(dev).manual_seed(k);x0=fresh(1024,10_000)
def pay(v):q_=drive(v,.0067,x0,550,GG(1))[1][150:].mean(0);return q_.mean(),q_.std()/32
nd=torch.distributions.Normal(0,1)
def clipmean(m,s):
    a_,b_=(-1-m)/s,(1-m)/s;f=lambda y:torch.exp(-.5*y*y)/math.sqrt(2*math.pi);return m*(nd.cdf(b_)-nd.cdf(a_))+s*(f(a_)-f(b_))-nd.cdf(a_)+1-nd.cdf(b_)


# (measurement) rows made afresh by the weights being audited


import torch.func as F_

P_={**tree(m_),**rest};xs_=drive(m_,None,fresh(512,50_000),200,GG(20))[0]
with torch.no_grad():
    s0=see(xs_);mu,l=functional_call(A,P_,(s0,N.zs(s0)));sd=l.exp();a0_=(mu+sd*torch.randn(mu.shape,device=dev,generator=GG(3))).clamp(-1,1).cpu().numpy().astype('f8');c_=.02;Y=[]
    for i in range(6):
        for sg in(1,-1):u=a0_.copy();u[:,i]+=sg*c_;Y.append(see(step(xs_,u)[0]))
    Y=torch.cat(Y);zY=N.zs(Y);m2,l2=functional_call(A,P_,(Y,zY));ep_=torch.randn(16,512,6,device=dev,generator=GG(4)).repeat(1,12,1);ZQ=[((a:=(m2+l2.exp()*e).clamp(-1,1)),N.zsa(zY,a)) for e in ep_]
    al=(mu+sd*torch.randn(16,*mu.shape,device=dev,generator=GG(7))).clamp(-1,1);z0=N.zs(s0);ZA=[(a,N.zsa(z0,a)) for a in al]
def level():
    with torch.no_grad():return (sum(Q(Y,a,z,zY).mean(1) for a,z in ZQ)/16).view(6,2,512)
def acts_():
    with torch.no_grad():f=torch.stack([Q(s0,a,z,z0).mean(1) for a,z in ZA]);return f-f.mean(0)
ps=list(Q.parameters());tp=list(T_.parameters());L=[level()];C=[acts_()]
for t in range(1,3001):
    b_=X[torch.randint(0,len(X),(256,),device=dev,generator=rng)];s1,a1,s2_=b_[:,:18],b_[:,18:24],b_[:,24:42]
    with torch.no_grad():z1,z2_=N.zs(s1),N.zs(s2_);m3,l3=functional_call(A,P_,(s2_,z2_));a2=(m3+l3.exp()*torch.randn(m3.shape,device=dev,generator=rng)).clamp(-1,1);y=b_[:,42:43]+.99*T_(s2_,a2,N.zsa(z2_,a2),z2_).mean(1,keepdim=True);za=N.zsa(z1,a1)
    for q_ in ps:q_.requires_grad_(True)
    loss=(y-Q(s1,a1,za,z1)).pow(2).mean();opt.zero_grad();loss.backward();opt.step()
    for q_ in ps:q_.requires_grad_(False)
    with torch.no_grad():torch._foreach_lerp_(tp,ps,.005)
    if t%50==0:L.append(level());C.append(acts_())
L=torch.stack(L);sl=lambda d:(.99*(d[...,0,:]-d[...,1,:])/(2*c_)*sd.T).flatten(-2)
W=sl(L[1:]-L[:-1]);d1=L[1:]-L[:-1];C=torch.stack(C)
n_=lambda x:x.pow(2).mean().sqrt().item()
print('at %d,000 turns | act claim of the critic %.3f, slope of its level at landings, same units, a coordinate %.3f'%(at,n_(C[0]),n_(sl(L[0]))))
for g in(1,20,60):print('  over %4d updates: level changes by %.2f, of which an act can steer into %.3f (all six coordinates); the critic\'s own act part changes by %.3f'%(50*g,n_(L[g:]-L[:-g]),n_(sl(L[g:]-L[:-g]))*6**.5,n_(C[g:]-C[:-g])),flush=True)
ks=(1,2,4,8,16,32)
S=torch.linalg.svdvals(W).pow(2);print('  best k directions keep, k=1 2 4 8 16 32: '+' '.join('%.2f'%(S[:k].sum()/S.sum()) for k in ks))
U,_,_=torch.linalg.svd(W[:30].T,full_matrices=False);B=W[30:];print('  directions from the first half, on the second half\'s changes, k=1 2 4 8 16 30: '+' '.join('%.2f'%((B@U[:,:k]).pow(2).sum()/B.pow(2).sum()) for k in(1,2,4,8,16,30)))
w2=L[-1]-L[30];w2=sl(w2);print('  same, on the second half\'s whole change: '+' '.join('%.2f'%((w2@U[:,:k]).pow(2).sum()/w2.pow(2).sum()) for k in(1,2,4,8,16,30)))
F2=d1.reshape(len(d1),-1);S2=torch.linalg.svdvals(F2).pow(2);print('  for comparison, the level change itself: '+' '.join('%.2f'%(S2[:k].sum()/S2.sum()) for k in ks))

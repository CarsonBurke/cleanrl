# Is the push the true errors give a message about better acts? Rows made afresh by the held weights themselves (64 bodies side by side), errors by the same frozen critic, which never saw them.
# raw: act less mean act; centred: less the mean of the CLIPPED act; decoy: centred act drawn afresh from the same law and never taken, so any push in it comes from place, not act; past: the life's own last rows as before; past decoy likewise.
# Noise law mix, weighing by size as in noise_law.py; wager against fair coins; pay along the best guess at quiet spread, 1,024 bodies of 400 turns (measurement only).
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
B_=torch.load('/var/tmp/oab/leak/w_%d_%s.pt'%(at,arm),map_location=dev);C_=torch.load('/var/tmp/oab/leak/w_%d_double.pt'%at,map_location=dev)
w=B_['last'];b=C_['mean'];X=B_['X'];Q.load_state_dict(B_['Q']);T_.load_state_dict(B_['T']);x=stretch(w,99);X=torch.cat([X[1000:],x]);S0=x[:,:18]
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
arm,sd_,AGE=sys.argv[2],int(sys.argv[4]),700_000;TT=12000;W_=len(X);M=torch.cat([X,torch.zeros(TT,44,device=dev)]);n=W_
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
begin=quiet(m_);first=m_.clone();SB=X[-1000:,:18];zB=N.zs(SB);a0=mean_(m_,SB,zB)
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
P0=pay(m_)
xb=drive(m_,None,fresh(64,50_000),200,GG(2))[0];F_=torch.cat(drive(m_,None,xb,80,GG(3),True)[2])
def errs(x):
    with torch.no_grad():return torch.cat([(y[:,42]+.99*V(w,y[:,24:42])-Q(y[:,:18],y[:,18:24],N.zsa(N.zs(y[:,:18]),y[:,18:24]),N.zs(y[:,:18])).mean(1)) for y in x.split(4096)])
nd=torch.distributions.Normal(0,1)
def clipmean(m,s):
    a_,b_=(-1-m)/s,(1-m)/s;f=lambda y:torch.exp(-.5*y*y)/math.sqrt(2*math.pi);return m*(nd.cdf(b_)-nd.cdf(a_))+s*(f(a_)-f(b_))-nd.cdf(a_)+1-nd.cdf(b_)
def slopes(R,kind):
    out=[]
    for i in range(0,len(R),250):
        x=R[i:i+250];s_=x[:,:18];z_=N.zs(s_)
        with torch.no_grad():mu,l=functional_call(A,{**tree(m_),**rest},(s_,z_));sd=l.exp();u=x[:,18:24]
        if 'decoy' in kind:u=(mu+sd*torch.randn(mu.shape,device=dev,generator=GG(100+i))).clamp(-1,1)
        h_=u-(mu if 'raw' in kind else clipmean(mu,sd))
        H=torch.func.vmap(lambda a,s,z:hessian(qa)(a,s[None],z[None]))(mu,s_,z_);ev,U=torch.linalg.eigh(-(H+H.transpose(1,2))/2);H=(U*ev.clamp_min(0)[:,None])@U.transpose(1,2)
        out.append(torch.func.vmap(lambda s,z,v:vjp(lambda y:mean_(y,s[None],z[None])[0],m_)[1](v)[0])(s_,z_,(H@h_[...,None])[...,0]).detach())
    return torch.cat(out)
FR=F_[torch.randperm(len(F_),device=dev,generator=GG(4))][:5000];PR=M[W_-5000:W_];ef,ep=errs(FR),errs(PR);tau2=ef.pow(2).mean().item();grid_=tau2*2.**torch.arange(-24,13,device=dev,dtype=torch.float)
def law(e2):
    L=-.5*e2[:,None]/grid_-.5*grid_.log();pi=torch.full((len(grid_),),1/len(grid_),device=dev)
    for _ in range(300):pi=torch.softmax(L+pi.log(),1).mean(0).clamp_min(1e-12)
    return pi
@torch.no_grad()
def go(xs,e,pi):
    PAST=len(e);off=torch.zeros(G,p,device=dev);Pd=(qs*AGE)[:,None].repeat(1,p);wt=torch.full((G,),1/G,device=dev,dtype=torch.double);W2=wt.clone();wager=0.;top=0.;out=[];lp=pi.log()
    for k in range(PAST):
        x=xs[k];dl=e[k];Px=Pd*x;S=(Px*x).sum(1)[:,None]+grid_;mu=off@x;f_=lambda z:lp-.5*z[:,None]**2/S-.5*S.log();z=dl-mu;L=f_(z);l1=torch.logsumexp(L,1);r=torch.softmax(L,1);A1=(r/S).sum(1);A2=(r/S**2).sum(1)
        l2=torch.logsumexp(f_(-dl-mu),1);wager+=torch.logsumexp(wt.log()+(math.log(2)+l1-torch.logaddexp(l1,l2)).double(),0)
        wt=torch.softmax(wt.log()+l1.double(),0);off=off+Px*(A1*z)[:,None];Pd=Pd-Px**2*(A1-z*z*(A2-A1*A1))[:,None]
        hh=1/(AGE-PAST+k);nw=(1-hh)*wt+hh/G;f=((1-hh)*wt/nw).float()[:,None];wf=wt.float();gm=wf@off;v=(wf@Pd)+(wf@(off-gm).pow(2));nm=f*off+(1-f)*gm;Pd=f*(Pd+(off-nm).pow(2))+(1-f)*(v+(gm-nm).pow(2))+qs[:,None];off=nm;wt=nw/nw.sum()
        if k+1 in(500,2500,PAST):
            wf=wt.float();gm=wf@off;pd=wf@Pd+wf@(off-gm).pow(2);out+=[(torch.einsum('bip,p,bip->bi',JJ,pd,JJ).mean()**.5).item(),(torch.einsum('bip,p->bi',JJ,gm).pow(2).mean()**.5).item()]
    return out,wager.item() if torch.is_tensor(wager) else wager,wt.float()@off
with torch.no_grad():mu,l=functional_call(A,{**tree(m_),**rest},(PR[:,:18],N.zs(PR[:,:18])));past_c=(PR[:,18:24]-clipmean(mu,l.exp())).mean(0);sat=(PR[:,18:24].abs()>=1).float().mean()
print('%s | quiet pay %.3f (+-%.3f) | share of acts clipped %.2f | mean of past acts less held mean act, by joint'%(arm,*P0,sat),np.round(past_c.cpu().numpy(),3),'| square of error past %.2f fresh %.2f'%(ep.pow(2).mean(),ef.pow(2).mean()),flush=True)
keep={}
for kind in('fresh raw','fresh centred','fresh decoy','past raw','past centred','past decoy'):
    R,e=(PR,ep) if 'past' in kind else (FR,ef);o,wa,g_=go(slopes(R,kind),e,law(e.pow(2)));keep[kind]=g_
    print('  %-14s| spread, best guess off by, after 500 / 2,500 / 5,000 rows '%kind+'  '.join('%.4f %.4f'%(o[2*i],o[2*i+1]) for i in range(3))+' | wager %6.1f'%wa,flush=True)
nn=lambda a,b:(torch.einsum('bip,p->bi',JJ,a)*torch.einsum('bip,p->bi',JJ,b)).mean().item()
c_=lambda a,b:nn(a,b)/(nn(a,a)*nn(b,b))**.5
ks=list(keep);print('  cosine of the best guesses in acts, fresh centred with:',' '.join('%s %.2f'%(k,c_(keep['fresh centred'],keep[k])) for k in ks),flush=True)
for kind in('fresh centred','past centred'):
    o=[]
    for f in(-.3,-.1,.1,.3,1.):q_=pay(m_+f*keep[kind]);o.append('%+.1f: %+.3f'%(f,q_[0]-P0[0]))
    print('  pay change (+-%.2f) at a multiple of the best guess, %s | '%(P0[1]*1.4,kind)+'  '.join(o),flush=True)

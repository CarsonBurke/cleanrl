# Do rows aimed by worth.py's formula teach the critic a better next climb than round ones of the same foretold cost? From the held weights: 51,200 rows (1,024 bodies x 50 turns after 150 of settling by the same acts), added to the life's last 50,000; critic taught (3,000 updates); 300 small climbing steps on own places; real pay with the usual spread.
# none = no new rows, same teaching. round = the act law. aimed = along the best direction of A against H at each place. cheap = along the least bent direction. For aimed and cheap one normal number a turn, scaled so d'Hd matches the round spread's tr(H S). Bend floored at .3 of its median. gathering = pay while the rows were made (the real cost).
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

sd0={**rest}
def pol(v,s):
    z=N.zs(s);l=functional_call(A,{**tree(first),**rest},(s,z))[1];return mean_(v,s,z),l,z
def path(v,seed):
    x=fresh(1024,50_000);S_=[];q_=[];r=GG(seed)
    for t in range(550):
        s=see(x)
        with torch.no_grad():m,l,z=pol(v,s);a=(m+l.exp()*torch.randn(m.shape,device=dev,generator=r)).clamp(-1,1)
        if t>=150 and t%4==0:S_.append(s)
        x,p_=step(x,a.cpu().numpy().astype('f8'))
        if t>=150:q_.append(p_)
    return torch.stack(S_),np.array(q_).mean(0)
@torch.no_grad()
def val(v,S_,seed):                                             # Q(s, act of v) and Q(s, act of the held weights), same luck, mean over 4 acts; per body
    qn,qo=0,0;s=S_.reshape(-1,18);out=[]
    for i in range(0,len(s),25600):
        y=s[i:i+25600];m,l,z=pol(v,y);m0,_,_=pol(first,y);a_=b_=0
        for k in range(4):
            e=l.exp()*torch.randn(m.shape,device=dev,generator=GG(seed+k+i));u=(m+e).clamp(-1,1);u0=(m0+e).clamp(-1,1);a_=a_+Q(y,u,N.zsa(z,u),z).mean(1)/4;b_=b_+Q(y,u0,N.zsa(z,u0),z).mean(1)/4
        out.append(torch.stack([a_-b_,b_],1))
    o=torch.cat(out).view(len(S_),1024,2).mean(0);return o[:,0].cpu().numpy(),o[:,1].cpu().numpy()
P_={**tree(m_),**rest}
def phi(g,s,a,z,zsa):
    from cleanrl.td7.encoderdoubt.td7_encoder_tape_v1 import avg_l1_norm as nrm
    n_=len(s);h=nrm(torch.nn.functional.linear(torch.cat([s,a],1),g['q0.weight'],g['q0.bias']).view(n_,2,256)).transpose(0,1)
    lin=lambda k,h:functional_call(getattr(Q,k),{x[len(k)+1:]:v for x,v in g.items() if x.startswith(k+'.')},(h,))
    h=torch.nn.functional.elu(lin('q1',torch.cat([h,torch.cat([zsa,z],1).expand(2,n_,-1)],2)));h=torch.nn.functional.elu(lin('q2',h));return torch.cat([h[0],h[1],torch.ones(n_,1,device=dev)],1)
@torch.no_grad()
def fbar(g,s,seed,k=16):
    z=N.zs(s);m,l=functional_call(A,P_,(s,z));G_=GG(seed);return sum(phi(g,s,(a:=(m+l.exp()*torch.randn(m.shape,device=dev,generator=G_)).clamp(-1,1)),z,N.zsa(z,a)) for _ in range(k))/k

g0={k:v_.detach().clone() for k,v_ in Q.named_parameters()};h0=None
with torch.no_grad():
    XX=torch.zeros(513,513,device=dev,dtype=torch.double);dg=0;v2=0
    for i in range(0,len(X),5000):
        x=X[i:i+5000];s_,u_=x[:,:18],x[:,18:24];z_=N.zs(s_);F=(phi(g0,s_,u_,z_,N.zsa(z_,u_))-fbar(g0,s_,i)).double();XX+=F.T@F
        v2+=(x[:,42]+.99*V(w,x[:,24:42])-Q(s_,u_,N.zsa(z_,u_),z_).mean(1)).pow(2).sum().item()/len(X)
    P=v2*torch.linalg.inv(XX+torch.diag(XX.diagonal()/len(X)+1e-9))
def teach(v):
    with torch.no_grad():
        s,u,s2=X[:,:18],X[:,18:24],X[:,24:42];z,z2,za,m2,l2=[torch.cat(o) for o in zip(*[(lambda zz,z3,pp:(zz,z3,N.zsa(zz,u[c:c+20000]),pp[0],pp[1].exp()))(N.zs(s[c:c+20000]),N.zs(s2[c:c+20000]),pol(v,s2[c:c+20000])) for c in range(0,len(s),20000)])]
    for q_ in ps:q_.requires_grad_(True)
    for it in range(3000):
        for h in opt.param_groups:h['lr']=3e-4 if it<2000 else 1e-4
        i=torch.randint(0,len(X),(1024,),device=dev,generator=rng)
        with torch.no_grad():a2=(m2[i]+l2[i]*torch.randn_like(m2[i])).clamp(-1,1);y=X[i,42:43]+.99*T_(s2[i],a2,N.zsa(z2[i],a2),z2[i]).mean(1,keepdim=True)
        loss=(y-Q(s[i],u[i],za[i],z[i])).pow(2).mean();opt.zero_grad();loss.backward();opt.step()
        with torch.no_grad():torch._foreach_lerp_(list(T_.parameters()),ps,.005)
    for q_ in ps:q_.requires_grad_(False)
def drive_(v,x,T,r,keep):
    K_=[]
    for t in range(T):
        s=see(x)
        with torch.no_grad():m,l,z=pol(v,s);a=(m+l.exp()*torch.randn(m.shape,device=dev,generator=r)).clamp(-1,1)
        x,q_=step(x,a.cpu().numpy().astype('f8'))
        if keep:K_.append(torch.cat([s,a,see(x),torch.tensor(q_,dtype=torch.float32,device=dev)[:,None]],1))
    return x,K_
q0=copy.deepcopy(Q.state_dict());t0_=copy.deepcopy(T_.state_dict())
S0_,p0=path(m_,1);se=lambda x:x.std()/32
print('at %d,000 turns | held weights pay %.2f (+-%.2f)'%(at,p0.mean(),se(p0)),flush=True)

ix=torch.arange(0,len(X),25,device=dev);S_=X[ix,:18];Z_=N.zs(S_);FL=.3
fa=lambda a,s,z:phi(g0,s[None],a[None],z[None],N.zsa(z[None],a[None]))[0]
def bendof(mu,S_,Z_):
    H=torch.cat([torch.func.vmap(lambda a,s,z:hessian(qa0)(a,s[None],z[None]))(mu[i:i+256],S_[i:i+256],Z_[i:i+256]) for i in range(0,len(S_),256)]).detach();return torch.linalg.eigh(-(H+H.transpose(1,2)).double()/2)
def slopes(mu,S_,Z_):return torch.cat([torch.func.vmap(torch.func.jacfwd(fa))(mu[i:i+256],S_[i:i+256],Z_[i:i+256]).transpose(1,2) for i in range(0,len(S_),256)]).detach().double()
Q0=copy.deepcopy(Q)
def qa0(a,s,z):return Q0(s,a[None],N.zsa(z,a[None]),z).mean()
mu=pol(m_,S_)[0].detach().clamp(-1,1);ev,U=bendof(mu,S_,Z_);md=ev.clamp_min(0).median();e_=ev.clamp_min(FL*md);G=slopes(mu,S_,Z_);M=torch.einsum('bip,bij,bjq->pq',G,(U/e_[:,None])@U.transpose(1,2),G)/len(G);PMP=P@M@P
def gather(kind,seed):
    x=fresh(1024,seed);r=GG(seed);K_=[];pay_=[]
    for t in range(200):
        s=see(x);m,l,z=pol(m_,s);m=m.detach();sd=l.detach().exp()
        if kind=='round':d=sd*torch.randn(m.shape,device=dev,generator=r)
        else:
            mc=m.clamp(-1,1);ev,U=bendof(mc,s,z);e_=ev.clamp_min(FL*md);R=(U/e_.sqrt()[:,None])@U.transpose(1,2);H=(U*e_[:,None])@U.transpose(1,2)
            if kind=='aimed':G=slopes(mc,s,z);v=(R@torch.linalg.eigh(R@torch.einsum('bip,pq,bjq->bij',G,PMP,G)@R)[1][:,:,-1:])[...,0]
            else:v=U[:,:,0]
            c=((H.diagonal(dim1=1,dim2=2)*sd.double()**2).sum(1)/torch.einsum('bi,bij,bj->b',v,H,v)).sqrt();d=(v*c[:,None]).float()*torch.randn(1024,1,device=dev,generator=r)
        a=(m+d).clamp(-1,1);x,q_=step(x,a.cpu().numpy().astype('f8'))
        if t>=150:K_.append(torch.cat([s,a,see(x),torch.tensor(q_,dtype=torch.float32,device=dev)[:,None]],1));pay_.append(q_)
    return torch.cat([torch.cat(K_),torch.ones(51200,1,device=dev)],1),np.mean(pay_),K_
X0=X;q0=copy.deepcopy(Q.state_dict());t0_=copy.deepcopy(T_.state_dict());sd9=int(sys.argv[7])
for kind in('none','round','aimed','cheap'):
    if kind=='none':X=X0;pg=float('nan');sz=0.
    else:
        rows,pg,_=gather(kind,300_000+5000*sd9);X=torch.cat([X0,rows]);sz=(rows[:,18:24]-pol(m_,rows[:,:18])[0].detach().clamp(-1,1)).pow(2).mean().sqrt().item()
    Q.load_state_dict(q0);T_.load_state_dict(t0_);opt=torch.optim.Adam(ps,3e-4,fused=True);rng=torch.Generator(dev).manual_seed(1000+sd9);teach(m_)
    RG=GG(9+sd9);v=m_.clone();am=torch.zeros(p,device=dev);av=torch.zeros(p,device=dev);x=drive_(v,fresh(1024,70_000+sd9*2000),150,GG(5+sd9),False)[0];o=[]
    for k1 in range(1,301):
        y=see(x);m,l,z=pol(v,y);sd=l.detach().exp();e=torch.randn(m.shape,device=dev,generator=RG)*sd
        def up(q_):a_=(mean_(q_,y,z)+e).clamp(-1,1);return -Q(y,a_,N.zsa(z,a_),z).mean()
        x,_=step(x,(m.detach()+torch.randn(m.shape,device=dev,generator=RG)*sd).clamp(-1,1).cpu().numpy().astype('f8'));g_=torch.func.grad(up)(v).detach()
        with torch.no_grad():am=.9*am+.1*g_;av=.999*av+.001*g_*g_;v=v-3e-5*(am/(1-.9**k1))/((av/(1-.999**k1)).sqrt()+1e-8)
        if k1 in(100,300):o.append(path(v,1)[1]-p0.mean())
    print('  %-5s luck %d | gathering pay %.2f, acts off the mean %.3f rms | gain after 100 steps %+.2f, 300 steps %+.2f (+-%.2f) | fallen %.3f'%(kind,sd9,pg,sz,o[0].mean(),o[1].mean(),se(o[1]),(o[1]+p0.mean()<.5*np.median(p0)).mean()),flush=True)

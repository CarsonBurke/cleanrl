# Does the one-life learner need act noise, or do its moving weights tell it enough? It goes on from its saved state (state.py, whose rows were all lived with act spread about .11). Arms: 'noise' as before; 'still' acts are the mean, in the life, in the landings and in the climb. Same rows, critic, Adam steps. Settled pay of the weights printed both without noise and with it, for both arms. The fleet only measures.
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
w={k:v.detach().clone() for k,v in A.named_parameters()};b=w;refit(w,1);x=stretch(w,99);X=torch.cat([X[1000:],x]);S0=x[:,:18]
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
def more(v,seed):
    global X
    x=drive_(v,fresh(1024,seed),150,GG(seed),False)[0];K_=drive_(v,x,50,GG(seed+1),True)[1];X=torch.cat([X,torch.cat([torch.stack(K_)[:,:NB].reshape(-1,43),torch.ones(NB*50,1,device=dev)],1)])
def teach(v):
    with torch.no_grad():
        s,u,s2=X[:,:18],X[:,18:24],X[:,24:42];z,z2,za,m2,l2=[torch.cat(o) for o in zip(*[(lambda zz,z3,pp:(zz,z3,N.zsa(zz,u[c:c+20000]),pp[0],pp[1].exp()))(N.zs(s[c:c+20000]),N.zs(s2[c:c+20000]),pol(v,s2[c:c+20000])) for c in range(0,len(s),20000)])]
    for q_ in ps:q_.requires_grad_(True)
    for it in range(UP):
        for h in opt.param_groups:h['lr']=3e-4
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
UP,ST=int(sys.argv[7]),int(sys.argv[8]);LIFE=np.memmap(P+'life.f32',dtype='f4',mode='r').reshape(-1,44)
opt=torch.optim.Adam(ps,3e-4,fused=True);RG=GG(9);v=m_.clone();am=torch.zeros(p,device=dev);av=torch.zeros(p,device=dev);k1=0;pl=[];LR_=torch.Generator(dev).manual_seed(5)
rec=lambda a,b:LIFE[(at+a)*1000:(at+b)*1000,42].mean()

def paid(v,seed):
    x=fresh(1024,600_000+seed*1024);r=GG(700+seed);S_=[];q_=[]
    for t in range(550):
        s=see(x)
        with torch.no_grad():m,l,z=pol(v,s);a=(m+l.exp()*torch.randn(m.shape,device=dev,generator=r)).clamp(-1,1)
        if t>=150 and t%40==0:S_.append(s)
        x,p_=step(x,a.cpu().numpy().astype('f8'))
        if t>=150:q_.append(p_)
    return torch.cat(S_),np.array(q_).mean(0)
@torch.no_grad()
def claim(v1,v0,s):
    o=[]
    for i in range(0,len(s),5000):
        y=s[i:i+5000];m1,l,z=pol(v1,y);m0,_,_=pol(v0,y)
        for k in range(8):
            e=l.exp()*torch.randn(m1.shape,device=dev,generator=GG(31*k+i));f=lambda m:(lambda u:Q(y,u,N.zsa(z,u),z).mean(1))((m+e).clamp(-1,1));o.append((f(m1)-f(m0)))
    return .01*torch.cat(o).mean().item()



st=torch.load('/var/tmp/oab/leak/st_%d.pt'%at,map_location=dev);v0=st['v'];Q.load_state_dict(st['Q']);T_.load_state_dict(st['Q']);X=st['X'];KIND=sys.argv[10];ARM='plain';SPR=[KIND=='noise'];UP,ST=int(sys.argv[7]),int(sys.argv[8]);NR=int(sys.argv[9])
from torch.func import grad
base=lambda u,s,z:functional_call(A,{**tree(u),**rest},(s,z));zd=N.zs(X[:2,:18]).shape[1];torch.manual_seed(1)
sh_=[(256,18+zd),(256,),(256,256),(256,),(6,256),(6,)];W0=[torch.nn.init.orthogonal_(torch.empty(a,device=dev),2**.5) if len(a)==2 and a[0]!=6 else torch.zeros(a,device=dev) for a in sh_];nr=[a.numel() for a in W0]
def res(w_,s,z):
    a=[t.view(k) for t,k in zip(w_.split(nr),sh_)];h=torch.relu(torch.cat([s,z],1)@a[0].T+a[1]);h=torch.relu(h@a[2].T+a[3]);return h@a[4].T+a[5]
def parts(q_,s,z):
    m=base(q_[:p],s,z)[0]
    if ARM=='plain':return m
    r_=res(q_[p:],s,z);return m+r_ if ARM=='after' else torch.tanh(torch.atanh(m.clamp(-1+1e-6,1-1e-6))+r_)
def pol(q_,s):
    z=N.zs(s);l=functional_call(A,{**tree(first),**rest},(s,z))[1];l=l if SPR[0] else torch.full_like(l,-30.);return parts(q_,s,z).clamp(-1,1),l,z
V=v0.clone() if ARM=='plain' else torch.cat([v0]+[a.flatten() for a in W0])
@torch.no_grad()
def ev(tag):
    o=[];was=SPR[0]
    for q_ in(False,True):SPR[0]=q_;a=np.concatenate([paid(V,960+i)[1] for i in range(2)]);o+=[a.mean(),a.std()/len(a)**.5]
    SPR[0]=was;S=X[-1000:,:18];m=pol(V,S)[0];print('  %s | settled pay without noise %.3f (+-%.3f), with it %.3f (+-%.3f) | acts moved %.3f a joint | lived, last ten %.2f'%(tag,*o,(m-base(v0,S,N.zs(S))[0]).pow(2).mean().sqrt(),np.mean(pl[-10:]) if pl else float('nan')),flush=True)
pl=[]
print('at %d,000 | %s'%(at,KIND));ev('start   ')
opt=torch.optim.Adam(ps,3e-4,fused=True);RG=GG(9);LR_=torch.Generator(dev).manual_seed(6);am=torch.zeros_like(V);av=torch.zeros_like(V);k1=0
for rd in range(1,NR+1):
    if rd>1:
        x,K_=drive_(V,fresh(1,450_000+rd),1000,LR_,True);rows=torch.cat([torch.cat(K_),torch.ones(1000,1,device=dev)],1);pl.append(rows[:,42].mean().item());X=torch.cat([X,rows]);teach(V)
    for _ in range(ST):
        k1+=1;y=X[torch.randint(0,len(X),(1024,),device=dev,generator=RG),:18]
        with torch.no_grad():m,l,z=pol(V,y);e=torch.randn(m.shape,device=dev,generator=RG)*l.exp()
        qa=grad(lambda a_:Q(y,a_,N.zsa(z,a_),z).mean(1).sum())((m+e).clamp(-1,1)).detach()
        def up(q_):
            u=parts(q_,y,z);g=qa if ARM!='after' else qa*~(((u.detach()>=1)&(qa>0))|((u.detach()<=-1)&(qa<0)));return -(u*g).sum(1).mean()
        g_=grad(up)(V).detach()
        with torch.no_grad():am=.9*am+.1*g_;av=.999*av+.001*g_*g_;V=V-3e-5*(am/(1-.9**k1))/((av/(1-.999**k1)).sqrt()+1e-8)
    if rd in(1,11,21,31,41,51,61):ev('move %3d'%rd)
print('lived %.2f'%np.mean(pl));torch.save(dict(V=V,X=X,Q=Q.state_dict()),'/var/tmp/oab/leak/nonoise_%d_%s.pt'%(at,KIND))

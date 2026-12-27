# One error, one write. The actor's slope of E_pi q is the critic's own slope averaged over the act law PLUS (score of the act taken) x e, e = r + .99 v(landing) - q(place, act) on a row the critic has not read:
# together they have the mean of the true one-turn slope (of r + .99 v), whatever the critic's error about acts (Astra; checked by hand). Place = where the body is, each turn once; Adam 3e-4 for both parts; act spread fixed at the start's.
# slope = the critic's part alone (8 draws of the act law). one = slope + score x e. path = one, with the critic's part averaged over 256 of this life's last 1,000 places. Replay teaches the critic as in early.py but its landing act is drawn from the act law.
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
P0=pay(m_)
nd=torch.distributions.Normal(0,1)
def clipmean(m,s):
    a_,b_=(-1-m)/s,(1-m)/s;f=lambda y:torch.exp(-.5*y*y)/math.sqrt(2*math.pi);return m*(nd.cdf(b_)-nd.cdf(a_))+s*(f(a_)-f(b_))-nd.cdf(a_)+1-nd.cdf(b_)

mode=sys.argv[6];TT=50_000;M=torch.cat([X,torch.zeros(TT,44,device=dev)]);n=W_
e0=torch.cat(d);tau2=e0.pow(2).mean().item();grid_=tau2*2.**torch.arange(-24,13,device=dev,dtype=torch.float)
L=-.5*e0[:,None]**2/grid_-.5*grid_.log();pi=torch.full((len(grid_),),1/len(grid_),device=dev)
for _ in range(300):pi=torch.softmax(L+pi.log(),1).mean(0).clamp_min(1e-12)
cnt=pi*W_
JJ=torch.func.vmap(torch.func.jacrev(lambda v,s,z:mean_(v,s[None],z[None])[0]),(None,0,0))(m_,SB[::20],zB[::20]).detach()
qs=torch.cat([torch.zeros(1,device=dev),(1/3)/(AGE*torch.einsum('bip,bip->bi',JJ,JJ).mean().item())*2.**torch.arange(-21,1,device=dev,dtype=torch.float)]);G=len(qs)
off=torch.zeros(G,p,device=dev);Pd=(qs*AGE)[:,None].repeat(1,p);wt=torch.full((G,),1/G,device=dev,dtype=torch.double);wager=torch.zeros((),device=dev,dtype=torch.double)
def read(x,dl,hh,learn=True):
    global off,Pd,wt,cnt,wager
    lp=(cnt/cnt.sum()).log();Px=Pd*x;S=(Px*x).sum(1)[:,None]+grid_;mu=off@x;f_=lambda z:lp-.5*z[:,None]**2/S-.5*S.log();z=dl-mu;L=f_(z);l1=torch.logsumexp(L,1);r=torch.softmax(L,1);A1=(r/S).sum(1);A2=(r/S**2).sum(1)
    l2=torch.logsumexp(f_(-dl-mu),1);sg=(math.log(2)+l1-torch.logaddexp(l1,l2)).double();wager+=torch.logsumexp(wt.log()+sg,0) if learn else 0
    wt=torch.softmax(wt.log()+sg,0);cnt=cnt+(wt.float()@r if learn else 0);off=off+(Px*(A1*z)[:,None] if learn else 0);Pd=Pd-Px**2*(A1-z*z*(A2-A1*A1))[:,None]
    nw=(1-hh)*wt+hh/G;f=((1-hh)*wt/nw).float()[:,None];wf=wt.float();gm=wf@off;v=(wf@Pd)+(wf@(off-gm).pow(2));nm=f*off+(1-f)*gm;Pd=f*(Pd+(off-nm).pow(2))+(1-f)*(v+(gm-nm).pow(2))+qs[:,None];off=nm;wt=nw/nw.sum()
def held():
    wf=wt.float();gm=wf@off;return (torch.einsum('bip,p,bip->bi',JJ,wf@Pd+wf@(off-gm).pow(2),JJ).mean()**.5).item()
with torch.no_grad():b0=held()
for h_ in opt.param_groups:h_['lr']=3e-4
o=one.reset(seed=6000+sd_)[0];pay_=[];log=[];log2=[];am=torch.zeros(p,device=dev);av=torch.zeros(p,device=dev);eye=torch.eye(6,device=dev)
print('%s %s luck %d | quiet pay before %.3f (+-%.3f)'%(arm,mode,sd_,*P0),flush=True)
for t in range(TT):
    c_=sense(o[None],circ);x=torch.tensor(c_,device=dev);z=N.zs(x)
    mu,back=vjp(lambda v:mean_(v,x,z)[0],m_);J=torch.func.vmap(lambda e:back(e)[0])(eye)
    with torch.no_grad():
        if mode not in('rule','one'):sd=functional_call(A,{**tree(first),**rest},(x,z))[1][0].exp();raw=mu+sd*torch.randn(6,device=dev,generator=rng);cen=clipmean(mu,sd)
        else:
            g=int(torch.multinomial(wt,1,generator=rng));raw=mu+J@((off[g] if mode=='rule' else 0)+Pd[g].sqrt()*torch.randn(p,device=dev,generator=rng))
            cen=wt.float()@clipmean(mu+(off@J.T if mode=='rule' else 0),(Pd@(J.T**2)).sqrt().clamp_min(1e-9))
        a=raw.clamp(-1,1)
    o,r_,*_=one.step(a.cpu().numpy());pay_.append(r_);s2=sense(o[None],circ);M[n]=torch.tensor(np.concatenate([c_[0],a.cpu().numpy(),s2[0],[r_,1.]]).astype('f4'),device=dev);n+=1
    with torch.no_grad():
        y2=torch.tensor(s2,device=dev).expand(32,-1);z2=N.zs(y2);m2,l2=functional_call(A,{**tree(m_),**rest},(y2,z2));an=(m2+l2.exp()*torch.randn_like(m2)).clamp(-1,1)
        e=r_+.99*Q(y2,an,N.zsa(z2,an),z2).mean()-Q(x,a[None],N.zsa(z,a[None]),z).mean();sc=(raw-mu)/sd**2*e
    if mode=='path':s_=M[torch.randint(max(n-1000,W_),n,(256,),device=dev,generator=rng),:18]
    else:s_=x.expand(8,-1)
    z_=N.zs(s_);ex=torch.randn(len(s_),6,device=dev)*functional_call(A,{**tree(first),**rest},(s_,z_))[1].detach().exp()
    def up(v):a_=(mean_(v,s_,z_)+ex).clamp(-1,1);return -Q(s_,a_,N.zsa(z_,a_),z_).mean()
    g_=torch.func.grad(up)(m_).detach();gs=sc@J.detach();log2.append(torch.stack([g_.pow(2).sum(),gs.pow(2).sum(),e*e,e]))
    if mode!='slope':g_=g_-gs
    with torch.no_grad():k1=t+1;am=.9*am+.1*g_;av=.999*av+.001*g_*g_;m_=m_-3e-4*(am/(1-.9**k1))/((av/(1-.999**k1)).sqrt()+1e-8)
    if t%1000==999:o=one.reset(seed=6001+sd_+t//1000)[0]
    b_=M[torch.randint(n-W_,n,(256,),device=dev,generator=rng)];s_,u_,s2_=b_[:,:18],b_[:,18:24],b_[:,24:42]
    with torch.no_grad():
        z_,z2_=N.zs(s_),N.zs(s2_);m9,l9=functional_call(A,{**tree(m_),**rest},(s2_,z2_));a2=(m9+l9.exp()*torch.randn_like(m9)).clamp(-1,1);y=b_[:,42:43]+.99*T_(s2_,a2,N.zsa(z2_,a2),z2_).mean(1,keepdim=True);za=N.zsa(z_,u_)
    for q_ in ps:q_.requires_grad_(True)
    loss=(y-Q(s_,u_,za,z_)).pow(2).mean();opt.zero_grad();loss.backward();opt.step()
    for q_ in ps:q_.requires_grad_(False)
    with torch.no_grad():torch._foreach_lerp_(tp,ps,.005)
    log.append((raw-mu).pow(2).mean())
    if t%2500==2499 or t in(100,500):
        L2=torch.stack(log2[-1000:]).mean(0);print('  turn %5d | lived pay %.2f | acts moved %.3f | size of the critic part %.2f, of the surprise part %.2f, surprise rms %.3f mean %+.3f | quiet pay %.3f'%(t+1,np.mean(pay_[-2500:]),(mean_(m_,SB,zB)-a0).pow(2).mean().sqrt(),L2[0]**.5,L2[1]**.5,L2[2]**.5,L2[3],pay(m_)[0]),flush=True)
print('mean lived %.2f'%np.mean(pay_))
torch.save(tree(m_),'/var/tmp/oab/leak/oneerr_%d_%s_%d.pt'%(at,mode,sd_))

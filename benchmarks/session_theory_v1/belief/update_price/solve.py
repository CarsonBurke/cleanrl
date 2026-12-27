# A critic with no dice: the last layer solved, not replayed. Features phi(s,a) = the refit critic's last hidden layers (2 x 256, and 1); f(s) = their mean over 16 acts of the held weights, x = phi - f. Q = f'l + x'w.
# solve: normal equations of the held weights' Bellman equation over the life's last 50,000 rows, each once, sum h(h - .99 (f(landing),0))' for h=(f,x); prior centred on the net's own last layer, worth one row. tied: the same with l = w.
# net: the critic as replay left it. net+3000: 3,000 more replay updates on the same rows.
# gain = 2 E[truth c] - E[c^2], c = the critic's claim about the act taken, on fresh rows (1,024 bodies x 100 turns): how much of the square of the true act part it explains, in pay^2; landing valued by the net, then by the solved critic. share as before.
# Then the true test: the mean act climbs each critic by Adam 3e-4, 256 rows a step, critics frozen; quiet pay.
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

P_={**tree(m_),**rest}
def phi(g,s,a,z,zsa):
    from cleanrl.td7.encoderdoubt.td7_encoder_tape_v1 import avg_l1_norm as nrm
    n_=len(s);h=nrm(torch.nn.functional.linear(torch.cat([s,a],1),g['q0.weight'],g['q0.bias']).view(n_,2,256)).transpose(0,1)
    lin=lambda k,h:functional_call(getattr(Q,k),{x[len(k)+1:]:v for x,v in g.items() if x.startswith(k+'.')},(h,))
    h=torch.nn.functional.elu(lin('q1',torch.cat([h,torch.cat([zsa,z],1).expand(2,n_,-1)],2)));h=torch.nn.functional.elu(lin('q2',h));return torch.cat([h[0],h[1],torch.ones(n_,1,device=dev)],1)
def head(g):                                                   # last layer as one row of weights on phi
    z0=torch.zeros(1,1,256,device=dev).expand(2,1,256);lin=lambda h:functional_call(Q.q3,{x[3:]:v for x,v in g.items() if x.startswith('q3.')},(h,)).view(2)
    b=lin(torch.zeros(2,1,256,device=dev));W=torch.stack([lin(torch.eye(256,device=dev)[i].view(1,1,256).expand(2,1,256))-b for i in range(256)],1);return torch.cat([W[0]/2,W[1]/2,b.mean().view(1)])
@torch.no_grad()
def fbar(g,s,seed,k=16):
    z=N.zs(s);m,l=functional_call(A,P_,(s,z));G_=GG(seed);return sum(phi(g,s,(a:=(m+l.exp()*torch.randn(m.shape,device=dev,generator=G_)).clamp(-1,1)),z,N.zsa(z,a)) for _ in range(k))/k
snap=lambda:{k:v.detach().clone() for k,v in Q.named_parameters()}
g0=snap();h0=head(g0)
with torch.no_grad():
    t_=X[:64];z_=N.zs(t_[:,:18]);za=N.zsa(z_,t_[:,18:24]);print('at %d,000 turns | last layer read back, largest gap %.1e'%(at,(phi(g0,t_[:,:18],t_[:,18:24],z_,za)@h0-Q(t_[:,:18],t_[:,18:24],za,z_).mean(1)).abs().max()))
    Hh,Hn,Rr=[],[],[]
    for i in range(0,len(X),5000):
        x=X[i:i+5000];s_,u_=x[:,:18],x[:,18:24];z_=N.zs(s_);f=fbar(g0,s_,i);Hh.append(torch.cat([f,phi(g0,s_,u_,z_,N.zsa(z_,u_))-f],1));Hn.append(fbar(g0,x[:,24:42],i+1));Rr.append(x[:,42])
    Hh,Hn,Rr=torch.cat(Hh).double(),torch.cat(Hn).double(),torch.cat(Rr).double();p1=513
    def fit(ix,tied=False):
        h=Hh[ix];n2=Hn[ix];th0=torch.cat([h0,h0]).double()
        if tied:h=h[:,:p1]+h[:,p1:];th0=h0.double();nx=n2
        else:nx=torch.cat([n2,torch.zeros_like(n2)],1)
        M_=h.T@(h-.99*nx)+torch.diag(h.pow(2).mean(0)+1e-12);e=Rr[ix]-(h-.99*nx)@th0;th=th0+torch.linalg.solve(M_,h.T@e);return (torch.cat([th,th]) if tied else th).float()
    al_=torch.arange(len(X),device=dev);blk=(al_//1000)%2;SV=fit(al_);TI=fit(al_,True);H1,H2=fit(al_[blk==0]),fit(al_[blk==1])
ps=list(Q.parameters())
for q_ in ps:q_.requires_grad_(True)
for t in range(3000):
    b_=X[torch.randint(0,len(X),(256,),device=dev,generator=rng)];s1,a1,s2_=b_[:,:18],b_[:,18:24],b_[:,24:42]
    with torch.no_grad():z1,z2_=N.zs(s1),N.zs(s2_);m3,l3=functional_call(A,P_,(s2_,z2_));a2=(m3+l3.exp()*torch.randn(m3.shape,device=dev,generator=rng)).clamp(-1,1);y=b_[:,42:43]+.99*T_(s2_,a2,N.zsa(z2_,a2),z2_).mean(1,keepdim=True)
    loss=(y-Q(s1,a1,N.zsa(z1,a1),z1)).pow(2).mean();opt.zero_grad();loss.backward();opt.step()
    with torch.no_grad():torch._foreach_lerp_(list(T_.parameters()),ps,.005)
for q_ in ps:q_.requires_grad_(False)
g1=snap();net=torch.cat([h0,h0]);n1=head(g1);CR={'net':(g0,net),'net+3000':(g1,torch.cat([n1,n1])),'solve':(g0,SV),'tied':(g0,TI),'half 1':(g0,H1),'half 2':(g0,H2)}
R=torch.stack(drive(m_,None,drive(m_,None,fresh(1024,50_000),150,GG(20))[0],100,GG(30),True)[2])
with torch.no_grad():
    F0,F1,FY=[],[],[]
    for t in range(100):
        x=R[t];s_,u_=x[:,:18],x[:,18:24];z_=N.zs(s_);za=N.zsa(z_,u_);f=fbar(g0,s_,7000+t);F0.append(torch.cat([f,phi(g0,s_,u_,z_,za)-f],1));f=fbar(g1,s_,7000+t);F1.append(torch.cat([f,phi(g1,s_,u_,z_,za)-f],1));FY.append(fbar(g0,x[:,24:42],8000+t))
    F0,F1,FY=torch.stack(F0),torch.stack(F1),torch.stack(FY);r_=R[...,42];C={}
    for k,(g,th) in CR.items():C[k]=((F1 if g is g1 else F0)[...,p1:]@th[p1:])
    for k in CR:
        o=[]
        for v in('net','solve'):
            th=CR[v][1];Y=r_+.99*FY@th[:p1]-F0[...,:p1]@th[:p1];Y=Y-C[v]+C[v]        # baseline: that critic's level
            base=Y-C[v];wt_=1/base.pow(2).mean();c=C[k];gn=(2*(base+C[v])*c-c*c).mean(0);o+=[gn.mean().item(),gn.std().item()/32,((base+C[v])*c).mean().item()/c.pow(2).mean().item()]
        print('  %-9s claim size %.3f | gain, landing by net %+.3f (+-%.3f) share %.2f | by solve %+.3f (+-%.3f) share %.2f'%(k,C[k].pow(2).mean()**.5,*o),flush=True)
    print('  two halves of the rows, solved apart: mean square gap / mean square claim %.2f; net against solve %.2f; net against 3,000 more updates %.2f'%((C['half 1']-C['half 2']).pow(2).mean()/C['solve'].pow(2).mean(),(C['net']-C['solve']).pow(2).mean()/C['solve'].pow(2).mean(),(C['net']-C['net+3000']).pow(2).mean()/C['net'].pow(2).mean()),flush=True)
P0=pay(m_);print('  quiet pay at start %.2f (+-%.2f)'%P0)
for k in('net','net+3000','solve','tied'):
    g,th=CR[k];am=torch.zeros(p,device=dev);av=torch.zeros(p,device=dev);v=m_.clone();RG=GG(9);o=[]
    for k1 in range(1,301):
        b_=X[torch.randint(0,len(X),(256,),device=dev,generator=RG)];s_=b_[:,:18];z_=N.zs(s_)
        def up(q_):a_=mean_(q_,s_,z_).clamp(-1,1);return -(phi(g,s_,a_,z_,N.zsa(z_,a_))@th[p1:]).mean()
        gg_=torch.func.grad(up)(v)
        with torch.no_grad():am=.9*am+.1*gg_;av=.999*av+.001*gg_*gg_;v=v-3e-4*(am/(1-.9**k1))/((av/(1-.999**k1)).sqrt()+1e-8)
        if k1 in(3,10,30,100,300):o.append('%d: %.2f'%(k1,pay(v)[0]))
    print('  climb %-9s quiet pay after steps '%k+'  '.join(o),flush=True)

# Astra's objection to edge.py: a shift outward before the act noise and the clip also silences the noise, so it could pay though the ideal act were .97. The same shift with the usual act noise and with none (mean acts, baseline likewise), and the noise removed by itself. 'to the limit' sets acts with |mean| > .95 to exactly the limit. Measurement only.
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


st=torch.load('/var/tmp/oab/leak/st_%d.pt'%at,map_location=dev);v=st['v'];Q.load_state_dict(st['Q']);X=st['X'];ARM=sys.argv[10].split(',')
from torch.func import grad,hessian,vmap
def qa_(s,z,m,l):
    g=0
    for k in range(4):
        e=l.exp()*torch.randn(m.shape,device=dev,generator=GG(k));g=g+grad(lambda a_:Q(s,a_.clamp(-1,1),N.zsa(z,a_.clamp(-1,1)),z).mean(1).sum())(m+e).detach()/4
    return g
def run(fn,h,seed,keep=False):
    x=fresh(1024,600_000+seed*1024);r=GG(700+seed);q_=[];S_=[];ch=[];sat=[]
    for t in range(550):
        s=see(x)
        with torch.no_grad():m,l,z=pol(v,s)
        e=l.exp()*torch.randn(m.shape,device=dev,generator=r);b_=(m+e).clamp(-1,1);a=(fn(s,z,m,l,h)+e).clamp(-1,1) if fn else b_
        if t>=150 and t%10==0:S_.append(s);ch.append((a-b_).pow(2).mean().item());sat.append((m.abs()>.95).float().mean().item())
        x,p_=step(x,a.cpu().numpy().astype('f8'))
        if t>=150:q_.append(p_)
    return np.array(q_).mean(0),torch.cat(S_),np.mean(ch)**.5,np.mean(sat)
P0=[run(None,0,960+i) for i in range(2)];OWN=P0[0][1];p0=np.concatenate([a[0] for a in P0])
print('at %d,000 after its moves | pay %.3f | acts with |mean| above .95: %.2f'%(at,p0.mean(),P0[0][3]),flush=True)
MU=OWN.mean(0);ev,U=torch.linalg.eigh(torch.cov((OWN-MU).T));WH=(U*ev.rsqrt())[:,12:]
ft=lambda s:torch.cat([(s-MU)@WH,torch.ones(len(s),1,device=dev)],1)
def broad(S,pre=False):
    B=0
    for i in range(0,len(S),4000):
        s=S[i:i+4000];m,l,z=pol(v,s);m,l=m.detach(),l.detach();g=qa_(s,z,m,l);g=g*(1-m*m) if pre else g;B=B+g.T@ft(s)/len(S)
    return B
sub=lambda S,sd:S[torch.randint(0,len(S),(12000,),device=dev,generator=GG(sd))]
def raw(s,z,m,l,h,own=[None]):
    g=qa_(s,z,m,l);own[0]=own[0] or g.pow(2).mean().sqrt().item();return m+h*g/own[0]
def bent(s,z,m,l,h,own=[None]):
    g=qa_(s,z,m,l);f1=lambda a_,y,zz:Q(y[None],a_[None],N.zsa(zz[None],a_[None]),zz[None]).mean();H=vmap(hessian(f1))(m.clamp(-1,1),s,z).detach();e_,U_=torch.linalg.eigh(H);d=torch.einsum('nij,nj,nkj,nk->ni',U_,1/e_.abs(),U_,g);own[0]=own[0] or d.pow(2).mean().sqrt().item();return m+h*d/own[0]
def lin(B,pre=False):
    n=(B.pow(2).sum()/6)**.5
    if pre:return lambda s,z,m,l,h:torch.tanh(torch.atanh(m.clamp(-1+1e-6,1-1e-6))+h*sc*(ft(s)@(B/n).T))
    return lambda s,z,m,l,h:m+h*ft(s)@(B/n).T

B=broad(X[-5000:,:18]);n_=(B.pow(2).sum()/6)**.5;f0=lambda s:ft(s)@(B/n_).T
def go(fn,quiet,seed):
    x=fresh(1024,600_000+seed*1024);r=GG(700+seed);q_=[];mm=[];vv=[]
    for t in range(550):
        s=see(x)
        with torch.no_grad():m,l,z=pol(v,s)
        u=fn(s,m);e=l.exp()*torch.randn(m.shape,device=dev,generator=r)*(0. if quiet else 1.);a=(u+e).clamp(-1,1)
        if t%25==0:mm.append((a-(m+e).clamp(-1,1)).pow(2).mean().item());vv.append((a-u.clamp(-1,1)).pow(2).mean().item())
        x,p_=step(x,a.cpu().numpy().astype('f8'))
        if t>=150:q_.append(p_)
    return np.array(q_).mean(0),np.mean(mm)**.5,np.mean(vv)**.5
m,l,_=pol(v,OWN);am_=m.abs();print('   act spread before clipping %.3f rms | |mean| above .95/.98/.99/.999: %s'%(l.exp().pow(2).mean().sqrt(),' '.join('%.2f'%(am_>c).float().mean() for c in(.95,.98,.99,.999))),flush=True)
F_={'none':lambda s,m:m,'near .01':lambda s,m:m+.01*f0(s)*(m.abs()>.95),'near .03':lambda s,m:m+.03*f0(s)*(m.abs()>.95),'near .08':lambda s,m:m+.08*f0(s)*(m.abs()>.95),'to the limit':lambda s,m:torch.where(m.abs()>.95,m.sign(),m),'past the limit':lambda s,m:torch.where(m.abs()>.95,1.5*m.sign(),m)}
b={}
for quiet in(False,True):
    for k,fn in F_.items():
        R=[go(fn,quiet,960+i) for i in range(2)];P_=np.concatenate([a[0] for a in R]);b[quiet,k]=P_;d=P_-b[quiet,'none'];print('   %-9s %-15s pays %.3f | over no shift %+.3f (+-%.3f) | acts changed %.3f, noise left after the clip %.3f'%('quiet' if quiet else 'as lived',k,P_.mean(),d.mean(),d.std()/len(d)**.5,R[0][1],R[0][2]),flush=True)

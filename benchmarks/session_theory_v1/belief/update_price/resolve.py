# Can the lived rows foretell where new weights go, with no new places visited? For any weights u, solve the last layer of the critic for u itself on the life's last 50,000 rows (each once; acts of the rows are data, only the act at the landing is u's):
#   sum phi_i (phi_i - g fbar_u(y_i))' th = sum phi_i r_i,  fbar_u = mean of phi(y, act of u), 4 acts, same luck for every u.
# avg: g = 1, the constant's column (then zero) stands for the pay a turn, read off directly. disc: g = .99, (1-g) E over the held path of the value. Prior: the net's own last layer, worth one row. phi = critic's last hidden layers (513), wide adds the encoder's codes (1,025).
# The transpose of the same solve gives each row's weight l'phi_i, so its gradient in u is a weighted climb on old rows. First part: wall.py's climb on old places, forecasts at its stops. Second: climbs of the forecasts themselves (Adam 3e-4, solve redone every step, 4,096 rows for the slope).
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
S0_,p0=path(m_,1);_,V0=val(m_,S0_,5);se=lambda x:x.std()/32
print('at %d,000 turns | held weights pay %.2f (+-%.2f)'%(at,p0.mean(),se(p0)),flush=True)
def phi(g,s,a,z,zsa):
    from cleanrl.td7.encoderdoubt.td7_encoder_tape_v1 import avg_l1_norm as nrm
    n_=len(s);h=nrm(torch.nn.functional.linear(torch.cat([s,a],1),g['q0.weight'],g['q0.bias']).view(n_,2,256)).transpose(0,1)
    lin=lambda k,h:functional_call(getattr(Q,k),{x[len(k)+1:]:v for x,v in g.items() if x.startswith(k+'.')},(h,))
    h=torch.nn.functional.elu(lin('q1',torch.cat([h,torch.cat([zsa,z],1).expand(2,n_,-1)],2)));h=torch.nn.functional.elu(lin('q2',h));return torch.cat([h[0],h[1],torch.ones(n_,1,device=dev)],1)
def head(g):                                                   # last layer as one row of weights on phi
    z0=torch.zeros(1,1,256,device=dev).expand(2,1,256);lin=lambda h:functional_call(Q.q3,{x[3:]:v for x,v in g.items() if x.startswith('q3.')},(h,)).view(2)
    b=lin(torch.zeros(2,1,256,device=dev));W=torch.stack([lin(torch.eye(256,device=dev)[i].view(1,1,256).expand(2,1,256))-b for i in range(256)],1);return torch.cat([W[0]/2,W[1]/2,b.mean().view(1)])

g0={k:v_.detach().clone() for k,v_ in Q.named_parameters()};h0=head(g0).double();LR=len(X)
def feat(s,a,z,wide):
    zsa=N.zsa(z,a);f=phi(g0,s,a,z,zsa);return torch.cat([zsa,z,f],1) if wide else f
def fb(v_,s,seed,wide,k=4):
    m,l,z=pol(v_,s);G_=GG(seed);return sum(feat(s,(m+l.exp()*torch.randn(m.shape,device=dev,generator=G_)).clamp(-1,1),z,wide) for _ in range(k))/k
CH=10000;SO=S0_[::6].reshape(-1,18)
with torch.no_grad():FI={wd:torch.cat([feat(X[i:i+CH,:18],X[i:i+CH,18:24],N.zs(X[i:i+CH,:18]),wd) for i in range(0,LR,CH)]).double() for wd in(False,True)}
RR=X[:,42].double()
@torch.no_grad()
def fore(v_,g,wide):
    F=FI[wide];Y=torch.cat([fb(v_,X[i:i+CH,24:42],i,wide) for i in range(0,LR,CH)]).double();D=F-g*Y;d=F.shape[1];t0=torch.cat([torch.zeros(d-513,device=dev).double(),h0])
    if g==1:D[:,-1]=1.;t0[-1]=RR.mean();c=torch.zeros(d,device=dev).double();c[-1]=1.
    else:c=(1-g)*torch.cat([fb(v_,SO[i:i+CH],10**6+i,wide) for i in range(0,len(SO),CH)]).double().mean(0)
    A_=F.T@D+torch.diag(F.pow(2).mean(0)+1e-9);th=t0+torch.linalg.solve(A_,F.T@(RR-D@t0));la=torch.linalg.solve(A_.T,c);return (c@th).item(),th,F@la*LR
KS=[('avg',1,False),('avg wide',1,True),('disc',.99,False),('disc wide',.99,True)]
J0={k:fore(m_,g,wd) for k,g,wd in KS}
for k in J0:w_i=J0[k][2];print('  %-9s says held weights pay %.2f | row weights: mean %.2f, worth of rows %.0f of %d, below zero %.2f'%(k,J0[k][0],w_i.mean(),w_i.sum()**2/w_i.pow(2).sum(),LR,(w_i<0).double().mean()),flush=True)
ST=(1,3,10,30,100,300)
def climb(name,slope,own=None):
    am=torch.zeros(p,device=dev);av=torch.zeros(p,device=dev);v=m_.clone();RG=GG(9)
    for k1 in range(1,301):
        g_=slope(v,RG)
        with torch.no_grad():am=.9*am+.1*g_;av=.999*av+.001*g_*g_;v=v-3e-4*(am/(1-.9**k1))/((av/(1-.999**k1)).sqrt()+1e-8)
        if k1 in ST:
            p1_=path(v,1)[1];re=p1_-p0.mean();f={k:fore(v,g,wd) for k,g,wd in KS};q_=f['avg'][2]
            print('  climb %-9s step %3d moved %.3f | foretold '%(name,k1,(mean_(v,SB,zB)-a0).pow(2).mean().sqrt())+', '.join('%s %+.2f'%(k,f[k][0]-J0[k][0]) for k in f)+' | real %+.2f (+-%.2f) fallen %.3f | avg worth of rows %.0f, below zero %.2f'%(re.mean(),(se(re)**2+se(p0)**2)**.5,(p1_<.5*np.median(p0)).mean(),q_.sum()**2/q_.pow(2).sum(),(q_<0).double().mean()),flush=True)
def old(v,RG):
    s_=X[torch.randint(0,LR,(256,),device=dev,generator=RG),:18];z_=N.zs(s_)
    def up(q_):a_=mean_(q_,s_,z_).clamp(-1,1);return -Q(s_,a_,N.zsa(z_,a_),z_).mean()
    return torch.func.grad(up)(v)
def by(g,wide):
    def slope(v,RG):
        _,th,w_i=fore(v,g,wide);th=th.float();i=torch.randint(0,LR,(4096,),device=dev,generator=RG);y=X[i,24:42];q_=v.detach().requires_grad_(True);sd=int(torch.randint(0,10**9,(1,),device=dev,generator=RG))
        J=(g*w_i[i].float()*(fb(q_,y,sd,wide,1)@th)).mean()
        if g<1:J=J+(1-g)*(fb(q_,SO[torch.randint(0,len(SO),(2048,),device=dev,generator=RG)],sd+1,wide,1)@th).mean()
        return -torch.autograd.grad(J,q_)[0]
    return slope
climb('old rows',old)
for k,g,wd in KS:
    if k!='avg wide':climb(k,by(g,wd))

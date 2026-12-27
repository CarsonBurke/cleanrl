# eager.py and claim.py measured again with their faults mended (found by Astra). Actor held; critic taught 3,000 turns; audits on fresh rows of 1,024 other bodies.
# D = an act part of the critic: its whole claim (Q(s,a) less its mean over acts of the same law), or the change of that claim over the last 100 or 1,000 turns.
# share = 1 + sum D e / sum D^2 with e the error left by the critic as it is. one turn: e of the same row. whole future: z = .99 z + D carried along the life, sum z e, D counted for 100 turns and z e for 400 (what is left after: .99^300 = .05 of it).
# Rows weighed by each body's error size in the 100 turns BEFORE the audit; the sampling variance of the 16-act mean taken out of D^2. +- over bodies.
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

KS=(1,10,100,1000);TT=3000;N_B,N_T=1024,100
M=torch.cat([X,torch.zeros(TT,44,device=dev)]);n=W_;ps=list(Q.parameters());tp=list(T_.parameters())
opt=torch.optim.Adam(ps,float(sys.argv[6]),fused=True);P_={**tree(m_),**rest}
from collections import deque
hist=deque(maxlen=1001);qp=lambda:{k:v.detach().clone() for k,v in Q.named_parameters()}
xb=drive(m_,None,fresh(N_B,50_000),150,GG(20))[0]
o=one.reset(seed=6000)[0];pay_=[]

SUM=[]
def audit(t):
    global xb
    xb,_,K0=drive(m_,None,xb,100,GG(900+t),True);xb,_,K_=drive(m_,None,xb,400,GG(30+t),True);now=qp();old={k:hist[-1-k] for k in(100,1000) if len(hist)>k}
    def err(x):
        s_,u_,s2_=x[:,:18],x[:,18:24],x[:,24:42];z_,z2_=N.zs(s_),N.zs(s2_);m2,l2=functional_call(A,P_,(s2_,z2_));an=(m2+l2.exp()*torch.randn(4,*m2.shape,device=dev,generator=rng)).clamp(-1,1)
        return x[:,42]+.99*sum(Q(s2_,a,N.zsa(z2_,a),z2_).mean(1) for a in an)/4-Q(s_,u_,N.zsa(z_,u_),z_).mean(1)
    with torch.no_grad():
        w_=1/torch.stack([err(x) for x in K0]).pow(2).mean(0);E_=torch.stack([err(x) for x in K_]);D={k:[] for k in('claim',*old)};V={k:[] for k in D}
        for x in K_[:100]:
            s_,u_=x[:,:18],x[:,18:24];z_=N.zs(s_);mu,l=functional_call(A,P_,(s_,z_));al=(mu+l.exp()*torch.randn(16,*mu.shape,device=dev,generator=rng)).clamp(-1,1);acts=torch.cat([u_[None],al]);S_=s_.repeat(17,1);ZS=z_.repeat(17,1);F=acts.reshape(-1,6);ZA=N.zsa(ZS,F)
            q_=lambda g:functional_call(Q,g,(S_,F,ZA,ZS)).mean(1).view(17,-1)
            qn=q_(now)
            for k in D:f=qn if k=='claim' else qn-q_(old[k]);D[k].append(f[0]-f[1:].mean(0));V[k].append(f[1:].var(0)/16)
    out=[]
    for k in D:
        d_=torch.stack(D[k]);b_=(w_*(d_.pow(2)-torch.stack(V[k])).sum(0));a1=(w_*(d_*E_[:100]).sum(0));z=torch.zeros_like(w_);a2=torch.zeros_like(w_)
        for i in range(400):z=.99*z+(d_[i] if i<100 else 0);a2+=z*E_[i]
        a2=w_*a2;r_=[]
        for a_ in(a1,a2):be=a_.sum()/b_.sum();r_+=[1+be.item(),((a_-be*b_).pow(2).sum()**.5/b_.sum()).item()]
        SUM.append((str(k),*r_));out.append('%-6s size %.3f | share true: one turn %+.2f (+-%.2f), whole future %+.2f (+-%.2f)'%(k,(d_.pow(2).mean()-torch.stack(V[k]).mean()).clamp_min(0)**.5,*r_))
    print('  turn %d | error rms %.2f\n    '%(t,E_.pow(2).mean()**.5)+'\n    '.join(out),flush=True)
print('at %d,000 turns, critic rate %s, quiet pay %.2f'%(at,sys.argv[6],pay(m_)[0]),flush=True);hist.append(qp())
for t in range(1,TT+1):
    c_=sense(o[None],circ);x=torch.tensor(c_,device=dev)
    with torch.no_grad():m,l=functional_call(A,P_,(x,N.zs(x)));a=(m+l.exp()*torch.randn(m.shape,device=dev,generator=rng)).clamp(-1,1)[0].cpu().numpy()
    o,r_,*_=one.step(a);M[n]=torch.tensor(np.concatenate([c_[0],a,sense(o[None],circ)[0],[r_,1.]]).astype('f4'),device=dev);n+=1
    if t%1000==0:o=one.reset(seed=6000+t)[0]
    b_=M[torch.randint(n-W_,n,(256,),device=dev,generator=rng)];s_,u_,s2_=b_[:,:18],b_[:,18:24],b_[:,24:42]
    with torch.no_grad():
        z_,z2_=N.zs(s_),N.zs(s2_);m2,l2=functional_call(A,P_,(s2_,z2_));a2=(m2+l2.exp()*torch.randn(m2.shape,device=dev,generator=rng)).clamp(-1,1);y=b_[:,42:43]+.99*T_(s2_,a2,N.zsa(z2_,a2),z2_).mean(1,keepdim=True);za=N.zsa(z_,u_)
    for q_ in ps:q_.requires_grad_(True)
    loss=(y-Q(s_,u_,za,z_)).pow(2).mean();opt.zero_grad();loss.backward();opt.step()
    for q_ in ps:q_.requires_grad_(False)
    with torch.no_grad():torch._foreach_lerp_(tp,ps,.005)
    hist.append(qp())
    if t%1000==0:audit(t)

for k in('claim','100','1000'):
    r=np.array([x[1:] for x in SUM if x[0]==k]);print('mean of the audits, %-6s one turn %+.2f (+-%.2f by spread of audits), whole future %+.2f (+-%.2f)'%(k,r[:,0].mean(),r[:,0].std(ddof=1)/len(r)**.5,r[:,2].mean(),r[:,2].std(ddof=1)/len(r)**.5))

# Could any memory have known? From the critic's worst turns and from others, start again in the real simulator (measuring only) with nothing changed, the act redrawn, or the state moved by .001 or .01 of its spread; 16 changes, two lives each with fresh later chance. The product of the two lives' departures tells how far the true worth itself varies.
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
wide=1.;r=torch.Generator(dev).manual_seed(31);cand=[at_(f) for f in(.3,.6,1.)]
for k in range(4):
    d={a:torch.randn(v.shape,device=dev,generator=r)*v.std() for a,v in w.items()};e=1e-3
    for _ in range(10):
        with torch.no_grad():rms=(act({a:w[a]+e*d[a] for a in w},S0)-act(w,S0)).pow(2).mean().sqrt().item();e*=np.clip(.04/max(rms,1e-9),.02,50)
    cand+=[{a:w[a]+z*e*d[a] for a in w} for z in(1,-1)]
eps=torch.randn(1000,6,device=dev);sd_=int(sys.argv[4]);W_=len(X);Q0,T0_=copy.deepcopy(Q.state_dict()),copy.deepcopy(T_.state_dict());g_=torch.Generator(dev).manual_seed(40+sd_)
envs+=[gym.make('HalfCheetah-v4',max_episode_steps=10**9) for _ in range(16-len(envs))];SF=X[torch.randint(0,W_,(4096,),device=dev,generator=g_),:18];zF=N.zs(SF);nF=torch.randn(4096,6,device=dev,generator=g_)
@torch.no_grad()
def roll(ps_,E,TT,skip,seed,k=1.,keep=False):
    """pay of several weights at once on the same luck"""
    out=[]
    for p in ps_:
        r=torch.Generator(dev).manual_seed(seed);o=np.stack([envs[i].reset(seed=seed*100+i)[0] for i in range(E)]);R_,Y=[],[]
        for t in range(TT+skip):
            c=sense(o,circ);x=torch.tensor(c,device=dev);m,l=functional_call(A,p,(x,N.zs(x)));a=(m+k*l.exp()*torch.randn(m.shape,device=dev,generator=r)).clamp(-1,1).cpu().numpy();z=[envs[i].step(a[i]) for i in range(E)];o=np.stack([f[0] for f in z])
            if t>=skip:
                R_.append([f[1] for f in z])
                if keep:Y.append(np.concatenate([c,a,sense(o,circ),np.array([[f[1],1.] for f in z])],1))
        out.append((np.array(R_).mean(0),torch.tensor(np.concatenate(Y).astype('f4'),device=dev) if keep else None))
    return out
def slope():
    p={a:v.clone().requires_grad_(True) for a,v in w.items()};m,l=functional_call(A,p,(SF,zF));a=(m+l.exp()*nF).clamp(-1,1);return torch.cat([x.flatten() for x in torch.autograd.grad(Q(SF,a,N.zsa(zF,a),zF).mean(),list(p.values()))])
def fit(D):
    global X,opt
    X=D;Q.load_state_dict(Q0);T_.load_state_dict(T0_);opt=torch.optim.Adam(ps,3e-4,fused=True);refit(w,3000);G=[]
    for _ in range(40):
        refit(w,50);G.append(slope())
    return torch.stack(G).mean(0)
def vec(v):
    o,i={},0
    for a,x in w.items():o[a]=v[i:i+x.numel()].view_as(x);i+=x.numel()
    return o
def step(v,size):
    d=vec(v/v.norm());e=1e-3
    with torch.no_grad():
        for _ in range(10):
            r=(act({a:w[a]+e*d[a] for a in w},SF)-act(w,SF)).pow(2).mean().sqrt().item();e*=np.clip(size/max(r,1e-9),.02,50)
    return {a:w[a]+e*d[a] for a in w}



import time
E=16;CO=[envs[i].unwrapped for i in range(E)]
g_=torch.Generator(dev).manual_seed(500+sd_);rs=np.random.default_rng(900+sd_)
@torch.no_grad()
def step(o,n):
    x=torch.tensor(sense(o,circ),device=dev);z=N.zs(x);m,l=functional_call(A,w,(x,z));a=(m+l.exp()*n).clamp(-1,1);u=sum(Q(x,(k:=(m+l.exp()*f*e).clamp(-1,1)),N.zsa(z,k),z).mean(1) for e in EE for f in(1,-1))/16;return a.cpu().numpy(),u.cpu().numpy(),Q(x,a,N.zsa(z,a),z).mean(1).cpu().numpy()
EE=[torch.randn(E,6,device=dev,generator=g_) for _ in range(8)]
o=np.stack([envs[i].reset(seed=7000+sd_*50+i)[0] for i in range(E)]);P_,W_,AA,Vs,Qs,R=[],[],[],[],[],[]
for t in range(3300):
    st=[(c.data.qpos.copy(),c.data.qvel.copy(),c.data.qacc_warmstart.copy()) for c in CO];a,u,qa=step(o,torch.randn(E,6,device=dev,generator=g_));z=[envs[i].step(a[i]) for i in range(E)];o=np.stack([f[0] for f in z])
    if t>=300:P_.append(st);AA.append(a);Vs.append(u);Qs.append(qa);R.append([f[1] for f in z])
Vs,Qs,R=map(np.array,(Vs,Qs,R));d=R[:-1]+.99*Vs[1:]-Qs[:-1];d=d-d.mean();off=None
qp=np.array([[p[0] for p in s_] for s_ in P_]);qv=np.array([[p[1] for p in s_] for s_ in P_]);sp,sv=qp.std((0,1)),qv.std((0,1));sp[0]=0
bad=np.argwhere(abs(d)>np.quantile(abs(d),.99));mid=np.argwhere(abs(d)<=np.quantile(abs(d),.99));H=16
pick=np.concatenate([bad[rs.permutation(len(bad))[:H]],mid[rs.permutation(len(mid))[:H]]])
kinds=[('nothing',0),('act redrawn',-1),('state by .001 of its spread',1e-3),('state by .01',1e-2)];D_=16;L=400
@torch.no_grad()
def follow(jobs):  # jobs: (state, first act); returns discounted pay of L turns and the critic beyond
    M=len(jobs);ob=[None]*M;G=np.zeros(M)
    n_env=len(BIG)
    out=np.zeros(M)
    for c0 in range(0,M,n_env):
        J=jobs[c0:c0+n_env];o=[]
        for i,(p,v,q_,a) in enumerate(J):
            e=BIG[i];e.reset();u=e.unwrapped;u.set_state(p,v);u.data.qacc_warmstart[:]=q_;f=e.step(a);o.append(f[0]);out[c0+i]=f[1]
        o=np.stack(o);g=.99
        for t in range(L):
            x=torch.tensor(sense(o,circ),device=dev);m,l=functional_call(A,w,(x,N.zs(x)));a=(m+l.exp()*torch.randn(m.shape,device=dev,generator=g_)).clamp(-1,1).cpu().numpy()
            f=list(POOL.map(lambda i:BIG[i].step(a[i]),range(len(J)),chunksize=16));o=np.stack([k[0] for k in f]);out[c0:c0+len(J)]+=g*np.array([k[1] for k in f]);g*=.99
        x=torch.tensor(sense(o,circ),device=dev);out[c0:c0+len(J)]+=g*V(w,x).cpu().numpy()
    return out
from concurrent.futures import ThreadPoolExecutor
import gymnasium as gym
POOL=ThreadPoolExecutor(4);BIG=[copy.deepcopy(envs[0]) if False else gym.make('HalfCheetah-v4').unwrapped for _ in range(512)]
jobs=[]
for (t,e) in pick:
    p,v,q_=P_[t][e]
    x=torch.tensor(sense(np.concatenate([p[1:],v])[None],circ),device=dev)
    with torch.no_grad():m,l=functional_call(A,w,(x,N.zs(x)))
    m,l=m[0].cpu().numpy(),l[0].exp().cpu().numpy()
    for name,size in kinds:
        for k in range(D_):
            pp,vv,aa=p.copy(),v.copy(),AA[t][e]
            if size>0:pp=p+size*sp*rs.normal(size=9);vv=v+size*sv*rs.normal(size=9)
            if size<0:aa=np.clip(m+l*rs.normal(size=6),-1,1)
            jobs+=[(pp,vv,q_,aa)]*2
t0=time.time();G=follow(jobs).reshape(2,H,len(kinds),D_,2);print(arm,'luck',sd_,'| %.0f s'%(time.time()-t0))
dd=np.array([d[t,e] for t,e in pick]).reshape(2,H);qq=np.array([Qs[t,e] for t,e in pick]).reshape(2,H);vv=np.array([R[t,e]+.99*Vs[t+1,e] for t,e in pick]).reshape(2,H)
m0=G[:,:,0].mean((2,3));lift=(m0[1]-qq[1]).mean()
for g,nm in enumerate(('worst 1%','other turns')):
    tr=m0[g]-qq[g]-lift;af=m0[g]-vv[g]-lift;print(' %s: size of d %.1f | true worth of the act taken against the critic: before the turn %.1f, after %.1f (root mean square, each with about %.1f of chance in it); along d: before %+.1f, after %+.1f, d itself %+.1f'%(nm,(dd[g]**2).mean()**.5,(tr**2).mean()**.5,(af**2).mean()**.5,(G[g,:,0].reshape(H,-1).var(1,ddof=1).mean()/(2*D_))**.5,(np.sign(dd[g])*tr).mean(),(np.sign(dd[g])*af).mean(),abs(dd[g]).mean()))
    for k,(name,_) in enumerate(kinds):
        a=G[g,:,k]-G[g,:,k].mean(1,keepdims=True);c=(a[...,0]*a[...,1]).sum(1)/(D_-1);print('    changed: %-28s worth of start varies: square %+7.0f +- %.0f | spread of the pay from later chance %.1f | mean worth against unchanged %+.1f'%(name,c.mean(),c.std(ddof=1)/H**.5,((G[g,:,k,:,0]-G[g,:,k,:,1])**2).mean()**.5/2**.5,(G[g,:,k].mean((1,2))-m0[g]).mean()))

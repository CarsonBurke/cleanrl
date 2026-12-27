# A doubt over all of the critic's weights, linearised at the recorded ones, against one over its last layer. Learned from one-turn differences with the present gradient as the key set before the landing; doubt is the sandwich of real misses (each left out of its own fit). 8 held lives learn apart, a ninth judges. Is the doubt honest, and does it learn what comes back?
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


many=sys.argv[5];upd=int(sys.argv[6])
@torch.no_grad()
def lives(E,TT,seed):
    r=torch.Generator(dev).manual_seed(seed);o=np.stack([envs[i].reset(seed=seed*50+i)[0] for i in range(E)]);S,AC,EP,RW=[],[],[],[]
    for t in range(TT+301):
        x=torch.tensor(sense(o,circ),device=dev);m,l=functional_call(A,w,(x,N.zs(x)));n=torch.randn(m.shape,device=dev,generator=r);a=(m+l.exp()*n).clamp(-1,1);an=a.cpu().numpy();z=[envs[i].step(an[i]) for i in range(E)];o=np.stack([f[0] for f in z])
        if t>=300:S.append(x);AC.append(a);EP.append(n);RW.append([f[1] for f in z])
    return torch.stack(S),torch.stack(AC),torch.stack(EP),torch.tensor(np.array(RW,'f4'),device=dev)

from torch.func import vmap,grad
E_=9;n=1500;hop=4;S,AC,_,RW=lives(E_,n*hop+2,61+sd_);par={k:v.detach() for k,v in Q.named_parameters()};names=list(par);last=[k for k in names if k.startswith('q3')]
def one(p,x,a,za,z):return functional_call(Q,p,(x[None],a[None],za[None],z[None])).mean()
gr=vmap(grad(one),(None,0,0,0,0))
def G(x,a,only=None):
    o=[]
    for j in range(0,len(x),250):
        z=N.zs(x[j:j+250]);za=N.zsa(z,a[j:j+250]);g=gr(par,x[j:j+250],a[j:j+250],za,z);o.append(torch.cat([g[k].flatten(1) for k in names],1))
    return torch.cat(o)
def val(x,a):
    with torch.no_grad():z=N.zs(x);return Q(x,a,N.zsa(z,a),z).mean(1).double()
t=torch.arange(0,n*hop,hop,device=dev);cnt=[par[k].numel() for k in names];off=np.cumsum([0]+cnt);li=torch.cat([torch.arange(off[names.index(k)],off[names.index(k)+1],device=dev) for k in last])
def rows(i):
    x0,a0,x1,a1=S[t,i],AC[t,i],S[t+1,i],AC[t+1,i];g=.99;y=RW[t,i].double()+g*val(x1,a1)-val(x0,a0);return x0,a0,x1,a1,y
m0=torch.cat([rows(i)[4] for i in range(E_-1)]).mean()
x0,a0,x1,a1,yq=rows(E_-1);j=torch.arange(0,n,3,device=dev);LQ=G(x0[j],a0[j]);LX=LQ-.99*G(x1[j],a1[j]);yq=(yq-m0)[j];cut=yq.abs().quantile(.99);trim=lambda e:(e[yq.abs()<=cut]**2).mean().item()
res={}
for i in range(E_-1):
    x0,a0,x1,a1,y=rows(i);y=y-m0;Z=G(x0,a0);X_=Z-.99*G(x1,a1)
    for nm,ix in(('last layer',li),('all weights',None)):
        f=(lambda M:M[:,ix]) if ix is not None else (lambda M:M)
        Zf=f(Z);Kx=(f(X_)@Zf.T).double();Kq=(f(LQ)@Zf.T).double();Kd=(f(LX)@Zf.T).double();ll=(f(LQ)**2).sum(1).double();sc=(Zf**2).sum(1).mean().double()
        for lam in(1e4,1e3,1e2,1e1,1.):
            B_i=torch.linalg.inv(Kx+lam*sc*torch.eye(n,device=dev,dtype=torch.float64));al=B_i@y;e=lam*sc*al/(lam*sc*B_i.diagonal());W=Kq@B_i
            res.setdefault((nm,lam),[]).append((W@y,(W**2*e**2).sum(1),(W**2).sum(1)*e.pow(2).mean(),yq-Kd@al))
    del Z,X_
print('%s luck %d | %d weights, %d lives of %d turns spread over %d | one-turn error on a new life, worst 1%% left out: critic as it is %.3f'%(arm,sd_,off[-1],E_-1,n,n*hop,trim(yq)))
for (nm,lam),r in res.items():
    P_=torch.stack([a[0] for a in r]);D=P_-P_.mean(0);true=(D**2).sum()/(len(r)-1)/P_.shape[1];th=torch.stack([a[1] for a in r]).mean();ev=torch.stack([a[2] for a in r]).mean();al_=torch.stack([a[3] for a in r]);print('   %-11s ridge %-6g | value change strays between lives by %6.2f (size of the mean change %6.2f) | square over thought: misses as seen %.1fx, even chance %.1fx | error on the new life after learning one life %.3f, mean of all %.3f'%(nm,lam,true**.5,P_.mean(0).pow(2).mean()**.5,true/th,true/ev,np.mean([trim(a) for a in al_]),trim(al_.mean(0))))
print('   most memory %.1f GiB'%(torch.cuda.max_memory_allocated()/2**30))

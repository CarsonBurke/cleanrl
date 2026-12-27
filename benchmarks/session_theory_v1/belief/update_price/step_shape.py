# As repeat.py, but the value is learned from one-turn differences (least squares, place as key), whose errors have next to nothing to do with one another. Is the thought doubt then right?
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

D_=64
torch.set_default_dtype(torch.float32)
def feats(S,AC):
    o=[]
    with torch.no_grad():
        for t in range(0,len(S),4096):
            x,a=S[t:t+4096],AC[t:t+4096];z=N.zs(x);za=N.zsa(z,a);hh=[];k=Q.q3.register_forward_pre_hook(lambda m_,i_:hh.append(i_[0]));Q(x,a,za,z);k.remove();f=hh[0];o.append(f[0] if f.shape[0]==2 else f[:,0])
    return torch.cat(o).double()

E_=16;TT=int(sys.argv[7]);S,AC,_,RW=lives(E_,TT+700,61+sd_);R=RW.double();n=len(R);G=torch.zeros(n+1,E_,device=dev,dtype=torch.float64)
G[n]=R.mean()/.01
for t in range(n-1,-1,-1):G[t]=R[t]+.99*G[t+1]
Y=G[:TT];Y=Y-Y.mean();ph=torch.stack([feats(S[:TT,i],AC[:TT,i]) for i in range(E_)],1);d=ph.shape[2];sc=ph.pow(2).sum(2).mean().sqrt();ph=ph/sc*d**.5;ph=ph.double()
I=torch.eye(d,device=dev,dtype=torch.float64);rid=1e-3*TT

allF=ph.reshape(-1,d);Sg=allF.T@allF/len(allF);r_=(R[:TT]-R.mean());nx=torch.cat([ph[1:],ph[-1:]],0)
# value learned from one-turn differences with the place as the key: A = sum f (f - .99 f')', b = sum f r
for rid in(1e-3*TT,1e-1*TT):
    th=[];lw=[];naive=[];heavy=[]
    for i in range(E_):
        F_=ph[:-1,i];Fd=F_-.99*nx[:-1,i];y=r_[:-1,i]-0;A_=F_.T@Fd+rid*I;Ai=torch.linalg.inv(A_);a=Ai@(F_.T@y);e=y-Fd@a;th.append(a);g_=F_*e[:,None];o=[]
        for L in(1,30,300):
            n_=len(g_)//L*L;B=g_[:n_].reshape(-1,L,d).sum(1);M=Ai@(B.T@B)@Ai.T;o.append(torch.trace(Sg@M).item())
        lw.append(o);naive.append(torch.trace(Sg@Ai@(F_.T@F_)@Ai.T).item()*(e@e).item()/len(e));z=(g_@Ai.T);z=torch.einsum('ij,jk,ik->i',z,Sg,z);heavy.append((z.sort().values[-len(z)//100:].sum()/z.sum()).item())
    th=torch.stack(th);D=th-th.mean(0);per=torch.einsum('ij,jk,ik->i',D,Sg,D);true=per.sum().item()/(E_-1);lw=np.array(lw).mean(0)
    print('%s luck %d, %d turns, ridge %g | value from one life strays by %.1f (median life %.1f) | square over thought: even chance %.1fx | chance as seen, by turn %.1fx, in 30s %.1fx, in 300s %.1fx | worst 1%% of turns hold %.0f%% of its doubt'%(arm,sd_,TT,rid/TT,true**.5,per.median()**.5,true/np.mean(naive),*(true/lw),100*np.mean(heavy)))

# Can the few directions to keep apart be found while living? What is read is added up exactly (information = J + V V'); when V has 2k columns the k strongest are kept and the rest is dropped (never too sure), booked to each weight, or spread evenly. 2k+1 vectors of memory. Real critic features (256), 6,000 turns; error on another life over that of the exact memory, and over what the memory thinks.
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
S,AC,_,RW=lives(2,6000,61+sd_);phi=[feats(S[:,i],AC[:,i]) for i in(0,1)];g=phi[0].pow(2).sum(1).mean().sqrt();d=phi[0].shape[1];phi=[p/g*d**.5 for p in phi]
def go(name,F_,G_):
    n=len(F_);v=.01*d;Sg=G_.T@G_/len(G_);I=torch.eye(d,device=dev,dtype=torch.float64);print('%s luck %d %s'%(arm,sd_,name),flush=True)
    def run(label,k,rest):
        C=I.clone();P=I.clone();J=torch.ones(d,device=dev,dtype=torch.float64);V=torch.zeros(d,2*k,device=dev,dtype=torch.float64) if k else None;c=0;out=[]
        for t in range(n):
            f=F_[t]
            if not k:Pf=P@f
            else:
                x=f/J
                if c:
                    W=V[:,:c];M=W.T@(W/J[:,None]);M.diagonal().add_(1.);x=x-(W@torch.linalg.solve(M,W.T@x))/J
                Pf=x
            s_=v+f@Pf;K=Pf/s_
            if not k:P=P-torch.outer(K,Pf)
            else:
                V[:,c]=f/v**.5;c+=1
                if c==2*k:
                    U,S_,_=torch.linalg.svd(V,full_matrices=False);R_=U[:,k:]*S_[k:]
                    if rest=='each':J=J+(R_*R_).sum(1)
                    if rest=='even':J=J+(R_*R_).sum()/d
                    V=torch.zeros_like(V);V[:,:k]=U[:,:k]*S_[:k];c=k
            Cf=C@f;C=C-torch.outer(K,Cf)-torch.outer(Cf,K)+torch.outer(K,K)*(f@Cf+v)
            if t+1 in(300,3000,n):
                Pm=P if not k else torch.linalg.inv(torch.diag(J)+V[:,:c]@V[:,:c].T);e=(Sg*C).sum().item()
                if not k:base.append(e)
                out.append('%d: %.2fx exact, off by %.1fx'%(t+1,e/base[len(out)] if k else 1,e/(Sg*Pm).sum().item()))
        print('   %-34s %s'%(label,' | '.join(out)),flush=True)
    base=[];run('exact',0,'')
    for k in(4,16,32):
        for r in('dropped','each','even'):run('%d found while living, rest %s'%(k,r),k,r)
which=sys.argv[7]
if which=='v':go('values',phi[0],phi[1])
else:go('one-turn differences',phi[0][:-1]-.99*phi[0][1:],phi[1])

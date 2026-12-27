# In pay: what does doubt about the critic's last layer cost a turn, 1/2 tr(H_s P), H_s = B_s' K^-1 B_s, B_s how the slope in the act reads the weights, K the critic's own bend in the act (mean over places, and place by place where it bends down)? And how much does the worth of a reading differ between acts one could take, against what the critic says they lose? One stalled life; chance of a one-turn error as seen, and 20 times that for errors that repeat.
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


x=X;S,U,S2=x[:,:18],x[:,18:24],x[:,24:42]
with torch.no_grad():
    mu=act(w,S);m2,l2=functional_call(A,w,(S2,N.zs(S2)));a2=(m2+l2.exp()*torch.randn_like(m2)).clamp(-1,1);z=N.zs(S);z2=N.zs(S2);err=(x[:,42]+.99*Q(S2,a2,N.zsa(z2,a2),z2).mean(1)-Q(S,U,N.zsa(z,U),z).mean(1)).double()
f=feats(S,U)-.99*feats(S2,a2);e_=.02;B=torch.stack([(feats(S,mu+e_*torch.eye(6,device=dev)[k])-feats(S,mu-e_*torch.eye(6,device=dev)[k]))/(2*e_) for k in range(6)],2)   # n,d,6: slope in the act read by the last layer
n,d=f.shape;v=err.var();q=f/v.sqrt();wt=Q.q3.weight.double().pow(2).mean();I=torch.eye(d,device=dev,dtype=torch.float64)
print('%s luck %d | turns %d weights %d one-turn error %.2f weight size %.4f'%(arm,sd_,n,d,v**.5,wt**.5),flush=True)
ex=torch.linalg.eigvalsh(B[::10].transpose(1,2).reshape(-1,d).T@B[::10].transpose(1,2).reshape(-1,d)).flip(0);print('directions holding 90%% / 99%% of the exposure: %d / %d'%((ex.cumsum(0)<.9*ex.sum()).sum()+1,(ex.cumsum(0)<.99*ex.sum()).sum()+1))


ix=torch.randperm(n,device=dev,generator=torch.Generator(dev).manual_seed(2))[:3000];Sx=S[ix];zx=N.zs(Sx);ux=mu[ix].clamp(-.98,.98).detach();e_=.05;E6=torch.eye(6,device=dev)
def q_(u):
    with torch.no_grad():return Q(Sx,u,N.zsa(zx,u),zx).mean(1).double()
Kx=torch.zeros(len(ix),6,6,device=dev,dtype=torch.float64)
for a in range(6):
    for b_ in range(a,6):
        x_,y_=e_*E6[a],e_*E6[b_];k=-(q_(ux+x_+y_)-q_(ux+x_-y_)-q_(ux-x_+y_)+q_(ux-x_-y_))/(4*e_*e_);Kx[:,a,b_]=Kx[:,b_,a]=k
ev=torch.linalg.eigvalsh(Kx);Km=Kx.mean(0);em=torch.linalg.eigvalsh(Km);down=(ev>0).all(1);print('bend of the critic in the act: mean matrix eigenvalues %s | bends down in all 6 at %.0f%% of places | pay a turn %.2f'%(' '.join('%.2f'%z for z in em),100*down.double().mean(),x[:,42].mean()),flush=True)
Km=Km if em[0]>0 else (torch.linalg.eigh(Km)[1]*em.clamp_min(em.abs().mean()*.1))@torch.linalg.eigh(Km)[1].T;Ki=torch.linalg.inv(Km);R6=torch.linalg.cholesky(Ki);G6=B@R6
pick=ix[:400];rg_=torch.Generator(dev).manual_seed(6);ls=functional_call(A,w,(S[pick],N.zs(S[pick])))[1].exp();acts=torch.stack([mu[pick]+(0 if j==0 else 1)*ls*torch.randn(400,6,device=dev,generator=rg_) for j in range(9)],1).clamp(-1,1)
FA=torch.stack([feats(S[pick],acts[:,j]) for j in range(9)],1);nxt=.99*feats(S2,a2)[pick];QA=torch.stack([Q(S[pick],acts[:,j],N.zsa(N.zs(S[pick]),acts[:,j]),N.zs(S[pick])).mean(1).double() for j in range(9)],1)
for m_ in(1.,20.):
    qq=q/m_**.5;P=wt*I;marks=[100,1000,10000,n-1];ex=torch.empty(n,device=dev,dtype=torch.float64)
    for t in range(n):
        ex[t]=.5*(G6[t]*(P@G6[t])).sum()
        if t in marks:
            Hb=torch.einsum('tik,tjk->ij',G6[:t],G6[:t])/t;Fb=qq[:t].T@qq[:t]/t;L=torch.linalg.cholesky(P);la,Z=torch.linalg.eigh(L.T@Fb@L);la=la.clamp_min(0);M=L@Z;C6=torch.linalg.cholesky(M.T@Hb@M+1e-14*torch.trace(M.T@Hb@M)*I);qa=((FA-nxt[:,None])/(v*m_).sqrt())@M;W_=torch.zeros(400,9,device=dev,dtype=torch.float64);ed=np.unique(np.round(np.r_[1,2,3,4,np.geomspace(5,t,50)]).astype(int))
            for a,b_ in zip((ed[:-1]+ed[1:]-1)/2.,np.diff(ed)):y=qa/(1+a*la);W_+=.5*b_*(y@C6).pow(2).sum(2)/(1+(y*qa).sum(2))
            print('  chance x%g turn %5d: doubt costs %.4f a turn (mean of last 100) | worth of a reading over as many turns again %.4f, its spread between acts at one place %.4f | the critic\'s own spread between those acts %.4f'%(m_,t,ex[max(0,t-100):t+1].mean(),W_.mean(),W_.std(1).mean(),QA.std(1).mean()),flush=True)
        g=P@qq[t];P=P-torch.outer(g,g)/(1+qq[t]@g)

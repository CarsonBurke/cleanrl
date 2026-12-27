# point2.py with new lucks, five random directions a job, the whole slope after the new block (what a plain learner follows), and the news of an OLD block (last 10,000 of the old turns, lived by earlier weights).
# point.py with the shared part taken out: both blocks replace the same oldest turns, so base = the old turns without those (two separate fits), and news = what the block itself adds.
# Do the critic's misses on new turns say which way the acts should go? (the D of T(f)). Fit the stalled critic on the old 50,000 turns; again with 10,000 new ones in place of the oldest, twice, with two separate new blocks A and B.
# News = how the actor's slope moves by the new block (slopes averaged over the last 2,000 updates, to be rid of jitter). Does A's news agree with B's? Does a step along it really pay (16 other lives, watched only)?
# argument 3: spread of the acts in the new blocks, as a multiple of the held law's (1 or 3): an instrument to see whether other acts teach more, not a way of acting.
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
wide=float(sys.argv[3]);r=torch.Generator(dev).manual_seed(31);cand=[at_(f) for f in(.3,.6,1.)]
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
old=X
if sys.argv[5]=='news':
    a_,b_=(roll([w],10,1000,300,s_+10*sd_,wide,True)[0] for s_ in(501,502));A_,B_=a_[1],b_[1];mix=lambda n:torch.cat([old[10000:],n])
    g1,g2,gA,gB=fit(old[10000:]),fit(old[10000:]),fit(mix(A_)),fit(mix(B_));cos=lambda a,b:torch.cosine_similarity(a,b,0).item()
    print('%s spread x%.0f luck %d | new turns pay %.2f | |slope| %.2f, refit jitter %.2f, news of A %.2f, of B %.2f | news of A with news of B (no shared fit) %.3f | with the slope itself %.3f %.3f'%(arm,wide,sd_,a_[0].mean(),g1.norm(),(g1-g2).norm(),(gA-g1).norm(),(gB-g2).norm(),cos(gA-g1,gB-g2),cos(gA-g1,g2),cos(gB-g2,g1)),flush=True)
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
part=sys.argv[5];sc=torch.cat([torch.full_like(v.flatten(),v.std().item()) for v in w.values()]);rg=torch.Generator(dev).manual_seed(7000+sd_)
if part=='news':
    gO=fit(old[10000:40000]);dirs={'slope before':g1,'slope after A':gA,'news of A':gA-g1,'news of B':gB-g2,'news of old block':g1-gO};print('   old block news with news of A %.3f, of B %.3f'%(cos(g1-gO,gA-g2),cos(g1-gO,gB-g2)))
else:dirs={'random %d'%k:torch.randn(len(sc),device=dev,generator=rg)*sc for k in range(5)}
P_=[w]+[step(f*v,.01) for v in dirs.values() for f in(1,-1)];R_=[r for r,_ in roll(P_,16,2500,500,900+sd_)]
for i,n in enumerate(dirs):d=(R_[1+2*i]-R_[2+2*i])/2;print('   half pay along less against: %-18s %+.3f (+-%.3f)'%(n,d.mean(),d.std(ddof=1)/4),' both ways, mean %+.3f'%((R_[1+2*i]+R_[2+2*i])/2-R_[0]).mean())

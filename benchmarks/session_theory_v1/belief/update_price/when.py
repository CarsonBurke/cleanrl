# When does a change made in mid-life show in plain pay? By stretches of turns after it, 16 lives.
# A changed law judged on its OWN turns, the old critic only cancelling luck (Astra): mean of r + H(y) - H(x) - [F(x,a) - E_q F(x,.)], H and F fitted before the change and frozen.
# 16 lives: 300 turns held law, then the change in mid-life. Error of n turns against what that law earns in its last 1000 of 1600 turns.
# Is it the features or the turns? Give the same solve n turns lived with the changed weights (one life, from its start-up on, fresh each time), and ask again what that change is worth. Undiscounted, centred at the NEW law, on top of the critic and from nothing.
# Beside it: the plain mean pay of those n turns less the held law's over the same turns of the same life.
# With the mean pay as its own free term, so that no discount is needed (Astra): r = rho + h(x) - g h(y) + A(x,a). direct_clip.py had none at g=1.
# Truth is that logged by many.py. Ridge by the one-turn error on the last 10,000 turns, never by pay.
# As direct.py, with the act part centred by the CLIPPED law's moments (Astra's audit).
# Astra's direct solve: r = V(x) - g V(y) + A(x,a), A centred at the held acting law, exact in a deterministic body whatever acts were taken. Both heads linear in features, solved at once on the SAME 50,000 turns; no target copy.
# Judged against the real pay of the 11 changes of weights measured by many.py. Ridge picked by the one-turn error on the last 10,000 turns, never by pay.
import sys,copy
src=open('/home/marvin/Documents/repositories/cleanrl/benchmarks/session_theory_v1/belief/update_price/price.py').read().replace('E,T,T0=32,1500,500','E,T,T0=8,1000,300');exec(src[:src.index("S0,r0=live(w)")])
arm=sys.argv[2];K=12;W_=50_000;grid=[.0025,.005,.01,.015,.02,.03,.04,.06,.08,.12]
X=torch.tensor(np.array(np.memmap(P+'life.f32',dtype='f4',mode='r').reshape(-1,44)[at*1000-W_:at*1000]),device=dev);one=gym.make('HalfCheetah-v4',max_episode_steps=10**9);rng=torch.Generator(dev).manual_seed(9)
@torch.no_grad()
def stretch(p,k):
    o=one.reset(seed=5000+k)[0];R_=[]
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
arm2='';r=torch.Generator(dev).manual_seed(31);cand=[at_(f) for f in(.3,.6,1.)]
for k in range(4):
    d={a:torch.randn(v.shape,device=dev,generator=r)*v.std() for a,v in w.items()};e=1e-3
    for _ in range(10):
        with torch.no_grad():rms=(act({a:w[a]+e*d[a] for a in w},S0)-act(w,S0)).pow(2).mean().sqrt().item();e*=np.clip(.04/max(rms,1e-9),.02,50)
    cand+=[{a:w[a]+z*e*d[a] for a in w} for z in(1,-1)]

real=np.array({'price':[.27,.39,.63,-.28,-.89,.02,-.91,-.05,-.02,-1.79,-.31],'small':[-.1,.31,.53,-.25,-1.64,-.75,-.69,-.31,-.24,-1.97,-.16]}[arm])
torch.manual_seed(3);mean,sd=X[:,:18].mean(0),X[:,:18].std(0)+1e-3;s,u,s2,rw=X[:,:18],X[:,18:24],X[:,24:42],X[:,42]
with torch.no_grad():
    z,z2,z0=N.zs(s),N.zs(s2),N.zs(S0);mu,l=functional_call(A,w,(s,z));mu2,l2=functional_call(A,w,(s2,z2));mu0,l0=functional_call(A,w,(S0,z0));ws=(u-mu).std(0);zm,zd=z.mean(0),z.std(0)+1e-4
    PC=torch.linalg.svd(((z-zm)/zd)[::10],full_matrices=False)[2][:48].T;W=torch.randn(18,512,device=dev)*.35;b_=torch.rand(512,device=dev)*6.28;iu=torch.triu_indices(18,18);ia=torch.triu_indices(6,6,device=dev)
    def clipped(m,l):
        m,k=m.double(),l.exp().double();lo,hi=(-1-m)/k,(1-m)/k;c0=torch.special.ndtr;pd=lambda x:torch.exp(-x*x/2)/2.5066282746310002
        P0=c0(hi)-c0(lo);e1=m*P0-k*(pd(hi)-pd(lo));e1_=e1+c0(-hi)-c0(lo)
        e2=(m*m+k*k)*P0-2*m*k*(pd(hi)-pd(lo))-k*k*(hi*pd(hi)-lo*pd(lo))+c0(-hi)+c0(lo);return e1_.float(),(e2-e1_**2).clamp_min(0).float()
    t_=torch.randn(4000,3,device=dev);m_=torch.tensor([.95,-.2,-1.1],device=dev);q__=(m_+.1*t_).clamp(-1,1);print('  moments check',[x.cpu().numpy().round(4) for x in clipped(m_[None],torch.full((1,3),-2.302585,device=dev))],q__.mean(0).cpu().numpy().round(4),q__.var(0).cpu().numpy().round(4))
    def phi(s,z):x=(s-mean)/sd;return torch.cat([torch.ones(len(x),1,device=dev),x,x[:,iu[0]]*x[:,iu[1]],(z-zm)/zd,torch.cos(x@W+b_)],1).double()
    def psi(s,z,a,m,l):
        cm,cv=clipped(m,l);x=(s-mean)/sd;h=(a-cm)/ws;c=torch.cat([torch.ones(len(x),1,device=dev),x,((z-zm)/zd)@PC],1);h2=h[:,ia[0]]*h[:,ia[1]]-(ia[0]==ia[1])*(cv/ws**2)[:,ia[0]]
        return torch.cat([(h[:,:,None]*c[:,None]).flatten(1),(h2[:,:,None]*c[:,None,:19]).flatten(1)],1).double()
    eps=torch.randn(len(S0),6,device=dev)
    def draw(p):
        m,k=functional_call(A,p,(S0,z0));return (m+k.exp()*eps).clamp(-1,1)
    cc=torch.stack([(psi(S0,z0,draw(p),mu0,l0)-psi(S0,z0,draw(w),mu0,l0)).mean(0) for p in cand])
    qb=lambda S,a,zz:Q(S,a,N.zsa(zz,a),zz).mean(1).double()
    q0=np.array([(qb(S0,draw(p),z0)-qb(S0,draw(w),z0)).mean().item() for p in cand]);qa=qb(s,u,z);qn=sum(qb(s2,(mu2+l2.exp()*torch.randn_like(mu2)).clamp(-1,1),z2) for _ in range(4))/4
F1,F2=phi(s,z),phi(s2,z2);Z=psi(s,z,u,mu,l);nf=F1.shape[1];tr=slice(0,40000);te=slice(40000,50000)
say=lambda t,v,x='':print('  %-34s'%t,v.round(2),'right sign %d/11 corr %.2f err %.3f'%((np.sign(v)==np.sign(real)).sum(),np.corrcoef(v,real)[0,1],abs(v-real).mean()),x,flush=True)
print('%dk stall of %s; heads %d + %d'%(at,arm,nf,Z.shape[1]));print('  real'.ljust(37),real);say('critic as it stood',q0)

one=envs[0]
def turns(p,n,seed):
    o=one.reset(seed=seed)[0];R_=[];g=torch.Generator(dev).manual_seed(seed)
    with torch.no_grad():
        for t in range(300+n):
            c_=sense(o[None],circ);x=torch.tensor(c_,device=dev);m,l=functional_call(A,p,(x,N.zs(x)));a=(m+l.exp()*torch.randn(m.shape,device=dev,generator=g)).clamp(-1,1).cpu().numpy();o,r_,*_=one.step(a[0]);R_.append(np.concatenate([c_[0],a[0],sense(o[None],circ)[0],[r_,1.]]))
    return torch.tensor(np.array(R_,'f4')[300:],device=dev)
with torch.no_grad():
    def eq(p,S,zz):
        m,k=functional_call(A,p,(S,zz));return sum(qb(S,(m+g*k.exp()*torch.randn_like(m)).clamp(-1,1),zz) for g in(1,-1) for _ in range(2))/4
    def rows(X_,p):
        a_,b_x,c_=X_[:,:18],X_[:,18:24],X_[:,24:42];y1,y2=N.zs(a_),N.zs(c_);m,k=functional_call(A,p,(a_,y1))
        f=torch.cat([phi(a_,y1)[:,1:]-phi(c_,y2)[:,1:],psi(a_,y1,b_x,m,k)],1);return f,X_[:,42].double(),X_[:,42].double()+eq(p,c_,y2)-qb(a_,b_x,y1)
    def fit(p):
        f,y,yt=rows(X,p);a=f.mean(0);c=(f-a).pow(2).mean(0).sqrt()+1e-9;q=(f-a)/c;return torch.linalg.solve(q.T@q/len(q)+1e-4*torch.eye(q.shape[1],device=dev),q.T@(yt-yt.mean())/len(q))/c
    def rho(p,extra):
        f,y,yt=rows(X,p);W_=torch.ones(len(f),device=dev).double()
        if extra is not None:g=rows(extra,p);f,y,yt=(torch.cat([a,b]) for a,b in zip((f,y,yt),g))
        a=f.mean(0);c=(f-a).pow(2).mean(0).sqrt()+1e-9;q=(f-a)/c;G=q.T@q/len(q)+1e-6*torch.eye(q.shape[1],device=dev);Y=torch.stack([y,yt],1);th=torch.linalg.solve(G,q.T@(Y-Y.mean(0))/len(q));return (Y.mean(0)-(a/c)@th).cpu().numpy()
    E,T=16,1900;envs+=[gym.make('HalfCheetah-v4',max_episode_steps=10**9) for _ in range(E-len(envs))];ez=torch.randn(T,E,6,device=dev)
    def switch(p):
        o=np.stack([e.reset(seed=1000+i)[0] for i,e in enumerate(envs)]);R_=[]
        for t in range(T):
            c_=sense(o,circ);x=torch.tensor(c_,device=dev);m,l=functional_call(A,w if t<300 else p,(x,N.zs(x)));a=(m+l.exp()*ez[t]).clamp(-1,1).cpu().numpy();k=[envs[i].step(a[i]) for i in range(E)];o=np.stack([q_[0] for q_ in k])
            if t>=300:R_.append(np.concatenate([c_,a,sense(o,circ),np.array([[q_[1],1.] for q_ in k])],1))
        return torch.tensor(np.stack(R_).astype('f4'),device=dev)
    for j in(-1,4,9,2,6):
        p=w if j<0 else cand[j];th=fit(p);L_=switch(p);n_=L_.shape[0];x=L_.reshape(-1,44);f,r_,yt=rows(x,p);a_,b_x,y1=x[:,:18],x[:,18:24],N.zs(x[:,:18])
        vx=eq(p,a_,y1);actp=(qb(a_,b_x,y1)-vx)+f[:,nf-1:]@th[nf-1:];endp=(yt+qb(a_,b_x,y1)-r_-vx)-f[:,:nf-1]@th[:nf-1]
        sh=lambda v:v.view(n_,E);r_,actp,endp=sh(r_),sh(actp),sh(endp);end=r_[600:].mean(0);tr_=end.mean()
        if j<0:h_=r_;continue
        o_=[];d=(r_-h_)
        for a0,b0 in((0,25),(25,100),(100,200),(200,400),(400,800),(800,1600)):
            v=d[a0:b0].mean(0);o_.append('%d-%d %+.2f (+-%.2f)'%(a0,b0,v.mean(),v.std()/E**.5))
        c1=d[:100].mean(0);c4=d[:400].mean(0);print('  change %d in the end %+.2f |'%(j,d[600:].mean()),' | '.join(o_),'| lives whose first 100 turns have the right sign %d/16, first 400 %d/16'%(((c1*d[600:].mean())>0).sum(),((c4*d[600:].mean())>0).sum()),flush=True)

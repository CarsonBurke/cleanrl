# mend.py with the noise taken where it arises: the slope's noise is the critic's own one-turn error on lived turns, which in a body without chance could be nought. So fit that error itself: r - (Q(x,a) - V(y)) = rho + h(x) - h(y) + A(x,a), one least-squares solve on the 50,000 old turns, before the lives it is used on. Ridge by the error on the last 10,000 of them.
# Can lived pay mend the critic's slope? Slope of the pay along a direction = critic's pull at lived places + mean of S d, S the score of the acts so far along it, d = r + V(y) - Q(x,a) (Astra: right in the mean over whole lives however bad the critic).
# S over the last K turns only (K = 1 to 1000; the whole of it has noise that doesn't fall with the length of life). Held weights, 16 lives of 12,000 turns: pooled, and what one life alone could tell. True: half the pay along less against, acts moved .01, 16 other lives.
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

def fit(n):
    G=[]
    refit(w,n)
    for _ in range(40):refit(w,50);G.append(slope())
    return torch.stack(G).mean(0)
g=fit(3000);sc=torch.cat([torch.full_like(v.flatten(),v.std().item()) for v in w.values()]);rg=torch.Generator(dev).manual_seed(8000+sd_)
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

qb=lambda S,a,zz:Q(S,a,N.zsa(zz,a),zz).mean(1).double()
with torch.no_grad():
    def ev(S,zz,p=w):
        m,k=functional_call(A,p,(S,zz));return sum(qb(S,(m+f*k.exp()*d_).clamp(-1,1),zz) for d_ in [torch.randn_like(m) for _ in range(8)] for f in(1,-1))/16
    f_=torch.cat([phi(s,z)[:,1:]-phi(s2,z2)[:,1:],psi(s,z,u,mu,l)],1);nh=phi(s[:2],z[:2]).shape[1]-1;yt=rw.double()+ev(s2,z2)-qb(s,u,z)
    def solve(I,lam):
        f,y=f_[I],yt[I];a=f.mean(0);c=(f-a).pow(2).mean(0).sqrt()+1e-9;q_=(f-a)/c;return torch.linalg.solve(q_.T@q_/len(q_)+lam*torch.eye(q_.shape[1],device=dev),q_.T@(y-y.mean())/len(q_))/c
    lams=(1e-5,1e-4,1e-3,1e-2);er=[(yt[40000:]-f_[40000:]@solve(slice(0,40000),k)).std().item() for k in lams];lam=lams[int(np.argmin(er))];th=solve(slice(0,50000),lam)
    print('  one-turn error on the last 10,000 old turns: %.2f before, by ridge'%yt[40000:].std(),np.round(er,2),'; pay itself %.2f'%rw[40000:].std())
del f_
U={'slope':g};U.update({'random %d'%k:torch.randn(len(sc),device=dev,generator=rg)*sc for k in range(5)});n_=len(U);mode=int(sys.argv[6])
Pp,Pm=[step(v,.01) for v in U.values()],[step(-v,.01) for v in U.values()]
E,TT=16,12000;r_=torch.Generator(dev).manual_seed(60+sd_);o=np.stack([envs[i].reset(seed=7000+100*sd_+i)[0] for i in range(E)]);S,EP,AC,RW=[],[],[],[]
with torch.no_grad():
    for t in range(TT+301):
        x=torch.tensor(sense(o,circ),device=dev);m,l=functional_call(A,w,(x,N.zs(x)));n=torch.randn(m.shape,device=dev,generator=r_);a=(m+l.exp()*n).clamp(-1,1);an=a.cpu().numpy();z=[envs[i].step(an[i]) for i in range(E)];o=np.stack([f[0] for f in z])
        if t>=300:S.append(x);EP.append(n);AC.append(a);RW.append([f[1] for f in z])
    S,EP,AC=torch.stack(S),torch.stack(EP),torch.stack(AC);RW=torch.tensor(np.array(RW),device=dev).double();V=torch.zeros(TT+1,E,device=dev).double();QQ=V.clone();pull=torch.zeros(n_,TT+1,E,device=dev).double();B=pull.clone();HX=V.clone();AX=V.clone()
    for t in range(0,TT+1,500):
        x=S[t:t+500].reshape(-1,18);z=N.zs(x);m,l=functional_call(A,w,(x,z));e_=EP[t:t+500].reshape(-1,6);a=AC[t:t+500].reshape(-1,6);sh=lambda v:v.double().view(-1,E);D=[torch.randn_like(m) for _ in range(8)]
        val=lambda m,l:sum(Q(x,(k:=(m+l.exp()*f*d).clamp(-1,1)),N.zsa(z,k),z).mean(1) for d in D for f in(1,-1))/16
        V[t:t+500]=sh(val(m,l));QQ[t:t+500]=sh(Q(x,a,N.zsa(z,a),z).mean(1))
        HX[t:t+500]=sh(phi(x,z)[:,1:]@th[:nh]);AX[t:t+500]=sh(psi(x,z,a,m,l)@th[nh:]);ap=lambda m1,l1:sum(psi(x,z,(m1+l1.exp()*f*k).clamp(-1,1),m,l)@th[nh:] for k in D[:3] for f in(1,-1))/6
        for j in range(n_):
            m1,l1=functional_call(A,Pp[j],(x,z));m2,l2=functional_call(A,Pm[j],(x,z));dm,dl=(m1-m2)/2,(l1-l2)/2;pull[j,t:t+500]=sh((val(m1,l1)-val(m2,l2))/2)+(sh(ap(m1,l1)-ap(m2,l2))/2 if mode else 0);B[j,t:t+500]=sh((e_*dm/l.exp()).sum(1)+((e_**2-1)*dl).sum(1))
d=RW[:-1]+V[1:]-QQ[:-1]
if mode:d=d-(HX[:-1]-HX[1:])-AX[:-1]
d=d-d.mean(0);B=B[:,:-1];pull=pull[:,:-1].mean(1);c=torch.cat([torch.zeros(n_,1,E,device=dev).double(),B.cumsum(1)],1);R_=[r for r,_ in roll([p for q_ in zip(Pp,Pm) for p in q_],16,2500,500,900+sd_)];T_r=np.array([(R_[2*i]-R_[2*i+1]).mean()/2 for i in range(n_)]);T_e=np.array([(R_[2*i]-R_[2*i+1]).std(ddof=1)/8 for i in range(n_)])
print('fitted' if mode else 'plain','median |d| %.2f, 99th in 100 %.2f'%(d.abs().median(),d.abs().flatten()[::7].quantile(.99)));print('%s luck %d held law earns %.2f | sd of d %.2f, of pay %.2f | score a turn rms'%(arm,sd_,RW.mean(),d.std(),RW.std()),B.pow(2).mean((1,2)).sqrt().cpu().numpy().round(2));f=lambda v:np.asarray(v).round(3)
print('  directions',list(U));print('  true        ',f(T_r),'+-',f(T_e));print('  critic pull ',f(pull.mean(1).cpu()),'mean miss %.3f'%abs(pull.mean(1).cpu().numpy()-T_r).mean())
for K in(1,10,30,100,300,1000):
    i=torch.arange(TT,device=dev);W=c[:,1:]-c[:,(i+1-K).clamp_min(0)];y=(W*d).mean(1);tot=(pull+y).cpu().numpy();print('  K %4d: mended'%K,f(tot.mean(1)),'+-',f(tot.std(1,ddof=1)/4),'mean miss %.3f | one life: noise %.3f, mean miss %.3f, right sign %.0f%%'%(abs(tot.mean(1)-T_r).mean(),tot.std(1,ddof=1).mean(),abs(tot-T_r[:,None]).mean(),100*(np.sign(tot)==np.sign(T_r)[:,None]).mean()))

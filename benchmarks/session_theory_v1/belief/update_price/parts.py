# mend.py's noise taken apart (Astra): sum W d = sum W(r - A) - sum b V + sum b_(t-K) V + end. Which part makes it, and do other cuts keep the critic's mistakes cancelling? faded = mean of boxes 1..K. Means taken from the other lives.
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
U={'slope':g};U.update({'random %d'%k:torch.randn(len(sc),device=dev,generator=rg)*sc for k in range(5)});n_=len(U)
Pp,Pm=[step(v,.01) for v in U.values()],[step(-v,.01) for v in U.values()]
E,TT=16,12000;r_=torch.Generator(dev).manual_seed(60+sd_);o=np.stack([envs[i].reset(seed=7000+100*sd_+i)[0] for i in range(E)]);S,EP,AC,RW=[],[],[],[]
with torch.no_grad():
    for t in range(TT+301):
        x=torch.tensor(sense(o,circ),device=dev);m,l=functional_call(A,w,(x,N.zs(x)));n=torch.randn(m.shape,device=dev,generator=r_);a=(m+l.exp()*n).clamp(-1,1);an=a.cpu().numpy();z=[envs[i].step(an[i]) for i in range(E)];o=np.stack([f[0] for f in z])
        if t>=300:S.append(x);EP.append(n);AC.append(a);RW.append([f[1] for f in z])
    S,EP,AC=torch.stack(S),torch.stack(EP),torch.stack(AC);RW=torch.tensor(np.array(RW),device=dev).double();V=torch.zeros(TT+1,E,device=dev).double();QQ=V.clone();pull=torch.zeros(n_,TT+1,E,device=dev).double();B=pull.clone()
    for t in range(0,TT+1,500):
        x=S[t:t+500].reshape(-1,18);z=N.zs(x);m,l=functional_call(A,w,(x,z));e_=EP[t:t+500].reshape(-1,6);a=AC[t:t+500].reshape(-1,6);sh=lambda v:v.double().view(-1,E);D=[torch.randn_like(m) for _ in range(8)]
        val=lambda m,l:sum(Q(x,(k:=(m+l.exp()*f*d).clamp(-1,1)),N.zsa(z,k),z).mean(1) for d in D for f in(1,-1))/16
        V[t:t+500]=sh(val(m,l));QQ[t:t+500]=sh(Q(x,a,N.zsa(z,a),z).mean(1))
        for j in range(n_):
            m1,l1=functional_call(A,Pp[j],(x,z));m2,l2=functional_call(A,Pm[j],(x,z));dm,dl=(m1-m2)/2,(l1-l2)/2;pull[j,t:t+500]=sh((val(m1,l1)-val(m2,l2))/2);B[j,t:t+500]=sh((e_*dm/l.exp()).sum(1)+((e_**2-1)*dl).sum(1))
r=RW[:-1];oth=lambda v:v-((v.mean(0).sum()-v.mean(0))/(E-1));A_=QQ[:-1]-V[:-1];V0=V-((V.mean(0).sum()-V.mean(0))/(E-1));B=B[:,:-1];pl=pull[:,:-1].mean(1);rc=oth(r);Ac=oth(A_)
R_=[k for k,_ in roll([p for q_ in zip(Pp,Pm) for p in q_],16,2500,500,900+sd_)];T_r=np.array([(R_[2*i]-R_[2*i+1]).mean()/2 for i in range(n_)]);f=lambda v:np.asarray(v).round(3)
c=torch.cat([torch.zeros(n_,1,E,device=dev).double(),B.cumsum(1)],1);cc=torch.cat([torch.zeros(n_,1,E,device=dev).double(),c.cumsum(1)],1);i=torch.arange(TT,device=dev)
print('%s luck %d | sd over turns: pay %.2f, act part of critic %.2f, value %.2f, value less its next %.2f, d %.2f | true'%(arm,sd_,r.std(),A_.std(),V.std(),(V[1:]-V[:-1]).std(),(r+V[1:]-QQ[:-1]).std()),f(T_r),'| critic pull',f(pl.mean(1).cpu()))
def show(n,y):y=y.cpu().numpy();return '%s noise %.3f miss %.3f sign %.0f%%'%(n,y.std(1,ddof=1).mean(),abs(y.mean(1)-T_r).mean(),100*(np.sign(y)==np.sign(T_r)[:,None]).mean())
for K in(10,30,100):
    lo=(i+1-K).clamp_min(0);W=c[:,1:]-c[:,lo];lag=torch.cat([torch.zeros(n_,K,E,device=dev).double(),B[:,:-K]],1);l1=(i-K).clamp_min(-1)+1
    # taper: mean of boxes 1..K: W_t = sum_j<K (1-j/K) b_(t-j) = c_(t+1) - mean of c over the K before it
    Wt=c[:,1:]-(cc[:,1:-1]-cc[:,lo])/K-0*W
    m=lambda v:v.mean(1);parts={'pay':m(W*rc),'act part':m(-W*Ac),'value now':m(-B*V0[:-1]),'value K later':m(lag*V0[:-1]),'end':W[:,-1]*V0[-1]/TT};Z=sum(parts.values());chk=m(W*(rc-Ac+V0[1:]-V0[:-1]))
    cv=lambda a,b:((a-a.mean(1,keepdim=True))*(b-b.mean(1,keepdim=True))).sum(1)/(E-1)
    print('  K %3d: identity off by %.1e | share of the variance: '%(K,(Z-chk).abs().max())+', '.join('%s %+.2f'%(n,((2*cv(Z,x)-cv(x,x))/cv(Z,Z)).median()) for n,x in parts.items())+' | sd alone: '+', '.join('%s %.2f'%(n,x.std(1).mean()) for n,x in parts.items()))
    print('     '+' | '.join([show('box',pl+Z),show('faded',pl+m(Wt*(rc-Ac+V0[1:]-V0[:-1]))),show('no value at all',pl+parts['pay']+parts['act part']),show('value as baseline only',pl+parts['pay']+parts['act part']+parts['value now']),show('pay alone',parts['pay']),show('faded pay alone',m(Wt*rc))]))

# scale.py's doubt: fitted b and lived sums disagree on the slope. Y_t = X_t+..+X_{t-J} + b(x_{t-J}): the error of the fitted b fades with J. And h = v+u, u fitted by average-pay TD on the other 8 lives, against the noise. Where the noise sits: lives, rows.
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


E_=16;TT=6000;M=64;
import os
fn='/var/tmp/oab/leak/lives_%s_%d.pt'%(arm,sd_)
if not os.path.exists(fn):S,AC,_,RW=lives(E_,TT,71+sd_);torch.save((S,AC,RW),fn)
else:S,AC,RW=torch.load(fn,map_location=dev)
def parts(x,a):
    z=N.zs(x)
    with torch.no_grad():m,l=functional_call(A,w,(x,z));m=m.clamp(-1,1);n=torch.randn(M,*m.shape,device=dev,generator=g_);aa=(functional_call(A,w,(x,z))[0]+l.exp()*n).clamp(-1,1)
    mm=m.clone().requires_grad_(True);q0=Q(x,mm,N.zsa(z,mm),z).mean(1);g=torch.autograd.grad(q0.sum(),mm)[0];q0=q0.detach()
    with torch.no_grad():
        f=lambda u:Q(x,u,N.zsa(z,u),z).mean(1)-q0
        L=torch.stack([(g*(u-m)).sum(1) for u in aa]);F=torch.stack([f(u) for u in aa]);La=(g*(a-m)).sum(1)
        return torch.stack([La-L.mean(0),f(a)-La-(F-L).mean(0)],1),q0+F.mean(0),g.pow(2).sum(1),(a-m).pow(2).mean(1)
O=[parts(S[t],AC[t]) for t in range(len(S))];XX,Vv,gg,nz=[torch.stack([o[k] for o in O]).double() for k in range(4)]
Tn=len(S)-1;XX=XX[:Tn];r_=RW[:Tn].double();dv=Vv[1:]-Vv[:-1];grp=(gg[:Tn]>gg.median()).double()
print('%s luck %d | pay %.2f | act noise rms %.3f | sizes of the parts: slope %.4f bend %.4f | corr %.2f | unexplained turn r-rho+v\'-v: %.3f'%(arm,sd_,r_.mean(),nz.mean().sqrt(),*XX.flatten(0,1).std(0),torch.corrcoef(XX.flatten(0,1).T)[0,1],(r_-r_.mean()+dv).std()),flush=True)

d0=r_-r_.mean()+dv;q_=torch.quantile(d0.flatten()[::2].abs(),torch.tensor([.5,.9,.99,.999],device=dev).double());top_=d0.pow(2).flatten().sort(descending=True)[0]
print('   |unexplained| at 50/90/99/99.9%%: %s | share of its square in the top 0.1%% of rows %.2f | pay by life %s'%(' '.join('%.2f'%z for z in q_),top_[:len(top_)//1000].sum()/top_.sum(),' '.join('%.1f'%z for z in r_.mean(0))),flush=True)
Z4=torch.cat([XX*(1-grp[...,None]),XX*grp[...,None]],2);s4=Z4.flatten(0,1).std(0);mu,sg=S.flatten(0,1).mean(0),S.flatten(0,1).std(0).clamp_min(1e-3);N_=((S-mu)/sg)
def net(k):return torch.nn.Sequential(torch.nn.Linear(18,256),torch.nn.ReLU(),torch.nn.Linear(256,256),torch.nn.ReLU(),torch.nn.Linear(256,k)).to(dev)
torch.manual_seed(5+sd_);bh=torch.zeros_like(Z4);uh=torch.zeros(Tn+1,E_,device=dev).double();sd0=d0.std()
for half in(0,1):
    a_=[e for e in range(E_) if e%2==half];te=[e for e in range(E_) if e%2!=half];x=N_[:Tn,a_].flatten(0,1);x2=N_[1:,a_].flatten(0,1);c=(Z4[:,a_]/s4).flatten(0,1).float();c2=(d0[:,a_]/sd0).flatten().float()
    B,U=net(4),net(1);tB,tU=copy.deepcopy(B),copy.deepcopy(U);op=torch.optim.Adam([*B.parameters(),*U.parameters()],3e-4,fused=True)
    for it in range(12000):
        i=torch.randint(0,len(x),(1024,),device=dev)
        with torch.no_grad():y=tB(x[i]);y=y-y.mean(0)+c[i];y2=tU(x2[i])[:,0];y2=y2-y2.mean()+c2[i]
        loss=(B(x2[i])-y).pow(2).mean()+(U(x[i])[:,0]-y2).pow(2).mean();op.zero_grad();loss.backward();op.step()
        with torch.no_grad():torch._foreach_lerp_([*tB.parameters(),*tU.parameters()],[*B.parameters(),*U.parameters()],.005)
    with torch.no_grad():o=tB(N_[:Tn,te]).double()*s4;bh[:,te]=o-o.mean((0,1));uh[:,te]=tU(N_[:,te])[...,0].double()*sd0
d1=d0+uh[1:]-uh[:-1]
def solve(Z,Y,d):
    num=torch.einsum('tek,te->ek',Y,d-d.mean());den=torch.einsum('tek,tej->ekj',Y,Z);al=torch.linalg.solve(den.sum(0),num.sum(0));jk=torch.stack([torch.linalg.solve(den.sum(0)-den[e],num.sum(0)-num[e]) for e in range(E_)]);return al,((E_-1)/E_*(jk-jk.mean(0)).pow(2).sum(0)).sqrt()
def tr(Z,J,b):
    c=torch.cat([torch.zeros_like(Z[:1]),Z.cumsum(0)]);i=torch.arange(Tn,device=dev);k=(i-J).clamp_min(0);return c[i+1]-c[k]+b[k]
print('   unexplained turn with the critic value %.3f, with the refitted one %.3f (middle half: %.3f, %.3f)'%(d0.std(),d1.std(),d0.abs().median(),d1.abs().median()))
print('   columns: flat places slope, bend | steep places slope, bend')
for nd,d in(('critic v',d0),('refit v ',d1)):
    for nb,b in(('no b',0*bh),('with b',bh)):
        for J in(0,3,10,30,100):
            a,se=solve(Z4,tr(Z4,J,b),d);print('   %s %-6s last %-3d '%(nd,nb,J)+' | '.join('%+.2f +- %.2f'%(x,y) for x,y in zip(a,se)),flush=True)

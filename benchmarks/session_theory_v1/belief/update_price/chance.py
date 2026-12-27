# What the chance in the acts already lived tells about where a change would take the body (second-order term from Astra, no features fitted, no other body):
# gain = E C(x) + sum over lags of E[b_i (C(x_j) + (1-g) V(x_j))], b_i the score of the act lived at i along the change, C the stalled critic's finite price of the change at x_j, V its value. Held law, turns lived by it only.
# 16 lives of 12,000 turns: each alone (what one life can tell), and all pooled (is the term there at all).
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
near=int(sys.argv[3]);lr=float(sys.argv[5]);r=torch.Generator(dev).manual_seed(31);cand=[at_(f) for f in(.3,.6,1.)]
for k in range(4):
    d={a:torch.randn(v.shape,device=dev,generator=r)*v.std() for a,v in w.items()};e=1e-3
    for _ in range(10):
        with torch.no_grad():rms=(act({a:w[a]+e*d[a] for a in w},S0)-act(w,S0)).pow(2).mean().sqrt().item();e*=np.clip(.04/max(rms,1e-9),.02,50)
    cand+=[{a:w[a]+z*e*d[a] for a in w} for z in(1,-1)]
eps=torch.randn(1000,6,device=dev);
real=np.array({'price':[.27,.39,.63,-.28,-.89,.02,-.91,-.05,-.02,-1.79,-.31],'small':[-.1,.31,.53,-.25,-1.64,-.75,-.69,-.31,-.24,-1.97,-.16]}[arm])
E,TT,T0=16,12300,300;envs+=[gym.make('HalfCheetah-v4',max_episode_steps=10**9) for _ in range(E-len(envs))];g_=torch.Generator(dev).manual_seed(5)
o=np.stack([e.reset(seed=3000+i)[0] for i,e in enumerate(envs)]);S,EP,RW=[],[],[]
with torch.no_grad():
    for t in range(TT):
        x=torch.tensor(sense(o,circ),device=dev);m,l=functional_call(A,w,(x,N.zs(x)));n=torch.randn(m.shape,device=dev,generator=g_);a=(m+l.exp()*n).clamp(-1,1).cpu().numpy()
        z=[f for k in pool.map(lambda I:[envs[i].step(a[i]) for i in I],(range(0,8),range(8,16))) for f in k];o=np.stack([f[0] for f in z])
        if t>=T0:S.append(x);EP.append(n);RW.append([f[1] for f in z])
    S,EP=torch.stack(S),torch.stack(EP);RW=torch.tensor(np.array(RW),device=dev).double();n_=len(S);C=torch.zeros(11,n_,E,device=dev).double();B=C.clone();V=torch.zeros(n_,E,device=dev).double()
    for t in range(0,n_,500):
        x=S[t:t+500].reshape(-1,18);z=N.zs(x);m,l=functional_call(A,w,(x,z));e_=EP[t:t+500].reshape(-1,6);D=[torch.randn_like(m) for _ in range(4)]
        val=lambda m,l:sum(Q(x,(k:=(m+l.exp()*f*d).clamp(-1,1)),N.zsa(z,k),z).mean(1) for d in D for f in(1,-1))/8
        v0=val(m,l);V[t:t+500]=v0.view(-1,E)
        for j,p in enumerate(cand):m1,l1=functional_call(A,p,(x,z));C[j,t:t+500]=(val(m1,l1)-v0).view(-1,E);B[j,t:t+500]=((e_*(m1-m)/l.exp()).sum(1)+((e_**2-1)*(l1-l)).sum(1)).view(-1,E)
def shift(Y,L):
    Y=Y-Y.mean(1,keepdim=True);c=torch.cat([torch.zeros_like(Y[:,:1]),Y.cumsum(1)],1);k=n_-L;return (B[:,:k]*(c[:,L+1:n_+1][:,:k]-c[:,1:k+1])).mean(1)
say=lambda t,v:print('  %-30s'%t,v.round(2),'right sign %d/11 corr %.2f err %.3f'%((np.sign(v)==np.sign(real)).sum(),np.corrcoef(v,real)[0,1],abs(v-real).mean()),flush=True)
print('%dk stall of %s; held law earns %.2f; score a turn rms'%(at,arm,RW.mean()),B.pow(2).mean((1,2)).sqrt().cpu().numpy().round(2),'spread of price over turns',C.std((1,2)).cpu().numpy().round(2));print('  real'.ljust(33),real)
first=C.mean(1);say('price on lived states',first.mean(1).cpu().numpy())
for L in(25,100,400):
    c_,v_,r_=shift(C,L),shift(.01*V[None].expand(11,-1,-1),L),shift(RW[None].expand(11,-1,-1),L)
    for t,y in(('+ C',first+c_),('+ C + (1-g)V',first+c_+v_),('pay alone, first order',r_+(B*(RW-RW.mean(0))).mean(1))):
        y=y.cpu().numpy();say('%d turns on: %s'%(L,t),y.mean(1));print('      error of the pooled mean',(y.std(1,ddof=1)/E**.5).round(2),'| one life alone: mean err %.2f, right sign %.0f%%'%(abs(y-real[:,None]).mean(),100*(np.sign(y)==np.sign(real)[:,None]).mean()))

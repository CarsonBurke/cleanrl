# What heals a loss after one update (twin.py)? From weights changed for the worse, one next update made in five ways. True pay of 8 other lives.
# learnt: live 1000 turns there, refit, priced step (as twin.py) | no refit: same turns, stalled critic as it stood | not lived: critic refitted on the unchanged twin's turns, priced step at the changed weights on the twin's states | twin's step: the unchanged twin's own step added | random: a random direction, same size as the learnt step.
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
ch=int(sys.argv[3]);r=torch.Generator(dev).manual_seed(31);cand=[at_(f) for f in(.3,.6,1.)]
for k in range(4):
    d={a:torch.randn(v.shape,device=dev,generator=r)*v.std() for a,v in w.items()};e=1e-3
    for _ in range(10):
        with torch.no_grad():rms=(act({a:w[a]+e*d[a] for a in w},S0)-act(w,S0)).pow(2).mean().sqrt().item();e*=np.clip(.04/max(rms,1e-9),.02,50)
    cand+=[{a:w[a]+z*e*d[a] for a in w} for z in(1,-1)]
eps=torch.randn(1000,6,device=dev);sd_=int(sys.argv[4])
envs=envs[:8];E,T,T0=8,1000,300;noise=torch.randn(T,E,6,device=dev,generator=torch.Generator(dev).manual_seed(77));pay=lambda p:live(p)[1].mean()
snap=lambda:(copy.deepcopy(Q.state_dict()),copy.deepcopy(T_.state_dict()),copy.deepcopy(opt.state_dict()),rng.get_state())
def back(z):Q.load_state_dict(z[0]);T_.load_state_dict(z[1]);opt.load_state_dict(copy.deepcopy(z[2]));rng.set_state(z[3])
def scale(w,d,size,S):
    e=1e-6/max(b.abs().max().item() for b in d.values())
    with torch.no_grad():
        for _ in range(8):
            rms=(act({a:w[a]+e*d[a] for a in w},S)-act(w,S)).pow(2).mean().sqrt().item();e*=np.clip(size/max(rms,1e-9),.02,50)
    return e
def step(w,S):
    p={a:b.clone().requires_grad_(True) for a,b in w.items()};g=dict(zip(p,torch.autograd.grad(q(p,S).mean(),list(p.values()))));best=(0.,0.,0.,g)
    for d in(g,{a:b.sign() for a,b in g.items()}):
        for size in grid:
            e=scale(w,d,size,S)
            with torch.no_grad():z=(q({a:w[a]+e*d[a] for a in w},S).mean()-q(w,S).mean()).item()
            if z>best[0]:best=(z,size,e,d)
    z,size,e,d=best;return {a:e*d[a] for a in w},size
add=lambda a,b:{k:a[k]+b[k] for k in a};X0=X;z0=snap();r2=torch.Generator(dev).manual_seed(500+sd_)
x=stretch(w,0);X=torch.cat([X0[1000:],x]);SC=x[:,:18];refit(w,1200);zC=snap();dC,_=step(w,SC);print(arm,sd_,'unchanged %.2f, after its step %.2f'%(pay(w),pay(add(w,dC))),flush=True)
for ch in(4,9,6):
    v=cand[ch];out=[pay(v)]
    back(zC);X=torch.cat([X0[1000:],x]);out_nl=pay(add(v,step(v,SC)[0]))
    back(z0);y=stretch(v,0);S=y[:,:18];nr=pay(add(v,step(v,S)[0]))
    X=torch.cat([X0[1000:],y]);refit(v,1200);d,size=step(v,S);le=pay(add(v,d))
    n={a:torch.randn(b.shape,device=dev,generator=r2)*b.std() for a,b in v.items()};e=scale(v,n,max(size,.005),S);ra=[pay({a:v[a]+f*e*n[a] for a in v}) for f in(1,-1)]
    print('  change',ch,'at %.2f | learnt %.2f (size %.4f) | no refit %.2f | not lived %.2f | twins step %.2f | random %.2f %.2f'%(out[0],le,size,nr,out_nl,pay(add(v,dC)),*ra),flush=True)

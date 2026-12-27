# Where does the critic lose the cost of a change whose sign is drawn afresh every turn? Same split as split.py; the new law is a fair coin between the change and its mirror.
# Where does the critic miss the rise? Real gain = its price on old states + what moved states add to that price + (1-g) move in its value + its mean one-turn mistake on the new turns less that on the old.
# From stalled weights straight to better ones found in another run: does pay dip on the way, and does the critic (refitted on the stalled life only) see the rise?
# Is the stall a bounce across a ridge? Then updates in a row point against each other and the mean of the lived weights pays more than they do.
# Many priced updates in a row in ONE life: refit the critic on what was lived, step along its slope as far as its finite change on the last stretch keeps rising, live 1000 turns, again.
# arms: price | double (twice the priced step) | small (acts moved .01 whatever the price says). True pay (16 separate lives) is only watched, never used.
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
w=B_['last'];b=C_['mean'];X=B_['X'];Q.load_state_dict(B_['Q']);T_.load_state_dict(B_['T']);x=stretch(w,99);X=torch.cat([X[1000:],x]);refit(w,3000);S0=x[:,:18]
E,T,T0=8,1500,500;noise=torch.randn(T,E,6,device=dev)
at_=lambda f:{a:w[a]+f*(b[a]-w[a]) for a in w}
def lived(p,flip=False):
    o=np.stack([e.reset(seed=1000+i)[0] for i,e in enumerate(envs)]);r_=[]
    with torch.no_grad():
        for t in range(T):
            s=sense(o,circ);x=torch.tensor(s,device=dev);m,l=functional_call(A,p,(x,N.zs(x)));m=(m if not flip else (lambda k:k+(k-m)*0+(m-k)*torch.tensor(FL[t],device=dev)[:,None])(functional_call(A,w,(x,N.zs(x)))[0]));a=(m+l.exp()*noise[t]).clamp(-1,1).cpu().numpy();z=[envs[i].step(a[i]) for i in range(E)];o=np.stack([k[0] for k in z])
            if t>=T0:r_.append(np.concatenate([s,a,sense(o,circ),np.array([[k[1]] for k in z])],1))
    return torch.tensor(np.concatenate(r_).astype('f4'),device=dev)
eps=torch.randn((T-T0)*E,6,device=dev)
def V(p,s):
    zs=N.zs(s);m,l=functional_call(A,p,(s,zs));return sum(Q(s,(a:=(m+l.exp()*torch.randn_like(m)).clamp(-1,1)),N.zsa(zs,a),zs).mean(1) for _ in range(8))/8
def miss(x):
    s,u,s2,r_=x[:,:18],x[:,18:24],x[:,24:42],x[:,42];zs=N.zs(s);return (r_+.99*V(w,s2)-Q(s,u,N.zsa(zs,u),zs).mean(1)).mean().item()
envs+=[gym.make('HalfCheetah-v4',max_episode_steps=10**9) for _ in range(8)];E,T,T0=16,1200,300;noise=torch.randn(T,E,6,device=dev);FL=np.random.default_rng(5).choice([1.,-1.],(T,E)).astype('f4');r=torch.Generator(dev).manual_seed(31)
def VV(p,s):  # value of acting by the coin law for one turn, held law after
    zs=N.zs(s);m,l=functional_call(A,w,(s,zs));d_=functional_call(A,p,(s,zs))[0]-m;t=0
    for _ in range(8):
        n_=torch.randn_like(m)
        for z in(1,-1):a=(m+z*d_+l.exp()*n_).clamp(-1,1);t=t+Q(s,a,N.zsa(zs,a),zs).mean(1)/16
    return t
with torch.no_grad():o_=lived(w);m0=miss(o_);v0=VV(w,o_[:,:18]).mean().item();print('%dk stall of %s'%(at,arm))
for k in range(4):
    d={a:torch.randn(v.shape,device=dev,generator=r)*v.std() for a,v in w.items()};e=1e-3
    for _ in range(10):
        with torch.no_grad():rms=(act({a:w[a]+e*d[a] for a in w},S0)-act(w,S0)).pow(2).mean().sqrt().item();e*=np.clip(.04/max(rms,1e-9),.02,50)
    if k not in(0,3):continue
    p={a:w[a]+e*d[a] for a in w}
    with torch.no_grad():
        n=lived(p,True);A0=VV(p,o_[:,:18]).mean().item()-v0;v1=VV(w,n[:,:18]).mean().item();A1=VV(p,n[:,:18]).mean().item()-v1;dv=.01*(v1-v0);mm=miss(n)-m0
        print('  direction %d fresh sign: real %+.3f = price on old states %+.3f, states move that by %+.3f, value moves %+.3f, critic mistaken on new turns %+.3f | sum %+.3f'%(k,(n[:,42].mean()-o_[:,42].mean()).item(),A0,A1-A0,dv,mm,A1+dv+mm),flush=True)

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
W=[w];true=[live(w)[1].mean()];told=[];sizes=[]
for k in range(K):
    x=stretch(w,k);X=torch.cat([X[1000:],x]);refit(w,4000 if k==0 else 1200);S0=x[:,:18]
    p={a:b.clone().requires_grad_(True) for a,b in w.items()};g=dict(zip(p,torch.autograd.grad(q(p,S0).mean(),list(p.values()))));best=(0.,0.,0.,g);small=None
    for d in(g,{a:b.sign() for a,b in g.items()}):
        e=1e-6/max(b.abs().max().item() for b in d.values())
        for size in grid:
            with torch.no_grad():
                for _ in range(8):
                    rms=(act({a:w[a]+e*d[a] for a in w},S0)-act(w,S0)).pow(2).mean().sqrt().item();e*=np.clip(size/max(rms,1e-9),.02,50)
                z=(q({a:w[a]+e*d[a] for a in w},S0).mean()-q(w,S0).mean()).item()
            if size==.01 and(small is None or z>small[0]):small=(z,size,e,d)
            if z>best[0]:best=(z,size,e,d)
    z,size,e,d=small if arm=='small' else best;m=2 if arm=='double' else 1
    w={a:w[a]+m*e*d[a] for a in w};W.append(w);told.append(z);sizes.append(m*size)
    if k%2==1:true.append(live(w)[1].mean())
U=[torch.cat([(b[a]-c_[a]).flatten() for a in b]) for c_,b in zip(W,W[1:])];cs=lambda x,y:(x@y/x.norm()/y.norm()).item()
with torch.no_grad():F_=[act(a,S0).flatten() for a in W]
V=[b-a for a,b in zip(F_,F_[1:])]
print('%dk %s pay after 0,2,4..'%(at,arm),np.round(true,2));print('  cosine of updates in a row, weights',[round(cs(a,b),2) for a,b in zip(U,U[1:])]);print('  the same, acts            ',[round(cs(a,b),2) for a,b in zip(V,V[1:])])
for lo in(4,7):
    m={a:torch.stack([x[a] for x in W[lo:]]).mean(0) for a in w};z=live(m)[1];pe=[live(x)[1] for x in W[lo::2]]
    print('  mean of weights %d-%d pays %.2f (between lives %.2f) | those weights themselves'%(lo,K,z.mean(),z.std()),[round(x.mean(),2) for x in pe],'between lives',[round(x.std(),2) for x in pe])

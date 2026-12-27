# Is the slowness the target copy's lag? The same with the copy following at rate argv[5].
# The same with the critic's level left free: the mean one-turn mistake is taken as part of pay's own mean and not chased (average-pay form).
# Does more fitting on the same turns let the critic see the rise?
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
with torch.no_grad():o_=lived(w);far=[lived(at_(f)) for f in(.3,.6,1.)]
print(sys.argv[3:],'%dk stall of %s; real gain at .3 .6 1.:'%(at,arm),[round((n[:,42].mean()-o_[:,42].mean()).item(),3) for n in far])
B0=torch.load('/var/tmp/oab/leak/w_%d_%s.pt'%(at,arm),map_location=dev);free=sys.argv[3]=='free';g_=float(sys.argv[4]);Q.load_state_dict(B0['Q']);T_.load_state_dict(B0['T']);opt=torch.optim.Adam(ps,3e-4,fused=True);done=0
def refit(p,n):
    with torch.no_grad():
        s,u,s2=X[:,:18],X[:,18:24],X[:,24:42];z,z2=N.zs(s),N.zs(s2);za=N.zsa(z,u);m2,l2=functional_call(A,p,(s2,z2));l2=l2.exp()
    for q_ in ps:q_.requires_grad_(True)
    for it in range(n):
        for h in opt.param_groups:h['lr']=3e-4 if it<n*2//3 else 1e-4
        i=torch.randint(0,len(X),(1024,),device=dev,generator=rng)
        with torch.no_grad():a2=(m2[i]+l2[i]*torch.randn_like(m2[i])).clamp(-1,1);y=X[i,42:43]+g_*T_(s2[i],a2,N.zsa(z2[i],a2),z2[i]).mean(1,keepdim=True)
        d=y-Q(s[i],u[i],za[i],z[i])
        if free:d=d-d.detach().mean()
        loss=d.pow(2).mean();opt.zero_grad();loss.backward();opt.step()
        with torch.no_grad():torch._foreach_lerp_(list(T_.parameters()),ps,float(sys.argv[5]))
    for q_ in ps:q_.requires_grad_(False)
for more in(500,1000,1500,4000,5000):
    if more:refit(w,more);done+=more
    with torch.no_grad():
        eps_=torch.randn((T-T0)*E,6,device=dev);s0=o_[:,:18];zs=N.zs(s0)
        def pq(p):
            m,l=functional_call(A,p,(s0,zs));a=(m+l.exp()*eps_).clamp(-1,1);return Q(s0,a,N.zsa(zs,a),zs).mean().item()
        b0=pq(w);x=X[-1000:];print('  %5d updates: price %s | mean mistake on own fresh turns %+.3f, on the last stretch it was fitted on %+.3f'%(done,[round(pq(at_(f))-b0,3) for f in(.3,.6,1.)],miss(o_),miss(x)),flush=True)

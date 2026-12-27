# How much do old and new acting weights overlap over 1000 turns? v = E_old[(new/old)^2]-1 at each turn, on the old weights' own turns.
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
with torch.no_grad():
    s0=x[:,:18];zs=N.zs(s0);m0,l0=functional_call(A,w,(s0,zs));s_0=l0.exp()
    print('%dk stall of %s: act spread by dimension'%(at,arm),s_0.mean(0).cpu().numpy().round(3))
    for f in(.05,.1,.2,.3,.6,1.):
        p={a:w[a]+f*(b[a]-w[a]) for a in w};m,l=functional_call(A,p,(s0,zs));s1=l.exp();c_=2*s_0**2-s1**2;ok=c_>0
        lv=(2*l0-l-.5*torch.log(c_.clamp_min(1e-12))+(m-m0)**2/c_.clamp_min(1e-12));lv=torch.where(ok,lv,torch.inf).sum(1)
        kl=(l-l0+(s_0**2+(m0-m)**2)/(2*s1**2)-.5).sum(1);v=lv.expm1();print('  way %.2f acts by %.3f | v a turn: median %.3g, turns where it is infinite %.1f%% | sum of the finite v %.3g, log D at lambda=2 (finite turns) %.3g | KL over 1000 turns %.3g nats'%(f,(m-m0).pow(2).mean().sqrt().item(),v.median().item(),100*(~torch.isfinite(lv)).float().mean().item(),v[torch.isfinite(v)].sum().item(),torch.log1p(2*v[torch.isfinite(v)]).sum().item(),kl.sum().item()))

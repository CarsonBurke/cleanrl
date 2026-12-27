# The length of the writes as one more weight of the agent, sloped by the same objective through what it does to all later weights: S = d w / d log(rate), S' = S + step + rate * (bend S) / scale, slope of log(rate) = g . S. No horizon.
# log(rate) moves by that slope over the root of its sum of squares, so the one thing given is a unit of width 1. Weights move by g / root mean g^2 (no momentum); that scale is held fixed in S. arm 0 = rate held.
# Stages taken away: one life that writes critic and weights once EVERY turn. The weights' slope is taken at states of the last n turns (n = 100, 1000, or the whole 50,000); critic always fitted on the whole window. Life's own pay by 1000 turns, true pay of 8 other lives at the end.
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
eps=torch.randn(1000,6,device=dev);sd_=int(sys.argv[4]);TT=10000;W_=len(X);M=torch.cat([X,torch.zeros(TT,44,device=dev)]);n=W_
envs=envs[:8];E,T,T0=8,1000,300;noise=torch.randn(T,E,6,device=dev,generator=torch.Generator(dev).manual_seed(77));start=live(w)[1].mean()
w={a:v.clone().requires_grad_(True) for a,v in w.items()};wo=torch.optim.Adam(list(w.values()),lr,fused=True);ps=list(Q.parameters());tp=list(T_.parameters())
for h in opt.param_groups:h['lr']=3e-4
learn=int(sys.argv[6]);ws=list(w.values());Sv=[torch.zeros_like(v) for v in ws];vv=[torch.zeros_like(v) for v in ws];ll=torch.tensor(np.log(lr),device=dev);yy=torch.zeros((),device=dev);LR=[];o=one.reset(seed=6000+sd_)[0];pay=[];SB=X[-1000:,:18];a0=act(w,SB).detach();mv=[]
for t in range(TT):
    c_=sense(o[None],circ);x=torch.tensor(c_,device=dev)
    with torch.no_grad():m,l=functional_call(A,w,(x,N.zs(x)));a=(m+l.exp()*torch.randn(m.shape,device=dev,generator=rng)).clamp(-1,1).cpu().numpy()
    o,r_,*_=one.step(a[0]);pay.append(r_);M[n]=torch.tensor(np.concatenate([c_[0],a[0],sense(o[None],circ)[0],[r_,1.]]).astype('f4'),device=dev);n+=1
    x=M[torch.randint(n-W_,n,(256,),device=dev,generator=rng)];s_,u_,s2_=x[:,:18],x[:,18:24],x[:,24:42]
    with torch.no_grad():
        z_,z2_=N.zs(s_),N.zs(s2_);m,l=functional_call(A,w,(s2_,z2_));a2=(m+l.exp()*torch.randn_like(m)).clamp(-1,1);y=x[:,42:43]+.99*T_(s2_,a2,N.zsa(z2_,a2),z2_).mean(1,keepdim=True);za=N.zsa(z_,u_)
    for k in ps:k.requires_grad_(True)
    loss=(y-Q(s_,u_,za,z_)).pow(2).mean();opt.zero_grad();loss.backward();opt.step()
    for k in ps:k.requires_grad_(False)
    with torch.no_grad():torch._foreach_lerp_(tp,ps,.005)
    s_=M[torch.randint(n-near,n,(256,),device=dev,generator=rng),:18];z_=N.zs(s_);m,l=functional_call(A,w,(s_,z_));a=(m+l.exp()*torch.randn_like(m)).clamp(-1,1);J=Q(s_,a,N.zsa(z_,a),z_).mean();gs=torch.autograd.grad(J,ws,create_graph=True);HS=torch.autograd.grad(sum((x*k).sum() for x,k in zip(gs,Sv)),ws)
    with torch.no_grad():
        y=sum((x*k).sum() for x,k in zip(gs,Sv));yy+=y*y
        if learn and t>0:ll+=y/yy.sqrt().clamp_min(1e-30)
        r=ll.exp();torch._foreach_lerp_(vv,[x*x for x in gs],.001);c=1-.999**(t+1)
        for v,x,h_,k,q2 in zip(ws,gs,HS,Sv,vv):d=(q2/c).sqrt()+1e-8;st=r*x/d;v+=st;k+=st+r*h_/d
        if t%1000==999:LR.append(ll.exp().item())
    if t%1000==999:
        with torch.no_grad():mv.append((act(w,SB)-a0).pow(2).mean().sqrt().item())
w={a:v.detach() for a,v in w.items()};p=np.array(pay).reshape(-1,1000).mean(1)
print('%s states of last %5d, rate %.0e, luck %d | start %.2f | life, by 1000'%(arm,near,lr,sd_,start),p.round(2),'mean %.2f, last half %.2f | end %.2f | acts moved'%(p.mean(),p[6:].mean(),live(w)[1].mean()),np.round(mv,2)[[0,2,5,9]])

print('  learnt' if learn else '  held','rate by 1000',' '.join('%.1e'%x for x in LR))

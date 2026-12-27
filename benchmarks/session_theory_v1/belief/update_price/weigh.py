# Does it help the critic's slope to divide each reading by its own chance (Bayes' write), when 1% of turns, near coin tosses, hold 90% of the plain square? Same stalled critic, same 50,000 turns; the chance is a function of state and act learned by the same Gaussian likelihood. Judged: true pay of acts moved by .02 along the slope less against it, 16 lives of 5,000 turns on the same luck; and how alike slopes from two halves of the data are.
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
wide=float(sys.argv[3]);r=torch.Generator(dev).manual_seed(31);cand=[at_(f) for f in(.3,.6,1.)]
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
def vec(v):
    o,i={},0
    for a,x in w.items():o[a]=v[i:i+x.numel()].view_as(x);i+=x.numel()
    return o
def step(v,size):
    d=vec(v/v.norm());e=1e-3
    with torch.no_grad():
        for _ in range(10):
            r=(act({a:w[a]+e*d[a] for a in w},SF)-act(w,SF)).pow(2).mean().sqrt().item();e*=np.clip(size/max(r,1e-9),.02,50)
    return [{a:w[a]+z*e*d[a] for a in w} for z in(1,-1)]

from torch import nn
cos=lambda a,b:torch.cosine_similarity(a,b,0).item()
def fit(D,how,n):
    Q.load_state_dict(Q0);T_.load_state_dict(T0_);o=torch.optim.Adam(ps,3e-4,fused=True);torch.manual_seed(5+sd_)
    H=nn.Sequential(nn.Linear(24,256),nn.ELU(),nn.Linear(256,256),nn.ELU(),nn.Linear(256,1)).to(dev);ho=torch.optim.Adam(H.parameters(),3e-4,fused=True);mu,sg=D[:,:24].mean(0),D[:,:24].std(0)+1e-6
    with torch.no_grad():
        s,u,s2=D[:,:18],D[:,18:24],D[:,24:42];z,z2=N.zs(s),N.zs(s2);za=N.zsa(z,u);m2,l2=functional_call(A,w,(s2,z2));l2=l2.exp()
    G=[]
    for it in range(n+2000):
        if it==n*2//3:o.param_groups[0]['lr']=1e-4
        i=torch.randint(0,len(D),(1024,),device=dev,generator=rng)
        with torch.no_grad():a2=(m2[i]+l2[i]*torch.randn_like(m2[i])).clamp(-1,1);y=D[i,42:43]+.99*T_(s2[i],a2,N.zsa(z2[i],a2),z2[i]).mean(1,keepdim=True)
        for q_ in ps:q_.requires_grad_(True)
        e2=(y-Q(s[i],u[i],za[i],z[i])).pow(2);lv=H((D[i,:24]-mu)/sg)
        hl=(lv+e2.detach().mean(1,keepdim=True)*torch.exp(-lv)).mean();ho.zero_grad();hl.backward();ho.step()
        loss=(e2*(torch.exp(-lv.detach()) if how=='weighed' and it>=500 else 1)).mean()
        if how=='weighed' and it<500:loss=loss*0
        o.zero_grad();loss.backward();o.step()
        with torch.no_grad():torch._foreach_lerp_(list(T_.parameters()),ps,.005)
        for q_ in ps:q_.requires_grad_(False)
        if it>=n and it%50==0:G.append(slope())
    with torch.no_grad():
        i=torch.randint(0,len(D),(20000,),device=dev);lv=H((D[i,:24]-mu)/sg)[:,0];a2=(m2[i]+l2[i]*torch.randn_like(m2[i])).clamp(-1,1);e2=(D[i,42]+.99*T_(s2[i],a2,N.zsa(z2[i],a2),z2[i]).mean(1)-Q(s[i],u[i],za[i],z[i]).mean(1)).pow(2);r_=torch.exp(lv/2);k=lv>lv.quantile(.95)
        info='usual miss %.2f, root mean square %.2f; chance foreseen: tenth %.2f, middle %.2f, 99th %.2f; the 5%% foreseen worst hold %.0f%% of the square'%(e2.sqrt().median(),e2.mean()**.5,r_.quantile(.1),r_.median(),r_.quantile(.99),100*e2[k].sum()/e2.sum())
    return torch.stack(G).mean(0),info
D=X[torch.randperm(len(X),device=dev,generator=g_)];n=4000;full={}
for how in('plain','weighed'):
    g,info=fit(D,how,n);full[how]=g;g1,_=fit(D[::2],how,n//2);g2,_=fit(D[1::2],how,n//2);print(arm,'luck',sd_,how,'|',info,'| slopes from two halves cos %.2f'%cos(g1,g2),flush=True)
print('   plain with weighed cos %.2f'%cos(full['plain'],full['weighed']))
def job(p):return roll([p],16,5000,500,900+sd_)[0][0]
h0=job(w)
for how,g in full.items():
    u,v=[job(p) for p in step(g,.02)];f=(u-v)/2;print('   pay along less against, half: %-8s %+.3f +- %.3f | bend %+.3f | along %+.3f'%(how,f.mean(),f.std(ddof=1)/4,((u+v)/2-h0).mean(),(u-h0).mean()),flush=True)

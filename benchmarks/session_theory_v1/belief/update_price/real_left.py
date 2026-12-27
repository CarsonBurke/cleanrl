# As real_worth.py, but past readings enter the forecast as if left out of the doubt they made: weight 1/(1-l), l = q'Pq (one-step drop then unbiased for exchangeable rows). Also the average price a row can have, tr H(P_t - P_n) <= tr H P_t for exchangeable rows (Astra). Last argument: lived order or shuffled.
# One real life of 50,000 turns at a stall: what a reading of the critic's last layer truly saves in all later turns (loss without it less loss with it, all else as lived), sum_s q'P_s H_s P_s q / (1 - q'P_s q), and how well that could have been told at the time from means of the life so far. Does the start, where that fails, ever end?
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

D_=64
torch.set_default_dtype(torch.float32)
def feats(S,AC):
    o=[]
    with torch.no_grad():
        for t in range(0,len(S),4096):
            x,a=S[t:t+4096],AC[t:t+4096];z=N.zs(x);za=N.zsa(z,a);hh=[];k=Q.q3.register_forward_pre_hook(lambda m_,i_:hh.append(i_[0]));Q(x,a,za,z);k.remove();f=hh[0];o.append(f[0] if f.shape[0]==2 else f[:,0])
    return torch.cat(o).double()


x=X;S,U,S2=x[:,:18],x[:,18:24],x[:,24:42]
with torch.no_grad():
    mu=act(w,S);m2,l2=functional_call(A,w,(S2,N.zs(S2)));a2=(m2+l2.exp()*torch.randn_like(m2)).clamp(-1,1);z=N.zs(S);z2=N.zs(S2);err=(x[:,42]+.99*Q(S2,a2,N.zsa(z2,a2),z2).mean(1)-Q(S,U,N.zsa(z,U),z).mean(1)).double()
f=feats(S,U)-.99*feats(S2,a2);e_=.02;B=torch.stack([(feats(S,mu+e_*torch.eye(6,device=dev)[k])-feats(S,mu-e_*torch.eye(6,device=dev)[k]))/(2*e_) for k in range(6)],2)   # n,d,6: slope in the act read by the last layer
n,d=f.shape;v=err.var();q=f/v.sqrt();wt=Q.q3.weight.double().pow(2).mean();I=torch.eye(d,device=dev,dtype=torch.float64)
print('%s luck %d | turns %d weights %d one-turn error %.2f weight size %.4f'%(arm,sd_,n,d,v**.5,wt**.5),flush=True)
ex=torch.linalg.eigvalsh(B[::10].transpose(1,2).reshape(-1,d).T@B[::10].transpose(1,2).reshape(-1,d)).flip(0);print('directions holding 90%% / 99%% of the exposure: %d / %d'%((ex.cumsum(0)<.9*ex.sum()).sum()+1,(ex.cumsum(0)<.99*ex.sum()).sum()+1))

if sys.argv[8]=='shuffled':
    o_=torch.randperm(n,device=dev,generator=torch.Generator(dev).manual_seed(3));q=q[o_];B=B[o_]
marks=[30,100,300,1000,3000,10000,25000];gg=torch.Generator(dev).manual_seed(5);rows=torch.stack([t+torch.randperm(min(max(200,t//3),n-t),generator=gg,device=dev)[:64].sort()[0] for t in marks]);R_=rows.reshape(-1);QS=q[R_].T
for wide_ in(1.,):
    P=wt*wide_*I;ex=torch.empty(n,device=dev,dtype=torch.float64);keep={};save=torch.zeros(len(R_),device=dev,dtype=torch.float64)
    for t in range(n):
        if t in marks:keep[t]=P.clone()
        PB=P@B[t];ex[t]=(B[t]*PB).sum();PQ=P@QS;own=(QS*PQ).sum(0);save+=torch.where(R_<t,(B[t].T@PQ).pow(2).sum(0)/(1-own).clamp_min(1e-12),0.);g=P@q[t];P=P-torch.outer(g,g)/(1+q[t]@g)
    tot=ex.sum();print('prior x%g | loss from doubt by turn 100, 1k, 10k: %s'%(wide_,' '.join('%.0f%%'%(100*ex[:k].sum()/tot) for k in(100,1000,10000))))
    PN=P
    for a_,t in enumerate(marks):
        P=keep[t];Bt=B[:t].transpose(1,2).reshape(-1,d);Hb=Bt.T@Bt/t;L=torch.linalg.cholesky(P);tr=save.view(-1,64)[a_];lev=((q[:t]@P)*q[:t]).sum(1);out=[]
        for wt_ in(torch.ones(t,device=dev,dtype=torch.float64),1/(1-lev).clamp_min(1e-9)):
            Fb=(q[:t]*wt_[:,None]).T@q[:t]/t;la,Z=torch.linalg.eigh(L.T@Fb@L);la=la.clamp_min(0);M=L@Z;Qk=q[rows[a_]]@M;HM=torch.linalg.cholesky(M.T@Hb@M+1e-14*torch.trace(M.T@Hb@M)*I);fo=torch.zeros(64,device=dev,dtype=torch.float64)
            ed=np.unique(np.round(np.r_[1,2,3,4,np.geomspace(5,n-t,60)]).astype(int));mid=(ed[:-1]+ed[1:]-1)/2.;ln=np.diff(ed)
            for m_,l_ in zip(mid,ln):y=Qk/(1+m_*la);fo+=l_*(y@HM).pow(2).sum(1)/(1+(y*Qk).sum(1))
            out.append(fo)
        cor=lambda a:torch.corrcoef(torch.stack([a.log(),tr.log()]))[0,1];cap=(Hb*P).sum();cp=[f_*min(1.,(cap/f_.mean()).item()) for f_ in out];ft=ex[t:t+max(200,t//3)].mean()
        print('  %s turn %5d: told/saved plain %.2f, left out %.2f | with the cap %.2f, %.2f | log correlation %.3f, %.3f | mean saved over: cap %.3f, true fall tr H(P_t-P_n) %.3f | exposure now over next turns true %.2f'%(sys.argv[8],t,out[0].sum()/tr.sum(),out[1].sum()/tr.sum(),cp[0].sum()/tr.sum(),cp[1].sum()/tr.sum(),cor(out[0]),cor(out[1]),tr.mean()/cap,tr.mean()/(Hb*(P-PN)).sum(),cap/ft),flush=True)

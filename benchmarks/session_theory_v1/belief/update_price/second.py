# Do the states that move show in the price? (1) Astra's second-order term and the terms after it: price m, then the same solve with m in place of pay, and again. (2) the whole series at once: the equation centred at the NEW law, whose mean-pay term is what the new weights are forecast to earn.
# With the mean pay as its own free term, so that no discount is needed (Astra): r = rho + h(x) - g h(y) + A(x,a). direct_clip.py had none at g=1.
# Truth is that logged by many.py. Ridge by the one-turn error on the last 10,000 turns, never by pay.
# As direct.py, with the act part centred by the CLIPPED law's moments (Astra's audit).
# Astra's direct solve: r = V(x) - g V(y) + A(x,a), A centred at the held acting law, exact in a deterministic body whatever acts were taken. Both heads linear in features, solved at once on the SAME 50,000 turns; no target copy.
# Judged against the real pay of the 11 changes of weights measured by many.py. Ridge picked by the one-turn error on the last 10,000 turns, never by pay.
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
arm2='';r=torch.Generator(dev).manual_seed(31);cand=[at_(f) for f in(.3,.6,1.)]
for k in range(4):
    d={a:torch.randn(v.shape,device=dev,generator=r)*v.std() for a,v in w.items()};e=1e-3
    for _ in range(10):
        with torch.no_grad():rms=(act({a:w[a]+e*d[a] for a in w},S0)-act(w,S0)).pow(2).mean().sqrt().item();e*=np.clip(.04/max(rms,1e-9),.02,50)
    cand+=[{a:w[a]+z*e*d[a] for a in w} for z in(1,-1)]

real=np.array({'price':[.27,.39,.63,-.28,-.89,.02,-.91,-.05,-.02,-1.79,-.31],'small':[-.1,.31,.53,-.25,-1.64,-.75,-.69,-.31,-.24,-1.97,-.16]}[arm])
torch.manual_seed(3);mean,sd=X[:,:18].mean(0),X[:,:18].std(0)+1e-3;s,u,s2,rw=X[:,:18],X[:,18:24],X[:,24:42],X[:,42]
with torch.no_grad():
    z,z2,z0=N.zs(s),N.zs(s2),N.zs(S0);mu,l=functional_call(A,w,(s,z));mu2,l2=functional_call(A,w,(s2,z2));mu0,l0=functional_call(A,w,(S0,z0));ws=(u-mu).std(0);zm,zd=z.mean(0),z.std(0)+1e-4
    PC=torch.linalg.svd(((z-zm)/zd)[::10],full_matrices=False)[2][:48].T;W=torch.randn(18,512,device=dev)*.35;b_=torch.rand(512,device=dev)*6.28;iu=torch.triu_indices(18,18);ia=torch.triu_indices(6,6,device=dev)
    def clipped(m,l):
        m,k=m.double(),l.exp().double();lo,hi=(-1-m)/k,(1-m)/k;c0=torch.special.ndtr;pd=lambda x:torch.exp(-x*x/2)/2.5066282746310002
        P0=c0(hi)-c0(lo);e1=m*P0-k*(pd(hi)-pd(lo));e1_=e1+c0(-hi)-c0(lo)
        e2=(m*m+k*k)*P0-2*m*k*(pd(hi)-pd(lo))-k*k*(hi*pd(hi)-lo*pd(lo))+c0(-hi)+c0(lo);return e1_.float(),(e2-e1_**2).clamp_min(0).float()
    t_=torch.randn(4000,3,device=dev);m_=torch.tensor([.95,-.2,-1.1],device=dev);q__=(m_+.1*t_).clamp(-1,1);print('  moments check',[x.cpu().numpy().round(4) for x in clipped(m_[None],torch.full((1,3),-2.302585,device=dev))],q__.mean(0).cpu().numpy().round(4),q__.var(0).cpu().numpy().round(4))
    def phi(s,z):x=(s-mean)/sd;return torch.cat([torch.ones(len(x),1,device=dev),x,x[:,iu[0]]*x[:,iu[1]],(z-zm)/zd,torch.cos(x@W+b_)],1).double()
    def psi(s,z,a,m,l):
        cm,cv=clipped(m,l);x=(s-mean)/sd;h=(a-cm)/ws;c=torch.cat([torch.ones(len(x),1,device=dev),x,((z-zm)/zd)@PC],1);h2=h[:,ia[0]]*h[:,ia[1]]-(ia[0]==ia[1])*(cv/ws**2)[:,ia[0]]
        return torch.cat([(h[:,:,None]*c[:,None]).flatten(1),(h2[:,:,None]*c[:,None,:19]).flatten(1)],1).double()
    eps=torch.randn(len(S0),6,device=dev)
    def draw(p):
        m,k=functional_call(A,p,(S0,z0));return (m+k.exp()*eps).clamp(-1,1)
    cc=torch.stack([(psi(S0,z0,draw(p),mu0,l0)-psi(S0,z0,draw(w),mu0,l0)).mean(0) for p in cand])
    qb=lambda S,a,zz:Q(S,a,N.zsa(zz,a),zz).mean(1).double()
    q0=np.array([(qb(S0,draw(p),z0)-qb(S0,draw(w),z0)).mean().item() for p in cand]);qa=qb(s,u,z);qn=sum(qb(s2,(mu2+l2.exp()*torch.randn_like(mu2)).clamp(-1,1),z2) for _ in range(4))/4
F1,F2=phi(s,z),phi(s2,z2);Z=psi(s,z,u,mu,l);nf=F1.shape[1];tr=slice(0,40000);te=slice(40000,50000)
say=lambda t,v,x='':print('  %-34s'%t,v.round(2),'right sign %d/11 corr %.2f err %.3f'%((np.sign(v)==np.sign(real)).sum(),np.corrcoef(v,real)[0,1],abs(v-real).mean()),x,flush=True)
print('%dk stall of %s; heads %d + %d'%(at,arm,nf,Z.shape[1]));print('  real'.ljust(37),real);say('critic as it stood',q0)
torch.manual_seed(7);nn_=[torch.randn(len(X),6,device=dev) for _ in range(4)];k9=[j for j in range(11) if j not in(4,9)]
with torch.no_grad():
    def law(p,S,zz):m,k=functional_call(A,p,(S,zz));return m,k
    def eq(p,S,zz,ns):  # mean over paired draws of the stalled critic at the law's acts
        m,k=law(p,S,zz);return sum(qb(S,(m+g*k.exp()*n).clamp(-1,1),zz) for n in ns for g in(1,-1))/(2*len(ns))
    def ep(p,S,zz,mu_,l_):  # exact clipped mean of the act features under law p, centred at the held law; joints independent
        m,k=law(p,S,zz);cm,cv=clipped(m,k);hm_,hv=clipped(mu_,l_);x=(S-mean)/sd;h=(cm-hm_)/ws;c=torch.cat([torch.ones(len(x),1,device=dev),x,((zz-zm)/zd)@PC],1)
        h2=h[:,ia[0]]*h[:,ia[1]]+(ia[0]==ia[1])*((cv-hv)/ws**2)[:,ia[0]];return torch.cat([(h[:,:,None]*c[:,None]).flatten(1),(h2[:,:,None]*c[:,None,:19]).flatten(1)],1).double()
    H=torch.cat([F1[:,1:]-F2[:,1:],Z],1);n1=nf-1;hm=H.mean(0);sc_=(H-hm).pow(2).mean(0).sqrt()+1e-9;K=(H-hm)/sc_;G=K.T@K/len(K);I=torch.eye(len(G),device=dev);sa=sc_[n1:]
    PQ=[ep(p,s,z,mu,l) for p in cand];P0=[ep(p,S0,z0,mu0,l0) for p in cand];ns=nn_[:2];n0=[x[:len(S0)] for x in nn_]
    v_x,v_y,v_0=eq(w,s,z,ns),eq(w,s2,z2,ns),eq(w,S0,z0,n0);qx=[eq(p,s,z,ns) for p in cand];qy=[eq(p,s2,z2,ns) for p in cand];q00=[eq(p,S0,z0,n0) for p in cand]
    for top in(0,1):
        for lam in(1e-6,1e-4,1e-3,1e-2):
            C=torch.linalg.cholesky(G+lam*I);sol=lambda y:torch.cholesky_solve(K.T@(y-y.mean(0))/len(K),C)
            y=(rw.double()+v_y-qa) if top else rw.double();t0=sol(y[:,None])[n1:,0]/sa
            m=torch.stack([P@t0+((a-v_x) if top else 0) for P,a in zip(PQ,qx)],1);term=[torch.stack([(P@t0).mean()+((a-v_0).mean() if top else 0) for P,a in zip(P0,q00)])]
            for _ in range(4):
                B=sol(m)[n1:]/sa[:,None];term.append(torch.stack([(P@B[:,j]).mean() for j,P in enumerate(P0)]));m=torch.stack([P@B[:,j] for j,P in enumerate(PQ)],1)
            S_=torch.stack(term).cumsum(0).cpu().numpy();print(' ','on top of critic' if top else 'from nothing','ridge %.0e'%lam)
            for o in(0,1,2,4):say('  order %d'%(o+1),S_[o],'| without the two drops err %.3f'%abs(S_[o]-real)[k9].mean())
            def rho(P,vy):
                h=torch.cat([H[:,:n1],Z-P],1) if P is not None else H;a=h.mean(0);c=(h-a).pow(2).mean(0).sqrt()+1e-9;q=(h-a)/c;y=(rw.double()+vy-qa) if top else rw.double();th=torch.linalg.solve(q.T@q/len(q)+lam*I,q.T@(y-y.mean())/len(q));return (y.mean()-(a/c)@th).item()
            r00=rho(None,v_y);D_=np.array([rho(P,b)-r00 for P,b in zip(PQ,qy)]);say('  whole, centred at new law',D_,'| held law forecast %.2f, without the two drops err %.3f'%(r00,abs(D_-real)[k9].mean()))

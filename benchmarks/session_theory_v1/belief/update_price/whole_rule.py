# The rule put together, on the real body from the stalls. One memory over the mean act's weights: where the best weights lie, with one number of doubt a weight, for every drift rate on a log grid (0 too), weighed by its evidence.
# Turn: draw a rate by its weight, then weights from its doubt; act with them (no other noise). Row: d = critic residual (place and act), x = J'H a, a = act less mean act, H the critic's downward bend, noise tau^2 = running mean of d^2.
# Each filter reads d = x.(best - now) + noise once; chance that the rate has changed 1/age (age counts the 700,000 turns before). The critic is written as in flow.py. Prior: each rate has run unread for that age, then the memory reads the life's own last rows (argument 5) before it acts.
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
from torch.func import hessian,vjp
arm,sd_,AGE=sys.argv[2],int(sys.argv[4]),700_000;TT=12000;W_=len(X);M=torch.cat([X,torch.zeros(TT,44,device=dev)]);n=W_
envs=envs[:8];E,T,T0=8,1000,300;noise=torch.randn(T,E,6,device=dev,generator=torch.Generator(dev).manual_seed(77))
names=[k for k in w if 'logstd' not in k];rest={k:w[k] for k in w if k not in names};wm={k:w[k].detach().clone() for k in names};shp=[(k,wm[k].shape,wm[k].numel()) for k in names]
def tree(v):
    o={};i=0
    for k,sh,c in shp:o[k]=v[i:i+c].view(sh);i+=c
    return o
m_=torch.cat([wm[k].flatten() for k in names]);p=len(m_)
def mean_(v,s,z):return functional_call(A,{**tree(v),**rest},(s,z))[0]
qs=torch.cat([torch.zeros(1,device=dev),torch.logspace(-16,-6,21,device=dev)]);G=len(qs);off=torch.zeros(G,p,device=dev);Pd=(qs*AGE)[:,None].repeat(1,p);wt=torch.full((G,),1/G,device=dev,dtype=torch.double)
def qa(a,s,z):return Q(s,a[None],N.zsa(z,a[None]),z).mean()
with torch.no_grad():
    d=[]
    for i in range(0,W_,4096):
        x=X[i:i+4096];z=N.zs(x[:,:18]);d.append(x[:,42]+.99*V(w,x[:,24:42])-Q(x[:,:18],x[:,18:24],N.zsa(z,x[:,18:24]),z).mean(1))
    ss=torch.cat(d).pow(2).sum().item();sn=W_
quiet=lambda v:(lambda pp:live(pp)[1].mean())({**tree(v),**{k:(torch.full_like(b,0.) if 'weight' in k else torch.full_like(b,-10.)) for k,b in rest.items()}})
begin=quiet(m_);first=m_.clone();SB=X[-1000:,:18];zB=N.zs(SB);a0=mean_(m_,SB,zB)
ps=list(Q.parameters());tp=list(T_.parameters())
def read(xx,dl,tau2,h):
    global off,Pd,wt
    with torch.no_grad():
        Px=Pd*xx;S=tau2+(Px*xx).sum(1);zz=dl-(off@xx);lw=wt.log()+(-.5*zz*zz/S-.5*S.log()).double();wt=torch.softmax(lw,0);k=Px/S[:,None];off+=k*zz[:,None];Pd-=k*Px
        nw=(1-h)*wt+h/G;f=((1-h)*wt/nw).float()[:,None];wf=wt.float()
        gm=wf@off;v=(wf@Pd)+(wf@(off-gm).pow(2));nm=f*off+(1-f)*gm;Pd=f*(Pd+(off-nm).pow(2))+(1-f)*(v+(gm-nm).pow(2))+qs[:,None];off=nm;wt=nw/nw.sum()
PAST=int(sys.argv[5]);tau2=ss/sn;spread=lambda:(lambda jj:[(torch.einsum('bip,p,bip->bi',jj,(wt.float()@Pd),jj).mean()**.5).item(),(torch.einsum('bip,p->bi',jj,wt.float()@off).pow(2).mean()**.5).item()])(JJ)
JJ=torch.func.vmap(torch.func.jacrev(lambda v,s,z:mean_(v,s[None],z[None])[0]),(None,0,0))(m_,SB[::20],zB[::20]).detach();dd=torch.cat(d)
def one_x(s,z,u):
    s,z=s[None],z[None];mu,back=vjp(lambda v:mean_(v,s,z)[0],m_);H=hessian(qa)(mu,s,z);return mu,H,s
print('  memory before reading: spread of the acts it holds possible %.3f'%spread()[0],flush=True)
for i in range(W_-PAST,W_,500):
    x=X[i:i+500];s_=x[:,:18];z_=N.zs(s_)
    with torch.no_grad():mu=mean_(m_,s_,z_)
    H=torch.func.vmap(lambda a,s,z:hessian(qa)(a,s[None],z[None]))(mu,s_,z_);ev,U=torch.linalg.eigh(-(H+H.transpose(1,2))/2);H=(U*ev.clamp_min(0)[:,None])@U.transpose(1,2)
    v_=(H@(x[:,18:24]-mu)[...,None])[...,0];xs=torch.func.vmap(lambda s,z,v:vjp(lambda y:mean_(y,s[None],z[None])[0],m_)[1](v)[0])(s_,z_,v_).detach()
    for k_ in range(500):read(xs[k_],dd[i+k_].item(),tau2,1/(AGE-W_+i+k_))
    if (i-W_+PAST)%(PAST//4)==0 or i+500>=W_:e_=spread();print('  own past read up to %5d rows back | holds possible %.4f | best guess off by %.4f | likeliest rate %.1e (weight %.2f)'%(W_-i-500,e_[0],e_[1],qs[wt.argmax()],wt.max()),flush=True)
del JJ;c=wt.float()@off;m_=m_+c;off-=c;print('  quiet pay after moving to the best guess %.2f, before %.2f'%(quiet(m_),begin),flush=True)
for h_ in opt.param_groups:h_['lr']=3e-4
o=one.reset(seed=6000+sd_)[0];pay=[];log=[]
for t in range(TT):
    c_=sense(o[None],circ);x=torch.tensor(c_,device=dev);z=N.zs(x)
    g=int(torch.multinomial(wt,1,generator=rng));dv=off[g]+Pd[g].sqrt()*torch.randn(p,device=dev,generator=rng)
    mu,back=vjp(lambda v:mean_(v,x,z)[0],m_);a=mean_(m_+dv,x,z)[0];a=a.clamp(-1,1)
    o,r_,*_=one.step(a.cpu().numpy());pay.append(r_);s2=sense(o[None],circ);M[n]=torch.tensor(np.concatenate([c_[0],a.cpu().numpy(),s2[0],[r_,1.]]).astype('f4'),device=dev);n+=1
    with torch.no_grad():
        y2=torch.tensor(s2,device=dev);z2=N.zs(y2);nx=mean_(m_,y2,z2);dl=(r_+.99*Q(y2,nx,N.zsa(z2,nx),z2).mean()-Q(x,a[None],N.zsa(z,a[None]),z).mean()).item()
    H=hessian(qa)(mu,x,z);ev,U=torch.linalg.eigh(-(H+H.T)/2);H=(U*ev.clamp_min(0))@U.T;xx=back(H@(a-mu))[0]
    ss+=dl*dl;sn+=1;tau2=ss/sn
    with torch.no_grad():
        read(xx,dl,tau2,1/(AGE+t+1))
        c=wt.float()@off;m_=m_+c;off-=c
    b_=M[torch.randint(n-W_,n,(256,),device=dev,generator=rng)];s_,u_,s2_=b_[:,:18],b_[:,18:24],b_[:,24:42]
    with torch.no_grad():
        z_,z2_=N.zs(s_),N.zs(s2_);a2=mean_(m_,s2_,z2_);y=b_[:,42:43]+.99*T_(s2_,a2,N.zsa(z2_,a2),z2_).mean(1,keepdim=True);za=N.zsa(z_,u_)
    for q_ in ps:q_.requires_grad_(True)
    loss=(y-Q(s_,u_,za,z_)).pow(2).mean();opt.zero_grad();loss.backward();opt.step()
    for q_ in ps:q_.requires_grad_(False)
    with torch.no_grad():torch._foreach_lerp_(tp,ps,.005)
    log.append((a-mu).pow(2).mean().item())
    if t%1000==999:
        with torch.no_grad():print('  turn %5d | lived pay %.2f | act spread rms %.4f | acts moved %.3f | likeliest rate %.1e (weight %.2f) | residual rms %.2f'%(t+1,np.mean(pay[-1000:]),np.mean(log[-1000:])**.5,(mean_(m_,SB,zB)-a0).pow(2).mean().sqrt(),qs[wt.argmax()],wt.max(),tau2**.5),flush=True)
print('%s luck %d | lived pay mean %.2f, last half %.2f | quiet pay of the mean weights, before %.2f after %.2f'%(arm,sd_,np.mean(pay),np.mean(pay[6000:]),begin,quiet(m_)))

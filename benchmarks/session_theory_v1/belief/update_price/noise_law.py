# The fake-error test of why_wrong.py with other noise laws in the memory. Rows and slopes are worked out once, then read by every memory.
# Noise law: bell = one size for all rows; mix = each row's size drawn from a law over a doubling grid of sizes, learnt from the life's own errors; place = mix, after dividing out a size foreseen from place and act (net fit on the rows before the last 5,000).
# Weighing of the drift rates: size = full density of the error; sign = chance of the error's sign given its magnitude, 2p(d)/(p(d)+p(-d)), which fair signs cannot push up on average whatever the tails (Astra).
# Write: the exact mean and variance of the weights after the row under that noise law, one number of doubt a weight. "wager" = log of the running product of what the bank gains against fair coins; above 3 has chance under .05 if signs are fair.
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
N_=PAST;xs=[];mu0=m_.clone()
for i in range(W_-PAST,W_,250):
    x=X[i:i+250];s_=x[:,:18];z_=N.zs(s_)
    with torch.no_grad():mu=mean_(m_,s_,z_)
    H=torch.func.vmap(lambda a,s,z:hessian(qa)(a,s[None],z[None]))(mu,s_,z_);ev,U=torch.linalg.eigh(-(H+H.transpose(1,2))/2);H=(U*ev.clamp_min(0)[:,None])@U.transpose(1,2)
    v_=(H@(x[:,18:24]-mu)[...,None])[...,0];xs.append(torch.func.vmap(lambda s,z,v:vjp(lambda y:mean_(y,s[None],z[None])[0],m_)[1](v)[0])(s_,z_,v_).detach())
xs=torch.cat(xs)
import math
grid_=tau2*2.**torch.arange(-24,13,device=dev,dtype=torch.float)
def law(e2):
    L=-.5*e2[:,None]/grid_-.5*grid_.log();pi=torch.full((len(grid_),),1/len(grid_),device=dev)
    for _ in range(300):pi=torch.softmax(L+pi.log(),1).mean(0).clamp_min(1e-12)
    return pi
ll=lambda e2,pi:(torch.logsumexp(-.5*e2[:,None]/grid_-.5*grid_.log()+pi.log(),1)-.5*math.log(2*math.pi)).mean().item()
old=slice(0,W_-PAST);new=slice(W_-PAST,W_);inp=torch.cat([X[:W_,:24],N.zs(X[:W_,:18])],1);inp=(inp-inp[old].mean(0))/(inp[old].std(0)+1e-6)
import torch.nn as nn
net=nn.Sequential(nn.Linear(inp.shape[1],128),nn.ReLU(),nn.Linear(128,128),nn.ReLU(),nn.Linear(128,1)).to(dev)
with torch.enable_grad():
    o_=torch.optim.AdamW(net.parameters(),1e-3,weight_decay=1e-2);pl=law(dd[old].pow(2));g_=torch.Generator(dev).manual_seed(5)
    for it in range(3000):
        i=torch.randint(0,W_-PAST,(1024,),device=dev,generator=g_);h=net(inp[i])[:,0];loss=(.5*h-torch.logsumexp(-.5*(dd[i]**2*(-h).exp())[:,None]/grid_-.5*grid_.log()+pl.log(),1)).mean();o_.zero_grad();loss.backward();o_.step()
        if it%500==499:
            with torch.no_grad():pl=law(dd[old].pow(2)*(-net(inp[old])[:,0]).exp())
with torch.no_grad():h=net(inp)[:,0]
pi=law(dd[old].pow(2));b1=dd[old].pow(2).mean();
print('%s | unseen last %d rows, log density a row: bell %.3f, mix %.3f, place %.3f'%(arm,PAST,(-.5*dd[new]**2/b1-.5*b1.log()-.5*math.log(2*math.pi)).mean(),ll(dd[new]**2,pi),ll(dd[new]**2*(-h[new]).exp(),pl)-.5*h[new].mean()),flush=True)
def share(e):q=e.pow(2).sort(descending=True)[0];return (q[:len(q)//100].sum()/q.sum()).item()
print('  top 1%% of rows carry %.2f of the square, %.2f after dividing by the foreseen size'%(share(dd[new]),share(dd[new]*(-.5*h[new]).exp())),flush=True)
@torch.no_grad()
def go(e,noise_,weigh):
    off=torch.zeros(G,p,device=dev);Pd=(qs*AGE)[:,None].repeat(1,p);wt=torch.full((G,),1/G,device=dev,dtype=torch.double);wager=torch.zeros((),device=dev,dtype=torch.double);top=wager.clone();out=[]
    for k in range(PAST):
        x=xs[k];dl=e[k];c=(.5*h[new][k]).exp() if noise_=='place' else 1.
        var=(tau2.view(1) if torch.is_tensor(tau2) else torch.tensor([tau2],device=dev)) if noise_=='bell' else grid_*c*c;lp=torch.zeros(1,device=dev) if noise_=='bell' else (pl if noise_=='place' else pi).log()
        Px=Pd*x;S=(Px*x).sum(1)[:,None]+var;mu=off@x
        f_=lambda z:lp-.5*z[:,None]**2/S-.5*S.log()
        z=dl-mu;L=f_(z);l1=torch.logsumexp(L,1);r=torch.softmax(L,1);A1=(r/S).sum(1);A2=(r/S**2).sum(1)
        if weigh=='sign':l2=torch.logsumexp(f_(-dl-mu),1);g=(math.log(2)+l1-torch.logaddexp(l1,l2)).double()
        else:g=l1.double()
        gain=torch.logsumexp(wt.log()+g,0);wt=torch.softmax(wt.log()+g,0)
        if weigh=='sign':wager+=gain;top=torch.maximum(top,wager)
        off=off+Px*(A1*z)[:,None];Pd=Pd-Px**2*(A1-z*z*(A2-A1*A1))[:,None]
        hh=1/(AGE-PAST+k);nw=(1-hh)*wt+hh/G;f=((1-hh)*wt/nw).float()[:,None];wf=wt.float();gm=wf@off;v=(wf@Pd)+(wf@(off-gm).pow(2));nm=f*off+(1-f)*gm;Pd=f*(Pd+(off-nm).pow(2))+(1-f)*(v+(gm-nm).pow(2))+qs[:,None];off=nm;wt=nw/nw.sum()
        if k+1 in(500,PAST//2,PAST):
            wf=wt.float();gm=wf@off;pd=wf@Pd+wf@(off-gm).pow(2);out+=[(torch.einsum('bip,p,bip->bi',JJ,pd,JJ).mean()**.5).item(),(torch.einsum('bip,p->bi',JJ,gm).pow(2).mean()**.5).item()]
    return out,qs[wt.argmax()].item(),wt.max().item(),wager.item(),top.item(),quiet(mu0+wt.float()@off)
gg=torch.Generator(dev).manual_seed(3);e=dd[new];fl=[e*(torch.randint(0,2,e.shape,device=dev,generator=gg)*2-1) for _ in range(3)]
print('  quiet pay before %.2f\n  %-6s%-6s%-10s| spread held possible, best guess off by, after 500 / half / all rows | likeliest rate (weight) | wager end, top | quiet pay at best guess'%(begin,'noise','by','errors'))
for noise_,weigh in (('bell','size'),('bell','sign'),('mix','size'),('mix','sign'),('place','size'),('place','sign')):
    for nm_,e_ in [('true',e)]+[('flip%d'%i,f) for i,f in enumerate(fl)]:
        o,q0,w0,wa,tp_,qp=go(e_,noise_,weigh);print('  %-6s%-6s%-10s| '%(noise_,weigh,nm_)+'  '.join('%.4f %.4f'%(o[2*i],o[2*i+1]) for i in range(3))+' | %.1e (%.2f) | %6.1f %6.1f | %.2f'%(q0,w0,wa,tp_,qp),flush=True)

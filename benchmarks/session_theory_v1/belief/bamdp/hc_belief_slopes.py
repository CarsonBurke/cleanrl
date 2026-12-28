"""Measurement only. (1) Does the levelled last-layer belief also know where the body's SLOPE IN THE ACT is wrong? Levels a,b per output come from
misses after the previous checkpoint. (2) 500 one-turn rows at real places, act = issued act + departure; closed-form write of the last layer;
error of the slopes at the 500 places after them. Departures: none, fresh in all axes, or along the largest axis of J M (sum J'J) M J'."""
import sys,numpy as np,torch,gymnasium as gym
from torch.func import vmap,jacfwd
sys.path.insert(0,'/var/tmp/oab/neon');sys.path.insert(0,__file__.rsplit('/',1)[0])
from one_life_neural_every_step_v1 import BodyNet,ValueNet
from concurrent.futures import ThreadPoolExecutor
dev='cuda';torch.set_grad_enabled(False);arm=sys.argv[1];d='/var/tmp/oab/neon/one_life_neural_%s_s1_std0.1'%arm
R=torch.load(d+'/life_rows.pt',map_location=dev,weights_only=False);S,A=R['S'].float(),R['A'].float();Y=torch.cat([R['Sn'].float()-S,R['R'].float()[:,None]],1)
K=8;E=[gym.make('HalfCheetah-v4').unwrapped for _ in range(K)]
for e in E:e.reset(seed=0)
def true(s,a):                                               # landings and pay of the real body, any batch
    s,a=s.double().cpu().numpy(),a.cpu().numpy();o=np.zeros((len(s),18))
    def go(k):
        for i in range(k,len(s),K):E[k].set_state(np.r_[0.,s[i,:8]],s[i,8:]);x,r,*_=E[k].step(a[i]);o[i]=np.r_[x-s[i],r]
    with ThreadPoolExecutor(K) as p:list(p.map(go,range(K)))
    return torch.as_tensor(o,device=dev)
def true_slope(s,a,c=.05):
    I=torch.eye(6,device=dev)*c;ap=(a[:,None]+I).clamp(-1,1);am=(a[:,None]-I).clamp(-1,1);w=(ap-am).sum(-1);r=lambda x:true(s.repeat_interleave(6,0),x.reshape(-1,6)).reshape(-1,6,18)
    return (r(ap)-r(am))/w[...,None]                         # rows, acts, outputs
class Ck:
    def __init__(z,ep):
        C=torch.load(d+'/ckpt_ep%02d.pt'%ep,map_location=dev,weights_only=False);z.n=C['step'];z.om,z.os,z.ym,z.ys=[C[k].to(dev).float() for k in('obs_mean','obs_std','y_mean','y_std')]
        z.B=BodyNet(17,6,C['args']['body_width']).to(dev);z.B.load_state_dict(C['body']);z.V=ValueNet(17,C['args']['h_width']).to(dev);z.V.load_state_dict(C['value'])
        z.trunk=z.B.net[:-1];W=z.B.net[-1];z.W=torch.cat([W.weight,W.bias[:,None]],1).T.double()
        f=z.feat(S[:z.n],A[:z.n]);y=((Y[:z.n]-z.ym)/z.ys).double();L,U=torch.linalg.eigh(f.T@f);L=L.clamp(min=0);Z=U.T@f.T@y;n=z.n;rs=torch.logspace(-8,6,85,device=dev,dtype=torch.float64)
        s2=((y*y).sum(0)[None]-((Z**2)[None]/(L[None,:,None]+rs[:,None,None])).sum(1)).clamp(min=1e-12)/n
        r=rs[(-.5*n*torch.log(s2)).sum(1).sub(9*(torch.log(L[None]+rs[:,None]).sum(1)-len(L)*torch.log(rs))).argmax()];z.M=(U/(L+r))@U.T
        q=slice(n,n+1000);fq=z.feat(S[q],A[q]);z.lev=((fq@z.M)*fq).sum(1);z.e2=(((Y[q]-z.ym)/z.ys).double()-fq@z.W)**2
    def f1(z,s,a):return torch.cat([z.trunk(torch.cat([((s-z.om)/z.os).clamp(-10,10),a],-1)),torch.ones_like(a[...,:1])],-1)
    def feat(z,s,a):return z.f1(s,a).double()
    def J(z,s,a):return vmap(jacfwd(z.f1,1))(s,a).transpose(1,2).double()   # rows, acts, features
def fit(l,e2):
    x=torch.stack([torch.log(e2.mean(0)*.5+1e-9),torch.log(e2.mean(0)*.5/l.mean()+1e-9)]).requires_grad_(True);o=torch.optim.LBFGS([x],max_iter=200,line_search_fn='strong_wolfe')
    def c():
        o.zero_grad();v=x[0].exp()+x[1].exp()*l[:,None];t=(v.log()+e2/v).mean();t.backward();return t
    with torch.enable_grad():o.step(c)
    return x.detach().exp()
rk=lambda x:x.argsort().argsort().double()
def rc(x,y):return float(torch.corrcoef(torch.stack([rk(x),rk(y)]))[0,1])
D={e:Ck(e) for e in(2,5,10,15)};torch.manual_seed(0)
for pe,ep in((2,5),(5,10),(10,15)):
    z,p=D[ep],D[pe];a,b=fit(p.lev,p.e2);n=z.n;i=torch.arange(n,n+500,device=dev);j=i+500
    s,m,sj,mj=S[i],A[i],S[j],A[j];Jj=z.J(sj,mj);Tj=true_slope(sj,mj)/z.ys.double();err=Jj@z.W-Tj;back=torch.cos(sj[:,1])<0
    sv=torch.einsum('raf,fg,rag->ra',Jj,z.M,Jj);pv=sv[...,None]*b
    with torch.enable_grad():
        l=(sj+Y[j][:,:-1]).requires_grad_(True);w=torch.cat([torch.autograd.grad(z.V(l,z.om,z.os).sum(),l)[0],torch.ones(500,1,device=dev)],1).double()*z.ys   # value of each output
    def sc(W):
        e=Jj@W-Tj;q=torch.einsum('rao,ro->ra',Jj@W,w);t=torch.einsum('rao,ro->ra',Tj,w);return 'err/true size %.2f | cos of pay slope %.3f (contact velocities .. all) %.2f'%(float((e**2).sum()/(Tj**2).sum())**.5,float(torch.nn.functional.cosine_similarity(q,t).mean()),float((e[...,8:17]**2).sum()/(e**2).sum()))
    r=lambda k:float((err[k]**2/pv[k]).mean()) if k.any() else float('nan')
    print('%s ep%02d back %.2f | slope belief: rank with true slope error over places %.2f, over outputs %.2f | err^2/expected up %.2f back %.2f'%(arm,ep,back.double().mean(),rc(pv.sum((1,2)),(err**2).sum((1,2))),rc(pv.mean((0,1)),(err**2).mean((0,1))),r(~back),r(back)));print('   before          ',sc(z.W),flush=True)
    Js=z.J(s,m);H=torch.einsum('raf,rag->fg',Jj*0+Js,Js);Q=torch.einsum('raf,fg,rbg->rab',Js,z.M@H@z.M,Js);ev,U=torch.linalg.eigh(Q);sg=torch.randn(500,1,device=dev).sign()
    print('   share of the largest of 6 axes %.2f'%float((ev[:,-1]/ev.sum(1)).mean()))
    X=torch.randn(500,6,device=dev);X=X/X.norm(dim=1,keepdim=True);c=6**.5
    for k,dep in(('none',0*X),('all axes .1',.1*c*X),('all axes .3',.3*c*X),('largest axis .1',.1*c*sg*U[:,:,-1].float()),('largest axis .3',.3*c*sg*U[:,:,-1].float())):
        x=(m+dep).clamp(-1,1);f=z.feat(s,x);y=(true(s,x)-z.ym)/z.ys;e=y-f@z.W;G=f@z.M@f.T;W=z.W.clone()
        for o in range(18):W[:,o]+=z.M@f.T@torch.linalg.solve(G+a[o]/b[o]*torch.eye(500,device=dev,dtype=torch.float64),e[:,o])
        print('   %-16s'%k,sc(W),flush=True)

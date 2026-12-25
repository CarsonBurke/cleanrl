"""DIAGNOSTIC, not part of the method (starts from chosen simulator states). How well does a critic follow two frozen selves, and a jump between them,
at each horizon? Critics only: v3_full's 200k actor is evaluated for 100k updates on 100k steps it lives, then its 300k actor (rolling now pays) for
100k more on 100k further steps. Same losses, wants, LAP, clipping and twin critics as the trainer; no 'become' (but see set 3). Encoder frozen (300k).
Truth is the discounted pay of the same smoothed policy, 5000 steps long, so what is left is fit + min. No returns of a learner are compared.
variant = (gamma, updates between target copies, pay centred on its replay mean, target from the min or the mean of the twins)
usage: python track.py [SEED = variant set, 0, 1 2 or 3]
2: four independent critics per setting, reported every 5k updates. 3: with the trainer's 'become'; truth is then what a life earns that goes on as
another drawn self whenever that critic says so, simulated with each trained critic"""
import sys,glob,json,time,numpy as np,torch,gymnasium as gym,importlib.util
import torch.nn.functional as F
sys.path.insert(0,"."); torch.set_num_threads(2)
s=importlib.util.spec_from_file_location("t","cleanrl/td7/selves/td7_practice_value_v4.py"); T=importlib.util.module_from_spec(s); sys.modules["t"]=T; s.loader.exec_module(T)
SETS={"0":[(.99,250,0,"min"),(.99,50,0,"min"),(.99,250,0,"mean"),(.99,50,0,"mean"),(.995,250,0,"min"),(.995,250,1,"min"),(.995,50,0,"min"),(.995,50,1,"min"),(.998,250,0,"min"),(.998,50,0,"min"),(.998,50,1,"min"),(.999,50,1,"min")],
"1":[(.99,250,0,"min"),(.99,250,0,"mean"),(.995,250,0,"mean"),(.995,150,0,"mean"),(.995,50,0,"mean"),(.998,250,0,"mean"),(.998,50,0,"mean"),(.998,50,1,"mean"),(.999,50,0,"mean"),(.999,50,1,"mean")],
"2":[(.99,250,0,"mean")]*4+[(.99,50,0,"mean")]*4+[(.998,50,0,"mean")]*4,
"3":[(.99,250,0,"mean"),(.99,50,0,"mean")]+[(.99,50,0,"mean")]+[(.998,50,0,"mean")]*3}  # set 1 repeats two of set 0 with another seed
SEED=int(sys.argv[1]) if len(sys.argv)>1 else 0; VAR=SETS[str(SEED)]; BECOME=SEED==3
V,B,dev=len(VAR),256,"cuda"; gam=torch.tensor([v[0] for v in VAR],device=dev); cen=torch.tensor([float(v[2]) for v in VAR],device=dev); usemin=torch.tensor([v[3]=="min" for v in VAR],device=dev)
D=glob.glob("runs/*practice_value_v3_full__1__*")[0]; plans=[json.loads(l) for l in open(D+"/plan.jsonl")]; rng=np.random.default_rng(SEED); torch.manual_seed(SEED)
def load(st):
    sv=torch.load(f"{D}/pay_{st}.cleanrl_model",map_location="cpu",weights_only=False); E=T.Encoder(25,6);A=T.Actor(25,6,18,state_dependent=True); E.load_state_dict(sv["fixed_encoder"]);A.load_state_dict(sv["actor"]); P=T.HostPolicy(E,A);P.refresh()
    return E.to(dev).requires_grad_(False),A.to(dev).requires_grad_(False),P,np.array(min(plans,key=lambda p:abs(p["step"]-int(st)))["share"]),sv
S={st:load(st) for st in ("200000","300000")}; sv=S["300000"][4]; sense=T.make_sense(sv["positions"]); EC=S["300000"][0]; scale=sv["change_scale"].to(dev)
N=50; envs=[gym.make("HalfCheetah-v4").unwrapped for _ in range(N)]; e=np.eye(18,dtype=np.float32); W45=((e[0]+e[2])*.5**.5).astype(np.float32)
def live(st,eps=2):
    _,_,P,share,_=S[st]; share=share/share.sum(); R=[]
    for k in range(eps):
        o=np.stack([v.reset(seed=int(rng.integers(1<<30)))[0] for v in envs]); W=np.stack([T.draw_want(rng,17,True,share)[0] for _ in envs])
        for t in range(1000):
            for i in np.flatnonzero(rng.random(N)<.01): W[i]=T.draw_want(rng,17,True,share)[0]
            x=sense(o); m,l=P(x,W); a=np.clip(m+np.exp(l)*rng.standard_normal(m.shape),-1,1).astype(np.float32); out=[v.step(b) for v,b in zip(envs,a)]; o2=np.stack([b[0] for b in out]); R.append(np.concatenate([x,a,sense(o2),(o2-o),np.array([[b[1]] for b in out])],1).astype(np.float32)); o=o2
    return torch.tensor(np.concatenate(R),device=dev)
def truth(st):
    P=S[st][2]; o=np.stack([v.reset(seed=6000+i)[0] for i,v in enumerate(envs)]); snap=lambda:[(v.data.qpos.copy(),v.data.qvel.copy(),v.data.qacc_warmstart.copy()) for v in envs]; st0=snap()
    for t in range(150): o=np.stack([v.step(a)[0] for v,a in zip(envs,P(sense(o),np.repeat(e[:1],N,0))[0])])
    out={}
    for lab,Z in (("rest",st0),("running",snap())):
        for w,nm in ((e[0],"pay"),(W45,"45")):
            for v,(p,q,ws) in zip(envs,Z): v.set_state(p,q); v.data.qacc_warmstart[:]=ws
            o=np.stack([v._get_obs() for v in envs]); o0=sense(o); r=np.zeros((5000,N))
            for t in range(5000): a=np.clip(P(sense(o),np.repeat(w[None],N,0))[0]+np.clip(.2*rng.standard_normal((N,6)),-.5,.5),-1,1); x=[v.step(b) for v,b in zip(envs,a)]; o=np.stack([b[0] for b in x]); r[t]=[b[1] for b in x]
            g=lambda y:(y**np.arange(5000)[:,None]*r).sum(0).mean()+y**5000/(1-y)*r[1000:].mean(); out[lab,nm]=(torch.tensor(o0,device=dev),torch.tensor(w,device=dev),np.array([g(v[0]) for v in VAR]),r[1000:].mean())
    return out
data={st:live(st) for st in S}; true={st:truth(st) for st in S}; print("data",[tuple(d.shape) for d in data.values()],"steady pay",{(st,)+k:round(v[3],1) for st in true for k,v in true[st].items()},flush=True)
class Net(torch.nn.Module):
    def __init__(s):
        super().__init__(); s.q0=T.EnsembleLinear(2*V,25+6+18,256); s.q1=T.EnsembleLinear(2*V,512+256+18,256); s.q2=T.EnsembleLinear(2*V,256,256); s.q3=T.EnsembleLinear(2*V,256,18)
    def forward(s,x,a,zsa,zs,w):  # (V,B,.) -> (V,2,B,18)
        r=lambda y:y.repeat_interleave(2,0); h=T.avg_l1_norm(s.q0(r(torch.cat([x,a,w],2)))); h=F.elu(s.q1(torch.cat([h,r(torch.cat([zsa,zs,w],2))],2))); return s.q3(F.elu(s.q2(h))).view(V,2,x.shape[1],18)
Q,QT=Net().to(dev),Net().to(dev); QT.load_state_dict(Q.state_dict()); QT.requires_grad_(False); opt=torch.optim.Adam(Q.parameters(),lr=3e-4,fused=True)
def wants(cum):
    n=V*B; u=torch.rand(3,n,device=dev); an=(u[0]<.5).float()*(2*u[1]).clamp(max=1)*np.pi/2; r=torch.searchsorted(cum,u[2]*cum[-1]).clamp(max=33); w=torch.zeros(n,18,device=dev); w[:,0]=torch.where(an<np.pi/2,an.cos(),0.); return w.scatter(1,(1+r%17)[:,None],(an.sin()*torch.where(r<17,1.,-1.))[:,None]).view(V,B,18)
f=lambda m,*x:m(*[y.reshape(V*B,-1) for y in x])
def loss_fn(b,zs,zsa,z2a,z2,p,q,o,noise,c,lo,hi,A):
    x,a,x2,ch,r=b[...,:25],b[...,25:31],b[...,31:56],b[...,56:73],b[...,73:]
    with torch.no_grad():
        a2=(f(A,x2,z2a,p)[0].view(V,B,6)+(noise*.2).clamp(-.5,.5)).clamp(-1,1); psi2=QT(x2,a2,EC.zsa(z2.reshape(V*B,-1),a2.reshape(V*B,6)).view(V,B,-1),z2,p)
        if BECOME:
            ao=(f(A,x2,z2a,o)[0].view(V,B,6)+(noise*.2).clamp(-.5,.5)).clamp(-1,1); psio=QT(x2,ao,EC.zsa(z2.reshape(V*B,-1),ao.reshape(V*B,6)).view(V,B,-1),z2,o); j=lambda y:(y*p[:,None]).sum(3).mean(1); psi2=torch.where((j(psio)>j(psi2))[:,None,:,None],psio,psi2)
        felt=torch.cat([r-c[:,None,None],ch*scale],2)
        def tgt(j): y=(psi2*j[:,None]).sum(3); return (felt*j).sum(2)+gam[:,None]*torch.where(usemin[:,None],y.min(1)[0],y.mean(1)).clamp(lo[:,None],hi[:,None])
        tp,tq=tgt(p),tgt(q)
    psi=Q(x,a,zsa,zs,p); dp=((psi*p[:,None]).sum(3)-tp[:,None]).abs(); dq=((psi*q[:,None]).sum(3)-tq[:,None]).abs(); h=lambda d:torch.where(d<1,.5*d*d,d).sum(1).mean(1)
    return .5*(h(dp)+h(dq)).sum(),torch.maximum(dp,dq).detach().max(1)[0],torch.maximum(tp.max(1)[0],tq.max(1)[0]),torch.minimum(tp.min(1)[0],tq.min(1)[0])
loss_c=torch.compile(loss_fn,dynamic=False)
@torch.no_grad()
def report(st,n,c):
    E,A=S[st][:2]; M=8; res={}
    for k,(x,w,tr,_) in true[st].items():
        x=x.repeat_interleave(M,0); w=w.expand(len(x),-1); a=(A(x,E.zs(x),w)[0]+(.2*torch.randn(len(x),6,device=dev)).clamp(-.5,.5)).clamp(-1,1); z=EC.zs(x); y=Q(*[u.expand(V,-1,-1) for u in (x,a,EC.zsa(z,a),z,w)])[...,0]; gap=(y[:,0]-y[:,1]).abs().mean(1).cpu().numpy(); y=y.mean(2)+(c/(1-gam))[:,None]; res[k]=(y.mean(1).cpu().numpy(),tr,gap)
    for i,v in enumerate(VAR):
        r=lambda l:f"{l}: pay {res[l,'pay'][0][i]:6.0f}/{res[l,'pay'][1][i]:6.0f} roll {res[l,'45'][0][i]:6.0f}/{res[l,'45'][1][i]:6.0f} twins {res[l,'pay'][2][i]:4.0f} {res[l,'45'][2][i]:4.0f} diff {res[l,'45'][0][i]-res[l,'pay'][0][i]:+6.0f}/{res[l,'45'][1][i]-res[l,'pay'][1][i]:+6.0f}"
        print(f"{st[:3]}k +{n//1000:3d}k {str(v):28s} {r('running')} | {r('rest')}",flush=True)
MAX=2*len(data["200000"]); pr=torch.zeros(V,MAX,device=dev); mx=torch.ones(V,device=dev); c=torch.zeros(V,device=dev); lo,hi=torch.full((V,),0.,device=dev),torch.zeros(V,device=dev); rlo,rhi=torch.full((V,),1e8,device=dev),torch.full((V,),-1e8,device=dev); D_=torch.zeros(0,74,device=dev); t0=time.time(); per=[v[1] for v in VAR]
for st in ("200000","300000"):
    E,A,_,share,_=S[st]; n0=len(D_); D_=torch.cat([D_,data[st]]); pr[:,n0:len(D_)]=mx[:,None]; cum=torch.tensor(np.cumsum(share),dtype=torch.float32,device=dev); X2=D_[:,31:56]; ch=lambda fn,*x:torch.cat([fn(*[y[i:i+20000] for y in x]) for i in range(0,len(D_),20000)])
    ZS=ch(EC.zs,D_[:,:25]); ZSA=ch(EC.zsa,ZS,D_[:,25:31]); Z2=ch(EC.zs,X2); Z2A=ch(E.zs,X2); lossf=loss_c
    for n in range(1,100001):
        cs=pr[:,:len(D_)].cumsum(1); ix=torch.searchsorted(cs,torch.rand(V,B,device=dev)*cs[:,-1:]).clamp(max=len(D_)-1); p,q=wants(cum),wants(cum); noise=torch.randn(V,B,6,device=dev)
        L,td,a_,b_=lossf(D_[ix],ZS[ix],ZSA[ix],Z2A[ix],Z2[ix],p,q,wants(cum),noise,c,lo,hi,A); opt.zero_grad(); L.backward(); opt.step()
        rhi=torch.maximum(rhi,a_); rlo=torch.minimum(rlo,b_); y=td.clamp(min=1)**.4; pr.scatter_(1,ix,y); mx=torch.maximum(mx,y.max(1)[0])
        if n%50==0:
            m=torch.tensor([n%u==0 for u in per],device=dev)
            with torch.no_grad():
                for a_,b_ in zip(QT.parameters(),Q.parameters()): a_.copy_(torch.where(m.repeat_interleave(2)[:,None,None],b_,a_))
            hi,lo=torch.where(m,rhi,hi),torch.where(m,rlo,lo); mx=torch.where(m,pr.max(1)[0],mx); c=torch.where(m,cen*D_[:,-1].mean(),c); torch.cuda.synchronize()
        if n in (5000,10000,25000,50000,75000,100000) or SEED==2 and n%5000==0: print("time",round(time.time()-t0)); report(st,n,c)
@torch.no_grad()
def live_become(st,i,H=3000):
    """Pay of lives that switch as critic i's backup does: a fresh self is drawn each step and taken when the present self rates it higher."""
    E,A=S[st][:2]; g=VAR[i][0]; sh=torch.tensor(np.cumsum(S[st][3]),dtype=torch.float32,device=dev); one=[p[2*i:2*i+2] for p in Q.parameters()]
    def psi(x,a,w): z=EC.zs(x); r=lambda y:y.expand(2,-1,-1); h=T.avg_l1_norm(torch.baddbmm(one[1],r(torch.cat([x,a,w],1)),one[0])); h=F.elu(torch.baddbmm(one[3],torch.cat([h,r(torch.cat([EC.zsa(z,a),z,w],1))],2),one[2])); return torch.baddbmm(one[7],F.elu(torch.baddbmm(one[5],h,one[4])),one[6]).mean(0)
    for k,(x0,w0,_,_) in true[st].items():
        if k[0]=="running": continue
        for j,v in enumerate(envs): v.reset(seed=6000+j)
        o=np.stack([v._get_obs() for v in envs]); w=w0.expand(N,-1).clone(); R=np.zeros((H,N)); sw=0.
        for t in range(H):
            x=torch.tensor(sense(o),device=dev); z=E.zs(x); eps=(.2*torch.randn(N,6,device=dev)).clamp(-.5,.5); a=(A(x,z,w)[0]+eps).clamp(-1,1)
            if t==0: v0=psi(x,a,w)[:,0].mean().item()
            else:
                d=wants(sh)[0][:N]; b=(A(x,z,d)[0]+eps).clamp(-1,1); go=(psi(x,b,d)*w).sum(1)>(psi(x,a,w)*w).sum(1); w=torch.where(go[:,None],d,w); a=torch.where(go[:,None],b,a); sw+=go.float().mean().item()
            out=[v.step(y) for v,y in zip(envs,a.cpu().numpy())]; o=np.stack([y[0] for y in out]); R[t]=[y[1] for y in out]
        tr=(g**np.arange(H)[:,None]*R).sum(0).mean()+g**H/(1-g)*R[1000:].mean(); print(f"become {st[:3]}k {VAR[i]} {k}: critic {v0:.0f}, lived {tr:.0f}, pay/step {R[1000:].mean():.1f}, switches per 100 steps {100*sw/H:.1f}",flush=True)
if BECOME:
    for i in range(V): live_become("300000",i)

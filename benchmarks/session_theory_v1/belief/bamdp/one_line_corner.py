# One hidden number v, best pay |v|, belief normal (mean m, known p); a telling t costs a*t, living tells f an episode.
# Agent: least of a*t + weight * (certainty loss of the NEXT belief, in the mean over its answer). Nothing else.
#   done: weight = episodes done + 1 (N not told). left: weight = episodes left.
#   slope: the older rule: ask while n/(p(p+n f)) * density on the corner > a (n left), 1/(4(m^2+1/p)) at a time.
# Belief courses are followed by the law of the mean; no worlds needed.
import torch, math, numpy as np
torch.manual_seed(1); D='cuda'; N=20000; L=1500
def g(z):  # E(Y-z)+ for normal Y, z>=0, over its density form
    z=z.abs(); return torch.exp(-z*z/2)/math.sqrt(2*math.pi)*(1-z*math.sqrt(math.pi/2)*torch.special.erfcx(z/math.sqrt(2))).clamp_min(0)
def cert(m,w): s=w.clamp_min(1e-30).sqrt(); return 2*s*g(m/s)
Rs=[.5,1,1.35,2,5,20]; Zs=[0,1,2,3]; Fs=[0,1,10,100,1000]
cfg=torch.tensor([(R,z,F) for R in Rs for z in Zs for F in Fs],device=D,dtype=torch.float32)
R,z0,F=[cfg[:,i:i+1] for i in range(3)]; a=N/R**3; f=F/N
grid=torch.cat([torch.zeros(1),torch.logspace(-4,3,43)]).to(D)
def live(kind):
    n=len(cfg); m=z0.expand(n,L).clone(); p=torch.ones(n,L,device=D); lost=torch.zeros(n,L,device=D); asked=torch.zeros(n,L,device=D)
    for k in range(N):
        left=N-1-k; lost+=cert(m,1/p)
        if kind=='slope':
            dens=torch.exp(-m*m*p/2)*(p/(2*math.pi)).sqrt(); t=torch.where(left/(p*(p+left*f))*dens>a,.25/(m*m+1/p),0.)
        else:
            W=(k+1) if kind=='done' else left
            T=p[...,None]*grid; u=1/p[...,None]-1/(p[...,None]+f[...,None]+T)
            c=a[...,None]*T-W*cert(m[...,None],u); t=T.gather(2,c.argmin(2,keepdim=True))[...,0]
        lost+=a*t; asked+=t; q=p+f+t; u=(1/p-1/q).clamp_min(0); m=m+u.sqrt()*torch.randn_like(m); p=q
    return lost.mean(1).cpu().numpy(), (lost.std(1)/L**.5).cpu().numpy()
# best agent for f=0, no wait: stop or a small ask, back over p
def best(R):
    a=N/R**3; x=np.linspace(0,10,2001); P=np.exp(np.arange(0,math.log(400*max(R,1)**2)+3,.02)); h,wt=np.polynomial.hermite_e.hermegauss(21); wt/=wt.sum()
    G=lambda p: N*cert(torch.tensor(x/p**.5),torch.full((len(x),),1/p,dtype=torch.float64)).numpy()
    V=G(P[-1])
    for p,q in zip(P[-2::-1],P[:0:-1]):
        r=q/p; y=np.abs(x[:,None]*r**.5+(r-1)**.5*h); V=np.minimum(G(p),a*(q-p)+(np.interp(y,x,V,right=0)*wt).sum(1))
    return [float(np.interp(z,x,V)) for z in Zs]
B=np.array([best(r) for r in Rs]); out={k:live(k) for k in ('done','left','slope')}
sh=(len(Rs),len(Zs),len(Fs)); wait=cert(z0,torch.ones_like(z0)).cpu().numpy().reshape(sh)
print('N',N,'lives',L,'| F=0: loss / best agent without waits (its loss + first episode)')
for i,r in enumerate(Rs):
    print(f'width {r:5}',*[f"z{z}: "+' '.join(f"{k} {out[k][0].reshape(sh)[i,j,0]/(B[i,j]+wait[i,j,0]):.2f}" for k in out)+' |' for j,z in enumerate(Zs)])
print('living shows F: loss of done and left over that of slope (counted ahead)')
for l,Fv in enumerate(Fs[1:],1):
    for i,r in enumerate(Rs):
        s=out['slope'][0].reshape(sh)[i,:,l]; print(f'F {Fv:5} width {r:5}',*[f"z{z}: done {out['done'][0].reshape(sh)[i,j,l]/s[j]:.2f} left {out['left'][0].reshape(sh)[i,j,l]/s[j]:.2f} |" for j,z in enumerate(Zs)])
print('largest standard error, share of loss',max(float((v[1]/v[0]).max()) for v in out.values()))

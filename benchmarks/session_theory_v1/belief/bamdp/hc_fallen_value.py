"""Is the spread of h a gap between lying on the back and running? Reads saved lives only."""
import sys,glob,os,torch
sys.path.insert(0,'/var/tmp/oab/neon')
from one_life_neural_every_step_v1 import ActorNet,BodyNet,ValueNet
d=sys.argv[1];dev='cuda';torch.set_grad_enabled(False)
R=torch.load(d+'/life_rows.pt',map_location=dev,weights_only=False)
print({k:(tuple(v.shape) if hasattr(v,'shape') else v) for k,v in R.items()})
g=lambda *n:next(R[k] for k in n if k in R)
s=g('S').float();r=g('R').float();N=len(s)
pitch=s[:,1];c=torch.cos(pitch);E=N//1000
print('ep   ret  share on back(cos pitch<0)  pay on back / upright')
for e in range(E):
    q=slice(e*1000,(e+1)*1000);b=c[q]<0;f=lambda m:float(r[q][m].mean()) if m.any() else float('nan')
    print(e,round(float(r[q].sum())),round(float(b.float().mean()),3),round(f(b),2),round(f(~b),2),'end back',bool(b[-1]))
for p in sorted(glob.glob(d+'/ckpt_ep*.pt')):
    C=torch.load(p,map_location=dev,weights_only=False);n=int(p[-5:-3])*1000+1000
    if p.endswith('02.pt'):print({k:(type(v).__name__) for k,v in C.items()})
    sd=C.get('value') or C.get('h') ;w=[v for k,v in sd.items() if v.ndim==2][0].shape[0]
    V=ValueNet(17,w).to(dev);V.load_state_dict(sd)
    om=C.get('obs_mean');os_=C.get('obs_std')
    h=V(s[:n],om.to(dev).float(),os_.to(dev).float());b=c[:n]<0
    print(os.path.basename(p),'std h all %.1f | upright: std %.1f mean %.1f | back: n %d std %.1f mean %.1f | rho %s'%(h.std(),h[~b].std(),h[~b].mean(),int(b.sum()),h[b].std() if b.sum()>1 else 0,h[b].mean() if b.any() else 0,C.get('rho')),'| share of variance between the two: %.2f'%float(1-(h[~b].var()*(~b).sum()+(h[b].var()*b.sum() if b.sum()>1 else 0))/(h.var()*n)))
    pct=torch.quantile(h,torch.tensor([.01,.1,.5,.9,.99],device=dev));print('    quantiles',[round(float(x),1) for x in pct])

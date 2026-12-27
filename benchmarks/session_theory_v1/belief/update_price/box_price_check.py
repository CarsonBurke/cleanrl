# best_reply and the expected gain from one Gaussian row against brute force.
import sys,torch,numpy as np
sys.path.insert(0,'cleanrl');sys.argv=['x']
from td7_whole_life_v2 import best_reply,TD7Agent
torch.set_default_dtype(torch.float64);g=torch.Generator().manual_seed(0);Z=torch.special.ndtri((torch.arange(4000001)+.5)/4000001)
for m,t,a,K in((.3,.2,.5,1.),(2.,.5,.97,.1),(-.1,3.,-.9,.7),(.0,.01,1.,2.)):
    s=m+t*Z;z=(s/K).clamp(-1-a,1-a);b=(s*z-.5*K*z*z).mean();T=lambda x:torch.tensor(x);f=best_reply(T(m),T(t),T(a),T(K));z0=min(max(m/K,-1-a),1-a);k=TD7Agent.known(T([[[m]]]),T([[a]]),T(K)).item()
    print('m %.2f t %.2f act %.2f bend %.1f: %.7f brute %.7f | known slope %.7f, brute %.7f'%(m,t,a,K,f,b,k,m*z0-.5*K*z0*z0))
m=torch.randn(4000,generator=g)*20;a=torch.rand(4000,generator=g)*2-1;t=torch.logspace(-8,2,4000).requires_grad_(True);K=torch.tensor(5.)
h=best_reply(m,t,a,K)-TD7Agent.known(m[:,None,None],a[:,None],K)[0,:,0] if False else best_reply(m,t,a,K)-best_reply(m,t*0,a,K);h.sum().backward()
print('double: finite',torch.isfinite(h).all().item(),torch.isfinite(t.grad).all().item(),'| worst negative gain times 400,000 rows: %.1e'%(h.min().item()*4e5))

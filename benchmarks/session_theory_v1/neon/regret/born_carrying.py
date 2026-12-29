"""Item 227. Astra's trap: fresh Z_t; only later use is Z_(t-1); state m'=Mm+WZ+unit noise, r slots, price .5 a nat held.
W=0 costs 1 a turn and is a strict trap for |M|<=1/4. Steady floor .5+.5 ln2=.8466 (spread 1/2 in Z_t and in Z_(t-1));
here turn 0 is not charged, which makes the floor of this run (10*.8466+.5966)/11=.8239.
Start: W=1e-2 noise, M a random matrix scaled to spectral radius rho (its norm is larger). Adam, 40 starts a cell, r slots.
Guess before the run: rho .1 all die; rho .9 most escape; more slots help only when the memory is born carrying.
That guess failed with Adam (nearly all escape), so plain gradient was added (second argument sgd): guess, rho .1 dies."""
import torch, sys
torch.set_default_dtype(torch.float64); torch.set_num_threads(1); r=int(sys.argv[1]); how=sys.argv[2]; T=12; n=40
def loss(M,W):
    I=torch.eye(r).expand(n,r,r); C=0*I; K=0*I; p=torch.zeros(n,r); tot=0.
    for t in range(T):
        v=(M@p[:,:,None])[:,:,0]; C=M@C@M.mT+W[:,:,None]*W[:,None,:]+I; K=M@K@M.mT+I; p=W
        if t: tot=tot+1-(v*torch.linalg.solve(C,v)).sum(1)+.25*(torch.logdet(C)-torch.logdet(K))
    return tot/(T-1)
for rho in(.1,.3,.6,.9):
    g=torch.Generator().manual_seed(1); M=torch.randn(n,r,r,generator=g); M=rho*M/torch.linalg.eigvals(M).abs().amax(1)[:,None,None]; nm=torch.linalg.matrix_norm(M,2).median().item()
    W=1e-2*torch.randn(n,r,generator=g); M.requires_grad_(); W.requires_grad_(); o=torch.optim.Adam([M,W],.01) if how=='adam' else torch.optim.SGD([M,W],.2)
    for i in range(2500): l=loss(M,W); o.zero_grad(); l.sum().backward(); o.step()
    l=l.detach(); print(f"{how} slots {r} radius {rho} (norm {nm:.2f}): escaped {(l<.99).sum().item()}/{n}  median loss {l.median().item():.4f}  best {l.min().item():.4f}",flush=True)

"""Item 224. Astra's trap: fresh X,Z each turn; forecast U=X and V=.9V+Z/sqrt2. State of r numbers m'=Mm+N(X,Z)+unit noise.
Loss per turn: squared error of U and V under the best linear read + price*bits held, bits=.5 logdet Cov(m)-.5 logdet Cov(m|inputs).
Exact covariances, T=60 turns, Adam from the trap (M=0, slot 1 writes X only) plus noise of 1e-3. floor: exact, by reverse water-filling: spread price/2 in U and in V
(allowed: each is below its prior and above what the last state plus today's row gives).
Guess before the run: r=1 stays; r=2 leaves the trap and meets the floor."""
import torch, sys
torch.set_default_dtype(torch.float64); torch.set_num_threads(1); T=60
def loss(M,W,pr):
    r=M.shape[0]; I=torch.eye(r); C=torch.zeros(r,r); K=torch.zeros(r,r); v=torch.zeros(r); vv=0.; tot=0.; e=0.
    for t in range(T):
        C=M@C@M.T+W@W.T+I; K=M@K@M.T+I; v=.9*(M@v)+W[:,1]*.5**.5; vv=.81*vv+.5
        B=torch.stack([W[:,0],v],1); err=1+vv-(B*torch.linalg.solve(C,B)).sum(); e=e+err; tot=tot+err+pr*.5*(torch.logdet(C)-torch.logdet(K))
    return tot/T,e/T
def fit(r,pr,seed,trap):
    g=torch.Generator().manual_seed(seed); s=1e-3 if trap else .5
    M=s*torch.randn(r,r,generator=g); W=s*torch.randn(r,2,generator=g)
    if trap: W[0,0]+=max(1e-2,2/pr-1)**.5
    M.requires_grad_(); W.requires_grad_(); o=torch.optim.Adam([M,W],.02); st=loss(M,W,pr)
    for i in range(3000): l,e=loss(M,W,pr); o.zero_grad(); l.backward(); o.step()
    return [st[0].item(),l.item(),e.item()]
pr=float(sys.argv[1]); job=sys.argv[2]
if job=='floor':
    from math import log
    q=pr/2; vv=0.; f=0.
    for t in range(T): vv=.81*vv+.5; f+=(q*(1+log(1/q))+q*(1+log(vv/q)))/T
    print(f"price {pr} exact floor: {f:.4f}  (forecast error {pr:.4f})")
else: a=fit(int(job),pr,1,True); print(f"price {pr} from the trap, r={job}: loss {a[0]:.4f} -> {a[1]:.4f}  (forecast error {a[2]:.4f})")

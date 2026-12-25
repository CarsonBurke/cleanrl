"""Own test of the ladder. (1) Scale-separated game: from place t, digs are drawn from d[t]; D_k(t)= expected dig cost until fin k t is reached.
Best k-block costs 2^h. ratio = max over t and targets e of E[cost to reach e]/shortest cost.  (2) exact finite-lam ladder, with mpmath-free python Fractions/mpf."""
import sys, torch, math
torch.set_num_threads(2); torch.set_default_dtype(torch.float64)
def game(L,P,steps,seed):
    M=P*4**(L-1)               # P top blocks
    fin=[[ (t//4**h+1)*4**h for h in range(L)] for t in range(M)]
    # cheapest cost from t to reach >= e
    INF=1e18
    best=torch.full((M+1,M+1),0.0)
    for t in range(M-1,-1,-1):
        for e in range(t+1,M+1):
            best[t,e]=min(2**h+(best[fin[t][h],e].item() if fin[t][h]<e else 0) for h in range(L))
    idx=torch.tensor(fin); c=torch.tensor([2.0**h for h in range(L)])
    mask=torch.triu(torch.ones(M+1,M+1),1)[:M]>0
    def ratios(d):
        rows=[None]*(M+1); rows[M]=torch.zeros(M+1)
        for t in range(M-1,-1,-1):
            r=(d[t]*c).sum()+sum(d[t,h]*rows[fin[t][h]] for h in range(L))
            rows[t]=torch.where(mask[t],r,torch.zeros(()))
        U=torch.stack(rows[:M]); return (U/best[:M].clamp(min=1))[mask]
    eq=(1/c)/(1/c).sum(); a=ratios(eq.expand(M,L)).max().item()
    g=torch.Generator().manual_seed(seed)
    x=(torch.log(eq).expand(M,L)+0.05*torch.randn(M,L,generator=g)).clone().requires_grad_()
    opt=torch.optim.Adam([x],lr=0.03); b=1e9
    for i in range(steps):
        r=ratios(torch.softmax(x,1)); m=r.max().item(); b=min(b,m)
        T=20+200*i/steps
        loss=torch.logsumexp(T*r,0)/T; opt.zero_grad(); loss.backward(); opt.step()
        if i==steps//2:
            for q in opt.param_groups: q['lr']=0.005
    # one rule for ONE prior (t=0): grow blocks: from 0 dig 4^0, then 4^1, ...
    s=0;tot=0;h=0;w=0
    while s<M:
        n=fin[s][h];tot+=2**h
        w=max(w,max(tot/best[0,e].item() for e in range(s+1,n+1))); s=n; h=min(h+1,L-1)
    print(f"L {L} top blocks {P} places {M}: equal loss shares {a:.4f}  best rule found, all starts {b:.4f}  rule made for start 0 only {w:.4f}",flush=True)
if __name__=="__main__": game(int(sys.argv[1]),int(sys.argv[2]),int(sys.argv[3]),1)

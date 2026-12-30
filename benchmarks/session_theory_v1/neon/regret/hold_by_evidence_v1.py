"""Is the trap of 283/322 the small memory's or the small step's?  Exact small bodies, no learning run.
M habits th_i <- g_i th_i + y_i (worth c_i), r numbers of memory.  Ceiling for ANY linear memory of r numbers: the r largest
c_i/(1-g_i^2) (best rank-r map from the whole past to today's wanted answers).
 slope  : ascent on the exact life pay in the write (a, b), reader always at its best (a gift to the slope).
 shown  : each wanted answer is shown after use; evidence = running mean of c_i th_i^2; hold the r largest.
 free   : the same slope steps, but the write may weigh every past row freely (rank-r map past -> wants), not by a recurrence.
 hidden : only a summed result is shown; a candidate's effect shows only while it is held; hold the r of best standing."""
import sys, numpy as np, torch
torch.set_default_dtype(torch.float64); torch.set_num_threads(2)
part=sys.argv[1]; STEPS=int(sys.argv[2]) if len(sys.argv)>2 else 4000; RS=[int(x) for x in sys.argv[3].split(",")] if len(sys.argv)>3 else [1,2,4,8]; g0=torch.Generator().manual_seed(1); rng=np.random.default_rng(1)
def bodies(n,M):
    g=rng.uniform(0,.97,(n,M)); F=np.exp(rng.normal(0,.5,(n,M))); return g,F*(1-g*g),F   # F = worth a turn if held
def top(F,r): return np.sort(F,1)[:,::-1][:,:r].sum(1)
def pay(a,b,g,c):                       # a: n,r   b: n,r,M ; explained worth a turn with the best reader
    V=(b@b.transpose(1,2))/(1-a[:,:,None]*a[:,None,:]); C=b/(1-a[:,:,None]*g[:,None,:])
    V=V+1e-9*torch.eye(a.shape[1])*V.diagonal(dim1=1,dim2=2).mean(1)[:,None,None]
    return (c[:,None,:]*C*torch.linalg.solve(V,C)).sum((1,2))
if part=="slope":
    M,n=8,300; g,c,F=bodies(n,M); G,Cc=torch.tensor(g),torch.tensor(c)
    for r in RS:
        for start in ("random","holds r"):
            if start=="random": u=torch.randn(n,r,generator=g0)*.5; b=torch.randn(n,r,M,generator=g0)
            else: u=torch.atanh(G[:,:r]).clone(); b=(torch.eye(r,M)+1e-2*torch.randn(n,r,M,generator=g0))
            u.requires_grad_(); b.requires_grad_(); o=torch.optim.Adam([u,b],lr=.02)
            for s in range(STEPS):
                for q in o.param_groups: q["lr"]=.02 if s<.75*STEPS else .003
                l=-pay(torch.tanh(u),b,G,Cc).sum(); o.zero_grad(); l.backward(); o.step()
            x=pay(torch.tanh(u),b,G,Cc).detach().numpy()/top(F,r)
            print(f"slope r {r} of {M}, start {start}: share of ceiling mean {x.mean():.3f}, worst {x.min():.3f}, stuck (<.99) {(x<.99).mean():.2f}, above ceiling {(x>1+1e-6).sum()}",flush=True)
if part=="shown":
    M,n,T=8,300,20000; g,c,F=bodies(n,M)
    th=rng.normal(size=(n,M))/np.sqrt(1-g*g); S=np.zeros((n,M)); marks={10,100,1000,20000}
    R=(1,2,4); lost={r:np.zeros(n) for r in R}
    for t in range(1,T+1):
        th=g*th+rng.normal(size=(n,M)); S+=c*th*th; o=np.argsort(-S,1)
        for r in R: lost[r]+=top(F,r)-np.take_along_axis(F,o[:,:r],1).sum(1)      # mean worth given up by what is held next
        if t in marks: print("shown  turns",t,"; ".join(f"r {r}: right set {np.mean(np.isclose(np.take_along_axis(F,o[:,:r],1).sum(1),top(F,r))):.2f}, lost so far {lost[r].mean():.1f} turns' worth {lost[r].mean()/top(F,r).mean():.1f}" for r in R),flush=True)
if part=="hidden":
    M,n,T,tau=8,2000,20000,.5
    for r in (1,2,4,8):
        rho=rng.normal(0,tau,(n,M)); m=np.zeros((n,M)); P=np.full((n,M),1/tau**2); s2=1+M*tau**2; I=np.arange(n)[:,None]; tried=np.zeros((n,M),bool)
        for t in range(T):
            k=np.argsort(-(m*m+1/P+1e-9*rng.random((n,M))),1)[:,:r]; tried[I,k]=True
            X=rng.integers(0,2,(n,M))*2-1; y=(rho*X).sum(1)+rng.normal(size=n)
            e=y-(m[I,k]*X[I,k]).sum(1); 
            for j in range(r):                                                  # held effects one at a time, noise bound s2
                p=P[I[:,0],k[:,j]]+1/s2; m[I[:,0],k[:,j]]+=e*X[I[:,0],k[:,j]]/(s2*p); P[I[:,0],k[:,j]]=p
        got=(rho[I,k]**2).sum(1); x=got/top(rho**2,r)
        print(f"hidden r {r} of {M}: share of best mean {x.mean():.3f}, holds the best set {(x>1-1e-9).mean():.2f}, never tried {1-tried.mean():.2f} of candidates",flush=True)
if part=="free":
    M,n,H=8,300,100; g,c,F=bodies(n,M)                                       # past row h of habit i enters the want by sqrt(c) g^h
    K=torch.tensor(np.sqrt(c)[:,:,None]*g[:,:,None]**np.arange(H)); K2=torch.zeros(n,M,M*H)
    for i in range(M): K2[:,i,i*H:(i+1)*H]=K[:,i]
    U,Sg,Vh=torch.linalg.svd(K2,full_matrices=False); C=U*Sg[:,None,:]        # same landscape in the past's own axes
    for r in RS:
        W=(torch.randn(n,r,M,generator=g0)*.1).requires_grad_(); R=(torch.randn(n,M,r,generator=g0)*.1).requires_grad_(); o=torch.optim.Adam([W,R],lr=.02)
        for s in range(STEPS):
            for q in o.param_groups: q["lr"]=.02 if s<.75*STEPS else .003
            l=((C-R@W)**2).sum(); o.zero_grad(); l.backward(); o.step()
        x=((C**2).sum((1,2))-((C-R@W)**2).sum((1,2))).detach().numpy()/(Sg[:,:r]**2).sum(1).numpy()
        print(f"free r {r} of {M}: share of ceiling mean {x.mean():.3f}, worst {x.min():.3f}, stuck (<.99) {(x<.99).mean():.2f}",flush=True)

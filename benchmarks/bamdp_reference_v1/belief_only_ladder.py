"""Ladder in the limit of far-apart dangers. State t; test h costs 2^h and moves t to the end of its block of size 4^h. Horizon e: loss until t >= e."""
import torch,sys
torch.set_default_dtype(torch.float64); torch.set_num_threads(2)
L=int(sys.argv[1]); it=int(sys.argv[2]); M=4**L
cost=torch.tensor([2.0**h for h in range(L)])
nx=[[min((t//4**h+1)*4**h,M) for h in range(L)] for t in range(M)]
inf=float('inf')
def back(f):
    E=[None]*(M+1); E[M]=torch.zeros(M+1)
    ar=torch.arange(M+1)
    for t in range(M-1,-1,-1):
        S=torch.stack([E[u] for u in nx[t]]); E[t]=torch.where(ar>t,f(t,S),torch.zeros(()))
    return torch.stack(E[:M])
OPT=back(lambda t,S:(cost[:,None]+S).min(0).values)
mask=torch.arange(M+1)[None]>torch.arange(M)[:,None]
def ratio(P): 
    E=back(lambda t,S:P[t]@(cost[:,None]+S)); return (E/torch.where(mask,OPT,torch.ones(())))[mask]
q=(1/cost); P=(q/q.sum()).expand(M,L); print('L',L,'equal loss shares',round(ratio(P).max().item(),4),flush=True)
P=torch.full((M,L),1/L); print('L',L,'equal chances',round(ratio(P).max().item(),4),flush=True)
z=torch.log(q/q.sum()).expand(M,L).clone().requires_grad_(True); opt=torch.optim.Adam([z],lr=.03); best=9e9
for i in range(it):
    b=20*2**(5*i/it); r=ratio(torch.softmax(z,1)); m=r.max(); best=min(best,m.item())
    (torch.logsumexp(b*r,0)/b).backward(); opt.step(); opt.zero_grad()
print('L',L,'best rule found',round(best,4),flush=True)

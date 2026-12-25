"""The per-step sd bonus of bonus_form.py in worlds of refreeze.py with 2 to 4 weights: c sqrt(2 log(1+u w) w) |D|, w = phi^T P phi, u = steps left / H,
D = slope of the mean next value in the mean outcome; refreeze at every step or when log det P has fallen by r."""
import sys, math, torch
from pathlib import Path; sys.path.insert(0, str(Path(__file__).parent))
from refreeze_ratio import *
LT = {('T1',2,4):.2699,('T1',4,2):.2594,('T1',8,1):.2526,('T2',2,4):.4078,('T2',4,2):.4385,('T2',8,1):.4432,('T3',2,4):.4239,('T3',4,2):.4907,('T3',8,1):.53632,('T4',2,4):.46658,('T4',4,2):.50657,('T4',8,1):.53650}
def run(w, H, N, W, c, r, lai, kind, gen):
    F, g = setup(w); n, d = W.shape; T = H*N; ar = torch.arange(n, device=dev); _, gaps = told(F, g, H, W)
    Pi = torch.eye(d, device=dev, dtype=f64).expand(n, d, d).clone(); b = torch.zeros(n, d, device=dev, dtype=f64); ld = torch.zeros(n, device=dev, dtype=f64); ld0 = ld.clone(); loss = ld.clone(); G = None
    for t in range(T):
        if t % H == 0: pos = torch.zeros(n, dtype=torch.long, device=dev)
        new = torch.ones(n, dtype=torch.bool, device=dev) if t % H == 0 or r == 0 else ld-ld0 >= r
        P = torch.linalg.inv(Pi); S = (P@b[..., None])[..., 0]; e = 1e-3
        mu = torch.einsum('pak,nk->npa', F, S); ch = lambda m: (prob(m, 1.)*g[None, :, None, :]).sum(-1)
        g1 = ch(mu); d1 = (ch(mu+e)-ch(mu-e))/(2*e); w1 = torch.einsum('pak,nkj,paj->npa', F, P, F)
        if G is None: G, D, B = g1, d1, w1
        else: m = new[:, None, None]; G, D, B = torch.where(m, g1, G), torch.where(m, d1, D), torch.where(m, w1, B)
        ld0 = torch.where(new, ld, ld0); u = (T-1-t)/H
        be = c*torch.sqrt(2*(torch.log1p(u*B) if lai else math.log(1+u))*B); q = D.abs() if kind == 'loc' else (G*(1-G)).sqrt()
        V = torch.zeros(n, 2, device=dev, dtype=f64)
        for h in range(H-t % H):
            up = (.9+V[:, 1]-V[:, 0])[:, None, None]; Q = PAY+G*up+V[:, 0][:, None, None]+be*q*up.abs(); V = Q.max(-1).values.clamp(max=float(h+1))
        a = Q[ar, pos].argmax(-1); loss += gaps[H-t % H-1][ar, pos, a]
        ph = F[pos, a]; k = K[torch.multinomial(prob((W*ph).sum(-1), 1.), 1, generator=gen)[:, 0]]
        ld = ld+torch.log1p((ph*torch.linalg.solve(Pi, ph)).sum(-1)); Pi += ph[:, :, None]*ph[:, None, :]; b += ph*k[:, None]; pos = (g[pos, k+14] > 0).long()
    return loss.mean().item(), loss.std().item()/math.sqrt(n)
cs = (.35, .5, .6, .7, .85, 1.)
print('world H N, columns c =', cs)
for w, H, N in [('A',3,2),('A',3,4),('A',3,8),('A',3,12),('A',6,1),('A',6,2),('A',6,4),('A',6,6),('A',12,1),('A',12,2),('A',12,3)]+[(f'T{d}',H,N) for d in (1,2,3,4) for H, N in ((2,4),(4,2),(8,1))]:
    opt = LOSS[w, H][N] if w == 'A' else LT[w, H, N]; d = setup(w)[0].shape[-1]; gen = torch.Generator(dev).manual_seed(1); W = torch.randn(65536, d, device=dev, dtype=f64, generator=gen); W = torch.cat([W, -W])
    for kind, lai, r in (('loc',1,0.),('loc',1,.5),('ber',1,0.),('loc',0,0.)):
        row = [run(w, H, N, W, c, r, lai, kind, gen) for c in cs]
        print(w, 'H=%d N=%d' % (H, N), kind+('L' if lai else ' '), 'r=%g' % r, ' '.join('%.2f' % (m/opt) for m, e in row), ' +-%.2f' % (row[-1][1]/opt), flush=True)

"""Price of freezing. The rule of frozen_ratio.py, but the memory is frozen again inside an episode once log det P has fallen by l since the last
freeze (l = 0: every step, inf: only at episode starts), and the bonus scale either fits the whole life or what is left of it:
kappa = c * unit * sqrt(min(f, H) f / (H T)), f = steps left after the planned one, so nothing is paid for learning what cannot be used.
Loss is the sum of the gaps V*(s) - Q*(s, a) of the told world, exact in the mean.
Worlds A, B as in frozen_ratio.py. World T<d>: pushing and standing at both positions are up to 4 separate weights, the first d unknown, the rest 0;
its optimum is exact on the lattice of counts and sums."""
import sys, math, torch, itertools, time
dev = 'cuda'; f64 = torch.float64; f32 = torch.float32
K = torch.arange(-14, 15, device=dev); INF = float('inf')
CT = [(0, 1), (1, 1), (1, 0), (0, 0)]
def feats(w):
    if w == 'A': return [[(0., 0.), (0., 1.)], [(1., 0.), (1., 1.)]]
    if w == 'B': return [[(0.,), (1.,)], [(0.,), (1.,)]]
    d = int(w[1:]); return [[tuple(float(i < d and CT[i] == (p, a)) for i in range(d)) for a in (0, 1)] for p in (0, 1)]
def prob(mean, var):
    p = torch.exp(-(K-mean[..., None])**2/(2*var)); return p/p.sum(-1, keepdim=True)
def setup(w):
    F = torch.tensor(feats(w), device=dev, dtype=f64); g = torch.stack([(K+(p if w == 'B' else 0) >= 1).to(f64) for p in (0, 1)]); return F, g
def chances(F, g, S):  # (n, pos, a) chance of a good outcome
    return (prob(torch.einsum('pak,nk->npa', F, S), 1.)*g[None, :, None, :]).sum(-1)
PAY = torch.tensor([.1, 0.], device=dev, dtype=f64)

def told(F, g, H, W):  # V*[h], gaps[h] with h steps left
    G = chances(F, g, W); V = torch.zeros(len(W), 2, device=dev, dtype=f64); gaps = []
    for h in range(H):
        Q = PAY+G*(.9+V[:, None, 1:])+(1-G)*V[:, None, :1]; V = Q.max(-1).values; gaps.append(V[..., None]-Q)
    return V[:, 0], gaps

def life(w, H, N, W, kap, l, left, gen, sample=False):
    F, g = setup(w); n, d = W.shape; T = H*N; ar = torch.arange(n, device=dev)
    _, gaps = told(F, g, H, W)
    Pi = torch.eye(d, device=dev, dtype=f64).expand(n, d, d).clone(); b = torch.zeros(n, d, device=dev, dtype=f64); ld = torch.zeros(n, device=dev, dtype=f64)
    G = B = None; ld0 = ld.clone(); loss = torch.zeros(n, device=dev, dtype=f64); fr = 0.
    for t in range(T):
        if t % H == 0: pos = torch.zeros(n, dtype=torch.long, device=dev)
        new = torch.ones(n, dtype=torch.bool, device=dev) if t % H == 0 or l == 0 else ld-ld0 >= l
        if t % H: fr += new.double().mean().item()
        if new.any():
            P = torch.linalg.inv(Pi); S = (P@b[..., None])[..., 0]
            if sample: S = S+(torch.linalg.cholesky(P)@torch.randn(n, d, 1, device=dev, dtype=f64, generator=gen))[..., 0]
            g1 = chances(F, g, S); b1 = torch.einsum('pak,nkj,paj->npa', F, P, F)/2
            if G is None: G, B = g1, b1
            else: G = torch.where(new[:, None, None], g1, G); B = torch.where(new[:, None, None], b1, B)
            ld0 = torch.where(new, ld, ld0)
        r = H-t % H; V = torch.zeros(n, 2, device=dev, dtype=f64)  # plan the r steps left
        for h in range(1, r+1):
            fu = T-1-t-(r-h); k = kap*(math.sqrt(min(fu, H)*fu/(H*T)) if left else 1.)
            Q = PAY+G*(.9+V[:, None, 1:])+(1-G)*V[:, None, :1]+k*B; V = Q.max(-1).values.clamp(max=float(h))
        a = Q[ar, pos].argmax(-1); loss += gaps[r-1][ar, pos, a]
        ph = F[pos, a]; k = K[torch.multinomial(prob((W*ph).sum(-1), 1.), 1, generator=gen)[:, 0]]
        ld = ld+torch.log1p((ph*torch.linalg.solve(Pi, ph)).sum(-1)); Pi += ph[:, :, None]*ph[:, None, :]; b += ph*k[:, None]
        pos = (g[pos, k+14] > 0).long()
    return loss.mean().item(), loss.std().item()/math.sqrt(n), fr/N

def optT(d, H, N):  # exact optimum, d separate weights: value on counts (n_i) and sums (b_i)
    T = H*N; g = (K >= 1).to(f32); pg = (prob(torch.zeros((), device=dev, dtype=f64), 1.).to(f32)*g).sum().item()
    R = [0]+[min(int(5*math.sqrt(m+m*m))+4, 14*m) for m in range(1, T+1)]
    V = {c: torch.zeros((2,)+tuple(2*R[m]+1 for m in c), device=dev) for c in itertools.product(range(T+1), repeat=d) if sum(c) <= T}
    pr, ix = [], []
    for m in range(T):
        x = torch.arange(-R[m], R[m]+1, device=dev, dtype=f64)/(1+m); pr.append(prob(x, 1+1/(1+m)).to(f32))
        ix.append((torch.arange(-R[m], R[m]+1, device=dev)[:, None]+K[None]+R[m+1]).clamp(0, 2*R[m+1]))
    for t in range(T-1, -1, -1):
        last = (t+1) % H == 0; NV = {}
        for c in V:
            if sum(c) > t: continue
            me = V[c]; out = []
            for p in (0, 1):
                q = []
                for a in (0, 1):
                    i = CT.index((p, a)); pay = .1*(1-a)
                    if i >= d: q.append(pay+pg*(.9+(me[0] if last else me[1]))+(1-pg)*me[0]); continue
                    nx = V[c[:i]+(c[i]+1,)+c[i+1:]]; m = c[i]; acc = 0
                    P = pr[m]; shape = [1]*d; shape[i] = -1
                    for j in range(len(K)):
                        gd = bool(g[j] > 0); v = nx[1 if gd and not last else 0].index_select(i, ix[m][:, j]); acc = acc+P[:, j].view(shape)*(v+(.9 if gd else 0.))
                    q.append(pay+acc)
                out.append(torch.maximum(*q))
            NV[c] = torch.stack(out)
        V.update(NV)
    c = (0,)*d; return V[c][(0,)+(0,)*d].item()

LOSS = {('A', 3): {2: .29097, 4: .38011, 8: .50873, 12: .60987}, ('A', 6): {1: .30001, 2: .39298, 4: .52421, 6: .63116}, ('A', 12): {1: .39620, 2: .52981, 3: .63826},
        ('B', 3): {3: .39373, 10: .65172, 30: .96050, 100: 1.43200, 300: 1.99020}, ('B', 10): {3: .71879, 10: 1.11081, 30: 1.60791, 100: 2.29302}}
if __name__ == '__main__':
    w, H, Ns, n = sys.argv[1], int(sys.argv[2]), [int(x) for x in sys.argv[3].split(',')], int(sys.argv[4])
    F, g = setup(w); d = F.shape[-1]
    if w[0] == 'T':  # told value: Gauss-Hermite free grid is d-dimensional, so use the antithetic mean of many worlds
        gen = torch.Generator(dev).manual_seed(7); tot = []
        for _ in range(100): x = torch.randn(200000, d, device=dev, dtype=f64, generator=gen); tot.append(torch.stack([told(F, g, H, x)[0].mean(), told(F, g, H, -x)[0].mean()]).mean())
        tot = torch.stack(tot); E0, se = tot.mean().item(), tot.std().item()/10
    for N in Ns:
        if w[0] == 'T': t0 = time.time(); o = optT(d, H, N); opt = E0*N-o; print('%s H=%d N=%d optimum loses %.5f (+-%.5f) (%.0fs)' % (w, H, N, opt, se*N, time.time()-t0), flush=True); torch.cuda.empty_cache()
        else: opt = LOSS[w, H][N]; print('%s H=%d N=%d optimum loses %.5f' % (w, H, N, opt))
        J = d*math.log(1+N*H*(2 if w == 'A' else 1)/d); unit = H*math.sqrt(N*d/(54*J))
        gen = torch.Generator(dev).manual_seed(1); W = torch.randn(n, d, device=dev, dtype=f64, generator=gen)
        print('  theory kappa %.2f, columns c = .25 .5 1 2 4 times it; [freezes per episode inside]' % unit)
        for l in (INF, 1., .5, .25, 0.):
            for left in (False, True):
                row = []
                for c in (.25, .5, 1, 2, 4):
                    m, e, fr = life(w, H, N, W, c*unit, l, left, gen); row.append((m/opt, e/opt, fr))
                best = min(row)
                print('  l=%-4g %-5s ' % (l, 'left' if left else 'whole'), ' '.join('x%.2f' % r[0] for r in row), '  best x%.2f+-%.2f  [%.2f]' % (best[0], best[1], best[2]), flush=True)
        m, e, _ = life(w, H, N, W, 0., 0., False, gen); print('  greedy, every step x%.2f' % (m/opt), end='')
        for l in (INF, 0.): m, e, _ = life(w, H, N, W, 0., l, False, gen, True); print('   sampling l=%g x%.2f' % (l, m/opt), end='')
        print(flush=True)

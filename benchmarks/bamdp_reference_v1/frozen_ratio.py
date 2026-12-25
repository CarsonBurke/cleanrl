"""Frozen rule against the exact Bayes optimum. Outcomes on the integers, v = 1: sum_k exp(-(k-mu)^2/2) is constant in mu to 5e-9, so the KDA
memory is the exact posterior and the belief (counts, sums) lives on a lattice.
World A: tiny cart, d = 2, m = 1: phi = (pos, push), pos' = [y >= 1], pay = .9 [y >= 1] + .1 (1 - push), W ~ N(0, I).
World B: d = 1: phi = push, y shown = w push + noise, pos' = [y + pos >= 1] (known pull), same pay. Long lives are possible."""
import sys, math, torch, itertools, time
dev = 'cuda'; f = torch.float64
K = torch.arange(-14, 15, device=dev)
def prob(mean, var):  # (..., |K|)
    p = torch.exp(-(K - mean[..., None])**2 / (2*var)); return p / p.sum(-1, keepdim=True)
def good(pos, world):  # outcome k good?
    return (K + (pos if world == 'B' else 0) >= 1).to(f)

# ---------- exact optimum ----------
def optB(H, N):
    T = H*N
    R = int(5*math.sqrt(T + T*T)) + 20
    R = min(R, 14*T)
    b = torch.arange(-R, R+1, device=dev, dtype=torch.float32)
    kk = K.to(torch.float32); g = [good(p, 'B').to(torch.float32) for p in (0, 1)]
    q0 = prob(torch.zeros((), device=dev, dtype=f), 1.).to(torch.float32)
    n = torch.arange(0, T+1, device=dev, dtype=torch.float32)
    V = torch.zeros(2, T+2, 2*R+1, device=dev)  # by pos, count, sum
    for t in range(T-1, -1, -1):
        last = (t+1) % H == 0
        NV = torch.empty_like(V[:, :t+1])
        v0, v1 = V[0], (V[0] if last else V[1])
        # idle: belief unchanged
        nn = n[:t+1]; mean = b[None]/(1+nn[:, None]); var = 1 + 1/(1+nn[:, None])
        num = [torch.zeros(t+1, 2*R+1, device=dev) for _ in (0, 1)]; den = torch.zeros(t+1, 2*R+1, device=dev)
        base = torch.arange(2*R+1, device=dev)
        for i, k in enumerate(K.tolist()):
            p = torch.exp(-(k-mean)**2/(2*var)); den += p
            j = (base+k).clamp(0, 2*R)
            a0, a1 = v0[1:t+2][:, j], v1[1:t+2][:, j]
            for pos in (0, 1): num[pos] += p*((.9+a1) if k+pos >= 1 else a0)
        for pos in (0, 1):
            idle = .1 + (q0*g[pos]).sum()*(.9+v1[:t+1]) + (q0*(1-g[pos])).sum()*v0[:t+1]
            NV[pos] = torch.maximum(idle, num[pos]/den)
        V[:, :t+1] = NV
    return V[0, 0, R].item()

def optA(H, N):
    T = H*N; f32 = torch.float32
    tri = [(a, b, c) for a in range(T+1) for b in range(T+1-a) for c in range(T+1-a-b)]
    rng = {}
    for (a, b, c) in tri:
        M = torch.tensor([[b+c, c], [c, a+c]], dtype=torch.float64); v = torch.diagonal(M+M@M)
        rng[a, b, c] = tuple(min(int(4.5*math.sqrt(x))+3 if x > 0 else 0, 14*T) for x in v.tolist())
    V = {z: torch.zeros(2, 2*r[0]+1, 2*r[1]+1, device=dev) for z, r in rng.items()}
    q0 = prob(torch.zeros((), device=dev, dtype=f), 1.).to(f32); g = good(0, 'A').to(f32); pg = (q0*g).sum().item()
    kk = K.to(f32)
    for t in range(T-1, -1, -1):
        last = (t+1) % H == 0; NV = {}
        for (a, b, c) in tri:
            if a+b+c > t: continue
            r1, r2 = rng[a, b, c]
            x = torch.arange(-r1, r1+1, device=dev, dtype=f32); y = torch.arange(-r2, r2+1, device=dev, dtype=f32)
            p11, p22, p12 = 1+b+c, 1+a+c, c; D = p11*p22-p12*p12
            S1 = (p22*x[:, None]-p12*y[None])/D; S2 = (-p12*x[:, None]+p11*y[None])/D
            def push(tgt, phi):
                w = (phi[0]**2*p22 - 2*phi[0]*phi[1]*p12 + phi[1]**2*p11)/D
                mu = phi[0]*S1+phi[1]*S2
                p = torch.exp(-(kk-mu[..., None])**2/(2*(1+w))); p = p/p.sum(-1, keepdim=True)
                W = V[tgt]; q1, q2 = rng[tgt]
                i = (torch.arange(-r1, r1+1, device=dev)[:, None]+phi[0]*K[None]+q1).clamp(0, 2*q1)
                j = (torch.arange(-r2, r2+1, device=dev)[:, None]+phi[1]*K[None]+q2).clamp(0, 2*q2)
                nxt0 = W[0][i[:, None, :], j[None, :, :]]; nxt1 = nxt0 if last else W[1][i[:, None, :], j[None, :, :]]
                return (p*(g*(.9+nxt1)+(1-g)*nxt0)).sum(-1)
            me = V[a, b, c]; m0, m1 = me[0], (me[0] if last else me[1])
            out = torch.empty_like(me)
            out[0] = torch.maximum(.1+pg*(.9+m1)+(1-pg)*m0, push((a+1, b, c), (0, 1)))
            out[1] = torch.maximum(.1+push((a, b+1, c), (1, 0)), push((a, b, c+1), (1, 1)))
            NV[a, b, c] = out
        V.update(NV)
    return V[0, 0, 0][0, 0, 0].item()

# ---------- policies by simulation ----------
def feats(world):  # feats[pos][a]
    return [[(0., 0.), (0., 1.)], [(1., 0.), (1., 1.)]] if world == 'A' else [[(0.,), (1.,)], [(0.,), (1.,)]]
def plan(world, H, S, P, kappa, clip=True, noise=None):
    """Greedy actions act[h][pos] for the frozen memory; S (n,d), P (n,d,d)."""
    F = feats(world); n = S.shape[0]; V = torch.zeros(n, 2, device=dev, dtype=f); acts = []
    pr = {}
    for pos in (0, 1):
        for a in (0, 1):
            ph = torch.tensor(F[pos][a], device=dev, dtype=f)
            p = prob(S@ph, 1.); G = (p*good(pos, world)).sum(-1)
            pr[pos, a] = (G, 0. if kappa == 0 else kappa/2*torch.einsum('i,nij,j->n', ph, P, ph))
    for h in range(1, H+1):
        Q = torch.stack([torch.stack([pr[p, a][0]*(.9+V[:, 1])+(1-pr[p, a][0])*V[:, 0]+.1*(1-a)+pr[p, a][1] for a in (0, 1)], -1) for p in (0, 1)], 1)
        acts.append(Q.argmax(-1))
        V = Q.max(-1).values
        if clip: V = V.clamp(max=float(h))
    return acts[::-1], V[:, 0]
def oracle(world, H, W):
    return plan(world, H, W, None, 0)[1]
def simulate(world, H, N, W, rule, gen, marks):
    n, d = W.shape; F = torch.tensor(feats(world), device=dev, dtype=f)
    Pi = torch.eye(d, device=dev, dtype=f).expand(n, d, d).clone(); b = torch.zeros(n, d, device=dev, dtype=f)
    best = oracle(world, H, W); loss = torch.zeros(n, device=dev, dtype=f); out = {}
    ar = torch.arange(n, device=dev)
    for e in range(N):
        P = torch.linalg.inv(Pi); S = (P@b[..., None])[..., 0]
        if rule == 'ts':
            S = S + (torch.linalg.cholesky(P)@torch.randn(n, d, 1, device=dev, dtype=f, generator=gen))[..., 0]; act, _ = plan(world, H, S, P, 0)
        else: act, _ = plan(world, H, S, P, rule)
        # exact expected pay of this episode's policy in W, then one sampled path to learn from
        V = torch.zeros(n, 2, device=dev, dtype=f)
        for h in range(H-1, -1, -1):
            NVs = []
            for pos in (0, 1):
                a = act[h][:, pos]; mu = (W*F[pos][a]).sum(-1); G = (prob(mu, 1.)*good(pos, world)).sum(-1)
                NVs.append(.1*(1-a)+G*(.9+V[:, 1])+(1-G)*V[:, 0])
            V = torch.stack(NVs, 1)
        loss += best-V[:, 0]
        pos = torch.zeros(n, dtype=torch.long, device=dev)
        for h in range(H):
            a = act[h][ar, pos]; ph = F[pos, a]; mu = (W*ph).sum(-1)
            k = K[torch.multinomial(prob(mu, 1.), 1, generator=gen)[:, 0]].to(f)
            Pi += ph[:, :, None]*ph[:, None, :]; b += ph*k[:, None]
            pos = ((k + (pos if world == 'B' else 0)) >= 1).long()
        if e+1 in marks: out[e+1] = (loss.mean().item(), loss.std().item()/math.sqrt(n), best.mean().item()*(e+1))
    return out
if __name__ == '__main__':
    world, H, Ns, n = sys.argv[1], int(sys.argv[2]), [int(x) for x in sys.argv[3].split(',')], int(sys.argv[4])
    d = 2 if world == 'A' else 1
    gen = torch.Generator(dev).manual_seed(1)
    W = torch.randn(n, d, device=dev, dtype=f, generator=gen)
    best = oracle(world, H, W); print('told W per episode %.4f +- %.4f' % (best.mean(), best.std()/math.sqrt(n)), flush=True)
    grid = [0, .03, .1, .2, .3, .5, .7, 1, 1.5, 2, 3, 5, 10, 30]; marks = set(Ns)
    # same worlds for all, so the optimum's loss needs E[best] exactly: integrate it on a fine grid
    x = torch.linspace(-7, 7, 1401 if d == 2 else 200001, device=dev, dtype=f); w = torch.exp(-x*x/2); w /= w.sum()
    if d == 1: E0 = sum((oracle(world, H, c[:, None])*u).sum() for c, u in zip(x.split(20000), w.split(20000))).item()
    else: E0 = sum((oracle(world, H, torch.stack([torch.full_like(x, c.item()), x], 1))*w).sum()*u for c, u in zip(x, w)).item()
    print('told W, integrated %.6f' % E0, flush=True)
    opt = {}
    if len(sys.argv) <= 5:
        for N in Ns:
            t = time.time(); o = (optA if world == 'A' else optB)(H, N); opt[N] = E0*N-o
            print('N=%d optimum earns %.5f, loses %.5f to told W (%.0fs)' % (N, o, opt[N], time.time()-t), flush=True)
    def tuned(N, new, l=0):
        C = H; L = 2 if d == 2 else 1; J = d*math.log((d+N*H*L)/d); beta = d if new else d+J
        return C*math.sqrt(N*beta/(108*(math.exp(l)*(math.exp(l)-1)/(2*l) if l else .5)*J))
    for name, rule in [('k=%g' % k, k) for k in grid]+[('sampling', 'ts')]:
        r = simulate(world, H, max(Ns), W, rule, gen, marks)
        print(name.ljust(9), '  '.join('N=%d %.3f+-%.3f%s' % (N, *r[N][:2], ' x%.2f' % (r[N][0]/opt[N]) if N in opt else '') for N in Ns), flush=True)
    for new, l in ((True, .5), (False, .5), (True, 0), (False, 0)):
        for N in Ns:
            k = tuned(N, new, l); r = simulate(world, H, N, W, k, gen, {N}); print('theory', 'mean' if new else 'world', 'l=%g N=%d k=%.2f loses %.3f+-%.3f' % (l, N, k, *r[N][:2]), 'x%.2f' % (r[N][0]/opt[N]) if N in opt else '', flush=True)

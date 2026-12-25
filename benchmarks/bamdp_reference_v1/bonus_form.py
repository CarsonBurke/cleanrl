"""Which bonus keeps the ratio to the Bayes optimum flat in N. World B of frozen_ratio.py: one unknown weight w ~ N(0,1), push shows w + noise,
next position good if y + pos >= 1, pay .9 good + .1 (1 - push). Memory exact, frozen again once log det P has fallen by r (0: every step).
P = posterior variance, u = steps left / H, D = d/dw of the mean next value (in the claimed values).
 var   c H sqrt(N/(54 J)) P/2 per push (BamdpFrozen, whole life)          sd    c H sqrt(log(1+u)) sqrt(P) per push
 min   the smaller of var at c0 and sd at c                                loc   c sqrt(2 log(1+u)) |D| sqrt(P) per push
 ber   c sqrt(2 log(1+u) P) times the sd of the next value, per push
 plan  plan in the better of the two worlds w^ +- c sqrt(2 log(1+u) P)     vec   own plan's value V and its slope Psi, greedy in V + c sqrt(2 log(1+u) P) |Psi|
World C ('corridor'): one decision per episode, stand (0) or a corridor of H steps with H independent weights: in the units of sqrt(H) a one-armed
bandit in which the sd rule per step acts with sqrt(H) times the multiple of the sd of the sum. 'sd' there is c sqrt(2 log(1+u) P).
A rule name ending in L has log(1+u P) for log(1+u): episodes left times the width, as in Lai 1987. 'cap' is the smaller of var at c0 and loc at c.
Optimum: exact, on the lattice of (tries, sum), as the least loss."""
import sys, math, torch, time
dev = 'cuda'; f64 = torch.float64; f32 = torch.float32
K = torch.arange(-14, 15, device=dev); KK = K.to(f64)
LO, DW, M = -16., .002, 16001
X = LO+DW*torch.arange(M, device=dev, dtype=f64)
def pmf(mu):
    p = torch.exp(-(KK-mu[..., None])**2/2); return p/p.sum(-1, keepdim=True)
TG = torch.stack([(pmf(X)*(K+p >= 1)).sum(-1) for p in (0, 1)]); TD = torch.gradient(TG, spacing=DW, dim=1)[0]
def look(T, w):
    x = ((w-LO)/DW).clamp(0, M-1.001); i = x.long(); r = x-i; return T[..., i]*(1-r)+T[..., i+1]*r
PG = TG[:, 8000].tolist()

def told(H, w):  # gaps[h left - 1]: (2 pos, 2 act, n)
    G = look(TG, w); V = torch.zeros(2, len(w), device=dev, dtype=f64); out = []
    for h in range(H):
        s = torch.stack([.1+PG[p]*(.9+V[1])+(1-PG[p])*V[0] for p in (0, 1)]); q = G*(.9+V[1])+(1-G)*V[0]
        Q = torch.stack([s, q], 1); V = Q.max(1).values; out.append(V[:, None]-Q)
    return out
def corridor(w): return [torch.stack([w.clamp(min=0), (-w).clamp(min=0)])[None].expand(2, 2, -1)]

def least(gapf, H, N):  # least loss of N' <= N episodes from the prior
    T = H*N; R = int(2.5*T)+30; n = torch.arange(T+1, device=dev, dtype=f32); b = torch.arange(-R, R+1, device=dev, dtype=f32); W = 2*R+1
    gaps = gapf(X); z = torch.linspace(-6, 6, 241, device=dev, dtype=f64); q = torch.exp(-z*z/2); q /= q.sum()
    EG = torch.zeros(H, 2, 2, T+1, W, device=dev, dtype=f32); gt = torch.stack(gaps)
    for i in range(0, T+1, 64):
        m = b.to(f64)[None]/(1+n[i:i+64, None].to(f64)); sd = (1+n[i:i+64, None].to(f64))**-.5
        for zz, qq in zip(z.tolist(), q.tolist()):
            x = ((m+sd*zz-LO)/DW).clamp(0, M-1.001); j = x.long(); r = x-j; EG[:, :, :, i:i+64] += (qq*(gt[..., j]*(1-r)+gt[..., j+1]*r)).to(f32)
    V = torch.zeros(2, T+2, W, device=dev); base = torch.arange(W, device=dev); res = {}
    for t in range(T-1, -1, -1):
        left = H-t % H; last = left == 1; c = t+1; mean = b[None]/(1+n[:c, None]); var = 1+1/(1+n[:c, None])
        num = [torch.zeros(c, W, device=dev) for _ in (0, 1)]; den = torch.zeros(c, W, device=dev); v0, v1 = V[0], (V[0] if last else V[1])
        for k in K.tolist():
            p = torch.exp(-(k-mean)**2/(2*var)); den += p; j = (base+k).clamp(0, W-1); a0 = v0[1:c+1].index_select(1, j); a1 = a0 if last else v1[1:c+1].index_select(1, j)
            for pos in (0, 1): num[pos] += p*(a1 if k+pos >= 1 else a0)
        nv = [torch.minimum(EG[left-1, pos, 0, :c]+PG[pos]*v1[:c]+(1-PG[pos])*v0[:c], EG[left-1, pos, 1, :c]+num[pos]/den) for pos in (0, 1)]
        for pos in (0, 1): V[pos, :c] = nv[pos]
        if left == H: res[(T-t)//H] = V[0, 0, R].item()
    return res

def life(world, H, N, w, cfg, r, gen):  # cfg: list of (rule, c, c0); all on the same worlds
    T = H*N; n = len(w); m = len(cfg); ids = {}
    for i, (rule, _, _) in enumerate(cfg): ids.setdefault(rule, []).append(i)
    ids = {k: slice(min(v), max(v)+1) for k, v in ids.items()}  # rules come in blocks
    c = torch.tensor([x[1] for x in cfg], device=dev, dtype=f64)[:, None]; c0 = torch.tensor([x[2] for x in cfg], device=dev, dtype=f64)[:, None]
    gaps = torch.stack(told(H, w) if world == 'B' else corridor(w)); cdf = pmf(w).cumsum(-1).contiguous()
    pi = torch.ones(m, n, device=dev, dtype=f64); b = torch.zeros_like(pi); fz = pi.clone(); fb = b.clone(); loss = torch.zeros_like(pi); ar = torch.arange(n, device=dev)
    J = math.log(1+N*H); unit = H*math.sqrt(N/(54*J)); fr = torch.zeros(m, device=dev, dtype=f64); eps = torch.randn_like(pi)
    for t in range(T):
        if t % H == 0: pos = torch.zeros(m, n, dtype=torch.long, device=dev)
        new = torch.ones_like(pi, dtype=torch.bool) if t % H == 0 or r == 0 else torch.log(pi/fz) >= r
        if t % H: fr += new.double().mean(1)
        fz = torch.where(new, pi, fz); fb = torch.where(new, b, fb)
        P = 1/fz; mu = fb*P; sd = P.sqrt(); left = H-t % H; u = (T-1-t)/H; a = torch.zeros_like(pos)
        for rule, s in ids.items():
            P_, mu_, sd_, c_ = P[s], mu[s], sd[s], c[s]; p_ = pos[s]; L = rule[-1] == 'L'; rule = rule[:-1] if L else rule; lg = torch.log1p(u*P_) if L else torch.full_like(P_, math.log(1+u))
            if world == 'C':
                bon = {'var': c_*unit*P_/2, 'sd': c_*torch.sqrt(2*lg)*sd_, 'ts': None}[rule]
                a[s] = ((mu_+sd_*torch.randn_like(mu_) if bon is None else mu_+bon) > 0).long(); continue
            if rule == 'plan':
                be = None
                for sg in (1, -1):
                    G = look(TG, mu_+sg*c_*torch.sqrt(2*lg)*sd_); V = torch.zeros_like(G)
                    for h in range(left):
                        S = torch.stack([.1+PG[p]*(.9+V[1])+(1-PG[p])*V[0] for p in (0, 1)]); Q = G*(.9+V[1])+(1-G)*V[0]; V = torch.maximum(S, Q)
                    v = V.gather(0, p_[None])[0]; act = (Q > S).long().gather(0, p_[None])[0]
                    be = (v, act) if be is None else (be[0], torch.where(v > be[0], act, be[1]))
                a[s] = be[1]; continue
            if rule == 'ts':
                if r == 0: eps = torch.randn_like(pi, dtype=f64)
                else: eps = torch.where(new, torch.randn_like(pi), eps)
                mu_ = mu_+sd_*eps[s]
            G = look(TG, mu_); V = torch.zeros_like(G); be = c_*torch.sqrt(2*lg)*sd_
            if rule in ('loc', 'vec', 'cap'): D = look(TD, mu_)
            if rule == 'vec': Y = torch.zeros_like(G)
            v1 = c_*unit*P_/2; v2 = c_*H*torch.sqrt(lg)*sd_
            bon = {'var': v1, 'sd': v2, 'min': torch.minimum(c0[s]*unit*P_/2, v2)}.get(rule, 0.)
            for h in range(left):
                S = torch.stack([.1+PG[p]*(.9+V[1])+(1-PG[p])*V[0] for p in (0, 1)]); up = .9+V[1]-V[0]; Q = G*up+V[0]
                if rule == 'vec':
                    ys = torch.stack([PG[p]*Y[1]+(1-PG[p])*Y[0] for p in (0, 1)]); yq = D*up+G*Y[1]+(1-G)*Y[0]
                    push = Q+be*yq.abs() > S+be*ys.abs(); V = torch.where(push, Q, S); Y = torch.where(push, yq, ys); continue
                l_ = be*(D*up).abs() if rule in ('loc', 'cap') else be*(G*(1-G)).sqrt()*up.abs() if rule == 'ber' else bon; Q = Q+(torch.minimum(l_, c0[s]*unit*P_/2) if rule == 'cap' else l_); push = Q > S; V = torch.where(push, Q, S).clamp(max=float(h+1))
            a[s] = push.long().gather(0, p_[None])[0]
        g = gaps[left-1].reshape(4, n); loss += g.gather(0, pos*2+a)  # (pos, act) row
        x = torch.rand(m, n, device=dev, dtype=f64, generator=gen); k = torch.searchsorted(cdf, x.T.contiguous()).T.clamp(max=28)-14
        k0 = torch.searchsorted(cdf0, x.contiguous()).clamp(max=28)-14
        y = torch.where(a > 0, k, k0); pi += a; b += a*y; pos = (y+pos >= 1).long()
    return loss.mean(1), loss.std(1)/math.sqrt(n), fr/N
cdf0 = pmf(torch.zeros((), device=dev, dtype=f64)).cumsum(-1)

if __name__ == '__main__':
    world, H, Ns, n = sys.argv[1], int(sys.argv[2]), [int(x) for x in sys.argv[3].split(',')], int(sys.argv[4])
    t0 = time.time(); opt = least((lambda x: told(H, x)) if world == 'B' else corridor, H, max(Ns)); torch.cuda.empty_cache()
    print(world, 'H=%d' % H, 'optimum loses', ' '.join('N=%d:%.5f' % (N, opt[N]) for N in Ns), ' (%.0fs)' % (time.time()-t0), flush=True)
    lad = [.1, .2, .35, .5, .7, 1., 1.4]
    if world == 'B':
        cfg = [('var', c, 0.) for c in (.5, 1, 2)]+[('sd', c, 0.) for c in (.01, .02, .05, .1, .2, .5, 1.)]+[('min', c, 2.) for c in (.05, .1, .2, .5)]
        if len(sys.argv) > 5: cfg = [('var', c, 0.) for c in (1., 2.)]+[('sd', c, 0.) for c in (.01, .02, .05, .1)]+[(q, c, 0.) for q in ('loc', 'ber', 'locL', 'berL', 'planL') for c in (.5, .6, .7, .85, 1.)]+[('ts', 1., 0.)]
        else: cfg += [(q, c, 0.) for q in ('loc', 'plan', 'vec', 'locL', 'planL', 'vecL') for c in lad[2:]]+[('cap', c, 2.) for c in lad[2:]]+[('capL', c, 2.) for c in lad[2:]]+[('ts', 1., 0.)]
    else: cfg = [('var', c, 0.) for c in (.5, 1, 2, 4)]+[('sd', c, 0.) for c in (.35, .5, .7, 1, 1.4, 2, 2.8, 4, 5.7, 8)]+[('sdL', c, 0.) for c in (.35, .5, .7, 1, 1.4, 2, 2.8, 4)]+[('ts', 1., 0.)]
    for r in ((0., .5) if world == 'B' else (0.,)):
        tab = {}
        for N in Ns:
            gen = torch.Generator(dev).manual_seed(1); w = torch.randn(n//2, device=dev, dtype=f64, generator=gen); w = torch.cat([w, -w]); torch.manual_seed(2)
            m, e, fr = life(world, H, N, w, cfg, r, gen); tab[N] = [(x/opt[N], y/opt[N], z) for x, y, z in zip(m.tolist(), e.tolist(), fr.tolist())]
            print('  r=%g N=%d done %.0fs' % (r, N, time.time()-t0), flush=True)
        print('%s H=%d r=%g    ' % (world, H, r)+' '.join(('N=%d' % N).rjust(11) for N in Ns))
        for i, (rule, c, c0) in enumerate(cfg):
            print('  '+('%s%s c=%g' % (rule, '%g' % c0 if c0 else '', c)).ljust(14), ' '.join('%6.2f+-%.2f' % tab[N][i][:2] for N in Ns), '  [%.1f]' % tab[Ns[-1]][i][2], flush=True)

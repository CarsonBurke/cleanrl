# An ordinary net whose neurons each have an unknown weight scale (../proofs/AstraRareWeights.md) as the belief about moves, on moves_local.py's varied lives, rows and mark; control: the same net with one common scale.
# f(z) = M^-1/2 sum_j v_j tanh(w_j . (z, 1)); w_j ~ N(0, D / l_j), l_j ~ Gamma(alpha / 2, rate beta / 2), v_jk ~ N(0, r_k); D one number per input shared by all neurons, both arms. No contact, joint or place label.
# Bar, set before running. Build on it: slope error^2 met/foretold in [1/2, 2] on smooth, near, other and in every fifth of its own foretold variance, both lives, and the common-scale net not. Kill: "other" on life 0 above 4 (raw 12.7), or the common-scale net as good within 2 se.
# Posterior: Gaussian at a mode over all M (24 + 17) weights, Gauss-Newton curvature, one factor for all outputs, damped steps. A mode alone would count weights the life never showed as seen at 0; so l_j is held as its own Gamma, mean (alpha + 24) / (beta + E |w_j|^2), E over the Gaussian (mean field).
#   Its shape is thereby (alpha + the directions the rows taught) / 2; 1 / mean falls short of the exact variance by (shape - 1) / shape. alpha, beta, D, r and the leftover error of each output are at the fixed point of the same bound, the evidence as far as this posterior knows it.
# Known weak spots: one mode is not the posterior; the leftover error is the net's own misfit in a body without noise, counted here as independent noise, and no slope error is foretold for it; Gauss-Newton leaves out the bend, so `check` puts foretold slope variances beside Astra's exact (1).
# Finite steps: per neuron the act-differences and the move are averaged over the Gaussian of its own input (best linear fit under that Gaussian, plus what the fit leaves over), not read off the slope at the mode.
# Spare neurons, those the rows taught less than one number: Gauss-Newton is sure they do nothing. Their own law is used instead, by draws of w with v integrated out: (a) weighed by how well the leftover errors of the rows allow them, part of the belief judged; (b) at the bare prior, shown beside it.
#   (b) would also move the rows already seen, by far more than the leftover error, so it is an upper reading.
# Shares of the foretold slope variance: shared scale = what goes when every l_j of the same net is set to their common value; spare = (a), and (b).
# After row 10,000 weights are updated by linear conditioning about the same mode, row by row for part (1). The write reads the row's 17 answers together.
#   moves_rare.py check          moves_rare.py LIFE [read]
import sys, math, time, numpy as np, torch
dd = torch.double; say = lambda x: " ".join(f"{y:.2g}" for y in x); aug = lambda x: torch.cat([x, torch.ones_like(x[:, :1])], 1)

def soft_of(net, X, own):
    m = X @ net.w.T; sd = torch.einsum("qa,jab,qb->qj", X, own, X).clamp(min=0).sqrt(); h, l, h2 = [torch.zeros_like(m) for _ in range(3)]
    for e, w in zip(LINE.tolist(), WEIGH.tolist()): t = torch.tanh(m + sd * e); h += w * t; l += w * (1 - t * t); h2 += w * t * t
    return h, l, (h2 - h * h - (l * sd) ** 2).clamp(min=0)
class Net:
    """weights w (M, d), v (M, p); order of the flat vector: w by neuron, then v by output"""
    def __init__(s, w, v, common): s.w, s.v, s.common = w, v, common; s.M, s.d, s.p = *w.shape, v.shape[1]; s.l = torch.ones_like(w[:, 0]); s.D = torch.ones_like(w[0]); s.r = torch.ones_like(v[0]); s.s2 = torch.full_like(v[0], .1); s.alpha = s.beta = 4.
    def out(s, X, w=None, v=None): return torch.tanh(X @ (s.w if w is None else w).T) @ (s.v if v is None else v) / s.M ** .5
    def rows(s, X):  # (q, p, all weights): slope of each output in each weight
        h = torch.tanh(X @ s.w.T); a = ((1 - h * h)[:, :, None] * X[:, None]) / s.M ** .5; J = torch.zeros(len(X), s.p, s.M * (s.d + s.p), device=X.device, dtype=dd); J[:, :, : s.M * s.d] = (s.v.T[None, :, :, None] * a[:, None]).flatten(2)
        for k in range(s.p): J[:, k, s.M * (s.d + k) : s.M * (s.d + k + 1)] = h / s.M ** .5
        return J
    def soft(s, X, P):  # E tanh and E slope of each neuron at rows X over its own weights' Gaussian
        c = s.M * s.d; own = torch.stack([P[j * s.d : (j + 1) * s.d, j * s.d : (j + 1) * s.d] for j in range(s.M)]); return *soft_of(s, X, own), own
    def soft_rows(s, X, h, l):
        J = torch.zeros(len(X), s.p, s.M * (s.d + s.p), device=X.device, dtype=dd); J[:, :, : s.M * s.d] = (s.v.T[None, :, :, None] * (l[:, :, None] * X[:, None])[:, None]).flatten(2) / s.M ** .5
        for k in range(s.p): J[:, k, s.M * (s.d + k) : s.M * (s.d + k + 1)] = h / s.M ** .5
        return J
    def soft_change(s, up, down, own):  # per neuron: E and left-over variance of tanh(up) - tanh(down), and the two mean slopes
        mid, dif = (up + down) / 2, (up - down) / 2; m, e = mid @ s.w.T, dif @ s.w.T; q = lambda a, b: torch.einsum("qa,jab,qb->qj", a, own, b); vm, ve, c = q(mid, mid).clamp(min=1e-300), q(dif, dif), q(mid, dif); tie = c / vm; rest = (ve - c * tie).clamp(min=0).sqrt(); sm = vm.sqrt(); g, g2, lu, ld = [torch.zeros_like(m) for _ in range(4)]
        for x, w in zip(MID.tolist(), WMID.tolist()):
            a, b = m + sm * x, e + tie * sm * x
            for x2, w2 in zip(NODE.tolist(), WNODE.tolist()): tu, td = torch.tanh(a + b + rest * x2), torch.tanh(a - b - rest * x2); g += w * w2 * (tu - td); g2 += w * w2 * (tu - td) ** 2; lu += w * w2 * (1 - tu * tu); ld += w * w2 * (1 - td * td)
        line = lu ** 2 * q(up, up) + ld ** 2 * q(down, down) - 2 * lu * ld * q(up, down); return g, (g2 - g * g - line).clamp(min=0), lu, ld
    def prior(s): return torch.cat([(s.l[:, None] / s.D).flatten(), (1 / s.r)[:, None].expand(s.p, s.M).flatten()])
    def flat(s): return torch.cat([s.w.flatten(), s.v.T.flatten()])
    def part(s, q): c = s.M * s.d; return q[:c].view(s.M, s.d), q[c:].view(s.p, s.M).T
    def grams(s, X):
        h = torch.tanh(X @ s.w.T); a = ((1 - h * h)[:, :, None] * X[:, None]).flatten(1); s.aa, s.ah, s.hh = a.T @ a / s.M, a.T @ h / s.M, h.T @ h / s.M
    def curve(s):  # what the rows say, from three grams
        c = s.M * s.d; H = torch.zeros(c + s.M * s.p, c + s.M * s.p, device=s.w.device, dtype=dd); H[:c, :c] = s.aa * ((s.v / s.s2) @ s.v.T).repeat_interleave(s.d, 0).repeat_interleave(s.d, 1)
        for k in range(s.p): b = slice(c + k * s.M, c + (k + 1) * s.M); H[:c, b] = s.ah * (s.v[:, k] / s.s2[k]).repeat_interleave(s.d)[:, None]; H[b, :c] = H[:c, b].T; H[b, b] = s.hh / s.s2[k]
        return H
    def loss(s, X, Y, w=None, v=None): e = Y - s.out(X, w, v); q = s.flat() if w is None else torch.cat([w.flatten(), v.T.flatten()]); return .5 * ((e * e / s.s2).sum() + (s.prior() * q * q).sum()).item()
    def step(s, X, Y, damp):
        s.grams(X); H = s.curve(); H.diagonal().add_(s.prior()); h = torch.tanh(X @ s.w.T); e = (Y - s.out(X)) / s.s2; back = (e @ s.v.T) * (1 - h * h) / s.M ** .5; g = torch.cat([(back.T @ X).flatten(), (h.T @ e / s.M ** .5).T.flatten()]) - s.prior() * s.flat(); now = s.loss(X, Y); lift = H.diagonal().clone()
        for _ in range(12):
            K = H.clone(); K.diagonal().add_(damp * lift); L, bad = torch.linalg.cholesky_ex(K); del K
            if not bad:
                w, v = s.part(s.flat() + torch.cholesky_solve(g[:, None], L)[:, 0]); then = s.loss(X, Y, w, v)
                if then <= now: s.w, s.v = w, v; return now - then, max(damp / 4, 1e-10)
            damp *= 6
        return 0., damp
    def scales(s, X, Y, laws=True):
        """one round of the fixed point for scales, and with laws for their law and the leftover errors"""
        s.grams(X); H = s.curve(); H.diagonal().add_(s.prior()); L = torch.linalg.cholesky(H); del H; P = torch.cholesky_inverse(L); del L; c = s.M * s.d; own = P.diagonal(); w2, v2 = s.part(own); w2, v2 = w2 + s.w ** 2, v2 + s.v ** 2; E = (w2 / s.D).sum(1)
        s.l = torch.full_like(s.l, s.M * s.d / E.sum()) if s.common else (s.alpha + s.d) / (s.beta + E)
        if laws:
            mix = (s.aa * P[:c, :c]).view(s.M, s.d, s.M, s.d).sum((1, 3)); tr = torch.stack([s.v[:, k] @ mix @ s.v[:, k] + 2 * ((s.ah * P[:c, c + k * s.M : c + (k + 1) * s.M]).view(s.M, s.d, s.M).sum((1, 2)) @ s.v[:, k]) + (s.hh * P[c + k * s.M : c + (k + 1) * s.M, c + k * s.M : c + (k + 1) * s.M]).sum() for k in range(s.p)])
            e2 = (Y - s.out(X)).square().sum(0); s.known = tr / s.s2; s.s2 = e2 / (len(X) - s.known).clamp(min=1); s.r = v2.mean(0); s.D = (s.l[:, None] * w2).mean(0); size = s.D.log().mean().exp(); s.D = s.D / size; s.l = s.l / size
            if not s.common:  # the Gamma law of best fit to what is known of the scales
                s.beta *= size.item(); E = (w2 / s.D).sum(1); top = (s.alpha + s.d) / 2; logs = (torch.digamma(torch.tensor(top, dtype=dd)) - ((s.beta + E) / 2).log()).mean().item(); mean = ((s.alpha + s.d) / (s.beta + E)).mean().item(); gap = math.log(mean) - logs; lo, hi = 1e-3, 1e4
                for _ in range(80): mid = math.sqrt(lo * hi); lo, hi = (mid, hi) if math.log(mid) - torch.digamma(torch.tensor(mid, dtype=dd)).item() > gap else (lo, mid)
                s.alpha, s.beta = 2 * lo, 2 * lo / mean
        return P

LINE = torch.linspace(-5, 5, 61, dtype=dd); WEIGH = torch.exp(-LINE ** 2 / 2); WEIGH /= WEIGH.sum(); MID, NODE = torch.linspace(-4.5, 4.5, 31, dtype=dd), torch.linspace(-4.5, 4.5, 21, dtype=dd); WMID, WNODE = [torch.exp(-q ** 2 / 2) / torch.exp(-q ** 2 / 2).sum() for q in (MID, NODE)]
def spare_law(net, X, e, draws=20000):
    """draws of one neuron's w from its prior, their weight given the rows' leftover errors e with v integrated out, and v's second moment under both"""
    g = torch.Generator(X.device).manual_seed(5); torch.manual_seed(5); l = torch.full((draws,), net.l.mean().item(), dtype=dd) if net.common else torch.distributions.Gamma(net.alpha / 2, net.beta / 2).sample((draws,)).to(dd); w = torch.randn(draws, net.d, generator=g, device=X.device, dtype=dd) * (net.D / l.to(X.device)[:, None]).sqrt()
    A, B = [], []
    for w_ in w.split(2000): h = torch.tanh(w_ @ X.T); A.append(h.square().sum(1) / net.M); B.append(h @ e / net.M ** .5)
    A, B = torch.cat(A)[:, None] / net.s2, torch.cat(B) / net.s2; V = 1 / (1 / net.r + A); logw = (.5 * (V / net.r).log() + .5 * V * B ** 2).sum(1); return w, logw.softmax(0), V + (V * B) ** 2

def check():
    """a known net seen on an affine patch: foretold slope variances along unseen inputs beside Astra's (1), and the parts of the code against plain differentiation"""
    g = torch.Generator().manual_seed(0); M, d, p, free = 3, 9, 6, 2; alpha, beta = 3., 3.; l = torch.distributions.Gamma(alpha / 2, beta / 2); torch.manual_seed(3); lam = l.sample((M,)).to(dd); w = torch.randn(M, d, generator=g, dtype=dd) / lam.sqrt()[:, None]; v = torch.randn(M, p, generator=g, dtype=dd)
    X = torch.randn(400, d, generator=g, dtype=dd); X[:, -1] = 1; X[:, d - 1 - free : d - 1] = 0; w[:, d - 1 - free : d - 1] = 0  # the patch: `free` inputs never move; their weights sit at their mean
    net = Net(w, v, False); net.alpha, net.beta = alpha, beta; net.s2 = torch.full((p,), 1e-10, dtype=dd); Y = net.out(X)
    for _ in range(300): P = net.scales(X, Y, False)
    Z = X[:6]; e = torch.zeros(d, dtype=dd); e[d - 2] = 1; T = (net.rows(Z + 1e-4 * e) - net.rows(Z - 1e-4 * e)) / 2e-4; told = torch.einsum("qka,ab,qkb->qk", T, P, T); seen = d - free; b = (beta + w.square().sum(1)) / (alpha + seen - 2); field = 1 - torch.tanh(Z @ w.T) ** 2
    exact = (field ** 2 * b) @ v.square() / M; print("foretold slope variance over Astra's (1), six sites, output 0:", say((told / exact)[:, 0].tolist()), f"| all: {(told / exact).min():.3f} to {(told / exact).max():.3f}"); print("   by the factor alone, 1 / l_j over his b_j:", say((1 / net.l / b).tolist()), f"; mean field drops the 2: (alpha + d - 2) / (alpha + d) = {(alpha + seen - 2) / (alpha + seen):.3f}; b_j:", say(b.tolist()))
    one = Net(w, v, True); one.s2 = net.s2.clone(); [one.scales(X, Y, False) for _ in range(300)]; print("   one common scale: 1 / l", say((1 / one.l).tolist()))
    net.w[:, 0] += 1.; P = net.scales(X, Y, False) * 40; h, lo, rest, own = net.soft(Z, P); up, down = Z.clone(), Z.clone(); up[:, d - 2] += .4; down[:, d - 2] -= .4; G, over, lu, ld = net.soft_change(up, down, own); draw = net.w[None] + torch.einsum("jab,sjb->sja", torch.linalg.cholesky(own + 1e-14 * torch.eye(d, dtype=dd)), torch.randn(400000, M, d, generator=g, dtype=dd)); tu, td, t0 = [torch.tanh(torch.einsum("sja,qa->sqj", draw, q)) for q in (up, down, Z)]; q = lambda a, b: torch.einsum("qa,jab,qb->qj", a, own, b)
    line = lu ** 2 * q(up, up) + ld ** 2 * q(down, down) - 2 * lu * ld * q(up, down); hard = torch.tanh(up @ net.w.T) - torch.tanh(down @ net.w.T); print(f"finite steps against 400,000 draws: mean change off by {((tu - td).mean(0) - G).abs().max():.1e} (the mode's own off by {((tu - td).mean(0) - hard).abs().max():.1e}), its variance ratio {((over + line) / (tu - td).var(0)).min():.3f} to {((over + line) / (tu - td).var(0)).max():.3f}; the move: mean off {(t0.mean(0) - h).abs().max():.1e}, variance ratio {((rest + lo ** 2 * q(Z, Z)) / t0.var(0)).min():.3f} to {((rest + lo ** 2 * q(Z, Z)) / t0.var(0)).max():.3f}"); net.w[:, 0] -= 1.
    f = lambda q: net.out(X[:5], *net.part(q)); J = torch.autograd.functional.jacobian(f, net.flat()); print(f"rows off differentiation {(J - net.rows(X[:5])).abs().max():.0e}; curvature by grams off by rows {((net.grams(X), net.curve())[1] / torch.einsum('qka,k,qkb->ab', net.rows(X), 1 / net.s2, net.rows(X)).abs().max() - torch.einsum('qka,k,qkb->ab', net.rows(X), 1 / net.s2, net.rows(X)) / torch.einsum('qka,k,qkb->ab', net.rows(X), 1 / net.s2, net.rows(X)).abs().max()).abs().max():.0e}")
    X = torch.randn(600, d, generator=g, dtype=dd); X[:, -1] = 1; Y = Net(w * 1.5, v, False).out(X) + .03 * torch.randn(600, p, generator=g, dtype=dd); net = Net(torch.randn(8, d, generator=g, dtype=dd) * .3, torch.randn(8, p, generator=g, dtype=dd), False); damp = 1.
    for i in range(150):
        gone, damp = net.step(X, Y, damp)
        if i > 5: net.scales(X, Y)
    print(f"a net of 8 fitted to one of {M} with error .03: leftover {say(net.s2.sqrt().tolist())}, alpha {net.alpha:.2g}, weights known {net.known.sum():.0f} of {8 * (d + p)}, last step {gone:.1e}")
if sys.argv[1] == "check": check(); sys.exit()

from torch.utils.tensorboard import SummaryWriter
sys.path.insert(0, "."); from cleanrl.shared.runtime import configure_runtime; configure_runtime()
dev, life = "cuda", int(sys.argv[1]); THEIRS = f"/var/tmp/oab/leak/local_varied_{life}_10000.pt"; FILE = f"/var/tmp/oab/leak/rare_varied_{life}.pt"; n, NEXT, M, ROUNDS = 10000, 10, 256, 90; o = torch.load(THEIRS, weights_only=False); at, later = o["at"], o["later"]; smooth = o["kind"] == 0
def fit(x, y, common, log, name):
    g = torch.Generator(dev).manual_seed(1); w = torch.randn(M, 24, device=dev, generator=g, dtype=torch.float) * .3; v = torch.randn(M, 17, device=dev, generator=g, dtype=torch.float); w.requires_grad_(), v.requires_grad_(); opt = torch.optim.Adam([w, v], lr=1e-2, fused=True); steps = 5000; sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps); a, b = x.float(), y.float()
    for i in range(steps): j = torch.randint(0, n, (1000,), device=dev, generator=g); e = torch.tanh(a[j] @ w.T) @ v / M ** .5 - b[j]; loss = e.square().mean() + 1e-5 * (w.square().sum() + v.square().sum()) / M; opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step()
    net = Net(w.detach().double(), v.detach().double(), common); net.s2 = (y - net.out(x)).square().mean(0); damp = 1e-2
    for i in range(ROUNDS):
        gone, damp = net.step(x, y, damp)
        if i >= 4: P = net.scales(x, y); known = net.known.sum().item()
        if i % 10 == 9: miss = (y - net.out(x)).square().mean().item(); print(f"      round {i + 1}: miss^2 on its rows {miss:.2e}, leftover error^2 {net.s2.mean():.2e}, weights known {known:.0f} of {M * 41}, alpha {net.alpha:.3g}, last step {gone:.2g}, damping {damp:.0e}", flush=True); [log.add_scalar(f"{name}/{t}", q, i + 1) for t, q in dict(miss_on_its_rows=miss, leftover=net.s2.mean().item(), weights_known=known, alpha=net.alpha).items()]
    return net, P

def run():
    log = SummaryWriter(f"runs/HalfCheetah-v4__moves_rare_life{life}__1__{int(time.time())}"); rows = torch.load("/var/tmp/oab/leak/varied_lives_50000.pt", weights_only=False, mmap=True, map_location="cpu")["rows"][life].double(); change = lambda r: r[:, 23:40] - r[:, :17]
    r = rows[:8000]; mx, sx, my, sy = r[:, :23].mean(0), r[:, :23].std(0), change(r).mean(0), change(r).std(0); norm = lambda r: (aug((r[:, :23] - mx) / sx).to(dev), ((change(r) - my) / sy).to(dev)); x, y = norm(rows[: n + NEXT * 1000]); z, yz = norm(rows[at]); acts = rows[at][:, 17:23]; sides = []
    for sign in (1, -1):
        q = z[:, None].repeat(1, 6, 1)
        for j in range(6): q[:, j, 17 + j] = ((torch.where(smooth, .01, .05) * sign + acts[:, j]).clamp(-1, 1) - mx[17 + j]).to(dev) / sx[17 + j].item()
        sides.append(q)
    apart = torch.stack([(sides[0] - sides[1])[:, j, 17 + j] for j in range(6)], 1); keep = {}
    for name in ("rare", "common"):
        begun = time.time(); print(f"   {name}: each neuron its own scale" if name == "rare" else "   common: one scale for all neurons", flush=True)
        with torch.enable_grad(): net, _ = fit(x[:n], y[:n], name == "common", log, name)
        with torch.no_grad():
            net.grams(x[:n]); H = net.curve(); H.diagonal().add_(net.prior()); L = torch.linalg.cholesky(H); P = torch.cholesky_inverse(L); taught = 1 - net.prior() * P.diagonal(); tw, tv = net.part(taught); taught = tw.sum(1) + tv.sum(1); spare = taught < 1; W0, by_rows, V0 = spare_law(net, x[:n], y[:n] - net.out(x[:n])); own = net.soft(z[:1], P)[3]; v2 = net.v ** 2 + (P.diagonal()[net.M * 24 :].view(17, net.M).T); del P
            likely = by_rows.topk(2000).indices; print(f"      numbers taught by neuron, 5, 50, 95%: {say(taught.quantile(torch.tensor([.05, .5, .95], device=dev, dtype=dd)).tolist())}, of weights into it {say(tw.sum(1).quantile(torch.tensor([.05, .5, .95], device=dev, dtype=dd)).tolist())} of 24; spare {int(spare.sum())} of {net.M}; draws the rows leave to a spare neuron worth {1 / by_rows.square().sum():.1f} of {len(by_rows)}", flush=True)
            plain = net.l.clone(); net.l = torch.full_like(plain, 1 / (1 / plain[~spare]).mean().item()); H = net.curve(); H.diagonal().add_(net.prior()); L_common = torch.linalg.cholesky(H); net.l = plain; H = net.curve(); H.diagonal().add_(net.prior()); out = {q: torch.zeros(len(at), 17, *s, dtype=dd) for q, s in dict(said=(6,), var=(6,), step=(6,), gain=(6,), miss=(), Q=(), var_common=(6,), var_spare=(6,), var_prior=(6,)).items()}
            for i in torch.arange(len(at), device=dev).split(20):
                b = len(i); up, down = [q[i].reshape(-1, 24) for q in sides]; h = apart[i][:, :, None]; change, over, lu, ld = net.soft_change(up, down, own); T = (net.soft_rows(up, change, lu) - net.soft_rows(down, change * 0, ld)).view(b, 6, 17, -1) / h[..., None]; said = (change @ net.v / net.M ** .5).view(b, 6, 17) / h; over = (over @ v2 / net.M).view(b, 6, 17) / h ** 2; h0, l0, rest = [q for q in soft_of(net, z[i], own)]; J = net.soft_rows(z[i], h0, l0); W = torch.linalg.solve_triangular(L, torch.cat([T.flatten(0, 2), J.flatten(0, 1)]).T, upper=False).T; A, B = W[: b * 102].view(b, 102, -1), W[b * 102 :].view(b, 17, -1)
                Q = B @ B.transpose(1, 2) + torch.diag(net.s2) + torch.diag_embed(rest @ v2 / net.M); C = A @ B.transpose(1, 2); K = torch.cholesky_solve(C.transpose(1, 2), torch.linalg.cholesky(Q)).transpose(1, 2); miss = yz[i] - h0 @ net.v / net.M ** .5
                near_ = ~smooth[i.cpu()]; A2 = torch.zeros_like(A)
                if near_.any(): A2[near_.to(dev)] = torch.linalg.solve_triangular(L_common, T[near_.to(dev)].flatten(0, 2).T, upper=False).T.view(int(near_.sum()), 102, -1)
                g2 = lambda w: (torch.tanh(up @ w.T) - torch.tanh(down @ w.T)).square(); few = W0[:2000]; from_prior = (g2(few).mean(1)[:, None] * net.r / net.M).view(b, 6, 17) / h ** 2 * spare.sum() if spare.any() else torch.zeros(b, 6, 17, device=dev, dtype=dd); from_rows = ((g2(W0[likely]) * by_rows[likely]) @ V0[likely] / net.M).view(b, 6, 17) / h ** 2 * spare.sum() if spare.any() else from_prior * 0
                fold = lambda q: q.view(b, 6, 17).transpose(1, 2).cpu(); i = i.cpu()
                out["said"][i], out["var"][i], out["step"][i], out["gain"][i], out["miss"][i], out["Q"][i] = said.transpose(1, 2).cpu(), fold(A.square().sum(2)) + (over + from_rows).transpose(1, 2).cpu(), fold((K @ miss[:, :, None])[:, :, 0]), fold((K * C).sum(2)), miss.cpu(), Q.diagonal(dim1=1, dim2=2).cpu(); out["var_common"][i], out["var_spare"][i], out["var_prior"][i] = fold(A2.square().sum(2)) + over.transpose(1, 2).cpu(), from_rows.transpose(1, 2).cpu(), from_prior.transpose(1, 2).cpu()
            del L_common
            density = []; shift = torch.zeros(len(H), device=dev, dtype=dd)  # the next episodes, each row given all before it
            for X, Y in zip(x[n:].split(200), y[n:].split(200)):
                J = net.rows(X).flatten(0, 1); err = net.s2.repeat(len(X)); e = (Y - net.out(X)).flatten(); W = torch.linalg.solve_triangular(L, J.T, upper=False).T; S = W @ W.T; S.diagonal().add_(err); F = torch.linalg.cholesky(S); u = torch.linalg.solve_triangular(F, (e - J @ shift)[:, None], upper=False)[:, 0]
                density.append((-.5 * u.square() - F.diagonal().log() - .5 * math.log(2 * math.pi)).view(-1, 17).sum(1).cpu()); shift = shift + torch.cholesky_solve(J.T @ ((e - J @ shift) / err)[:, None], torch.linalg.cholesky(H := H + J.T @ (J / err[:, None])))[:, 0]; del L; L = torch.linalg.cholesky(H)
            weight = net.l[:, None].cpu() ** -.5; print(f"      typical weight size of its neurons, 5, 50, 95%: {say(weight[:, 0].quantile(torch.tensor([.05, .5, .95], dtype=dd)).tolist())}; alpha {net.alpha:.3g}; leftover error by output {say(net.s2.sqrt().tolist())}; {time.time() - begun:.0f} s, peak {torch.cuda.max_memory_allocated() / 2 ** 30:.1f} GiB", flush=True)
        keep[name] = dict(**out, density=torch.cat(density), w=net.w.cpu(), v=net.v.cpu(), l=net.l.cpu(), alpha=net.alpha, s2=net.s2.cpu()); del H, L; torch.cuda.empty_cache(); torch.save(keep, FILE); read(keep, log)
    log.close()

def read(keep, log=None):
    ep = at // 1000; one = torch.ones(len(at), dtype=dd); side = smooth[:, None, None]; J = torch.where(side, o["J"][0], o["J"][1]); pick = lambda q: torch.where(side, o["fine_" + q], o["wide_" + q]); a0 = torch.tensor([q["a0"] for q in o["laws"]], dtype=dd); total = lambda q: q.flatten(1).sum(1); sq = lambda q: total(q.square()); raw = o["raw_density"].sum(1); pm = lambda p: f"{p[0]:.3g} +- {p[1]:.2g}"
    kinds = {"all": one > 0, "smooth": o["kind"] == 0, "near": o["kind"] == 1, "other": o["kind"] == 2}; step0 = pick("c") / o["q"][..., None] * o["miss"][..., None]
    def ratio(p, r, w):
        p, r, who = p[w], r[w], ep[w]; v = p.sum() / r.sum(); u = torch.stack([(p - v * r)[who == i].sum() for i in who.unique()]) / r.sum(); return v.item(), (u.square().sum() * len(u) / max(len(u) - 1, 1)).sqrt().item()
    beliefs = {"raw": dict(said=pick("said"), var=a0[:, None] * pick("var"), step=step0, gain=a0[:, None] * pick("c").square() / o["q"][..., None], miss=o["miss"], Q=a0 * o["q"])} | keep
    for name, d in beliefs.items():
        if log and name != list(keep)[-1] and name != "raw": continue
        e = J - d["said"]; met, told, fall, gain = sq(e), total(d["var"]), 2 * total(e * d["step"]) - sq(d["step"]), total(d["gain"]); print(f"== {name}, varied life {life}")
        if name != "raw": g = (d["density"][later - n] - raw).view(NEXT, -1).mean(1); print(f"   (1) next 10 episodes, nats a row over raw: {g.mean():.3g} +- {g.std() / NEXT ** .5:.2g} -> {'PASSES' if g.mean() > 2 * g.std() / NEXT ** .5 else 'fails'}; by episode {say(g.tolist())}")
        by = {t: ratio(met, told, w) for t, w in kinds.items()}; fifths = [ratio(met, told, torch.isin(torch.arange(len(at)), p)) for p in told.argsort().chunk(5)]; fine = lambda q: all(.5 <= r[0] <= 2 for r in q)
        print(f"   (2) slope error^2 met/foretold: {'; '.join(f'{t} {met[w].mean():.3g} / {told[w].mean():.3g} = {pm(by[t])}' for t, w in kinds.items())} -> {'PASSES' if fine(list(by.values())[1:]) else 'fails'}\n   (2b) by fifths of its own foretold slope variance: {'; '.join(pm(q) for q in fifths)} -> {'PASSES' if fine(fifths) else 'fails'}; met by fifth {say([met[p].mean().item() for p in told.argsort().chunk(5)])}, foretold {say([told[p].mean().item() for p in told.argsort().chunk(5)])}")
        print(f"       the move's miss^2 met/foretold: {'; '.join(f'{t} {sq(d[chr(109) + chr(105) + chr(115) + chr(115)])[w].mean():.3g} = {pm(ratio(sq(d[chr(109) + chr(105) + chr(115) + chr(115)]), total(d[chr(81)]), w))}' for t, w in kinds.items())}")
        if "var_spare" in d:
            w = ~smooth; whole = total(d["var"]); print("       shares of the foretold slope variance, near and other: " + "; ".join(f"{t} shared scale {1 - ((total(d['var_common']) + total(d['var_spare']))[q].sum() / whole[q].sum()).item():.2f}, spare neurons weighed by the rows {(total(d['var_spare'])[q].sum() / whole[q].sum()).item():.2g}" for t, q in kinds.items() if t in ("near", "other")) + f"; with spare neurons at their bare prior instead met/foretold would be {'; '.join(t + ' ' + pm(ratio(met, told - total(d['var_spare']) + total(d['var_prior']), q)) for t, q in kinds.items())}")
        for t, w in kinds.items(): f, r = ratio(fall, one, w), ratio(fall, gain, w); print(f"   (3) {t}: fall {pm(f)}, foretold {gain[w].mean():.3g}, met/foretold {pm(r)}" + (f" -> {'PASSES' if f[0] > 2 * f[1] and .5 <= r[0] <= 2 else 'fails'}" if t == "all" else ""), flush=True)
        if log and name != "raw": [log.add_scalar(f"{name}_slope_error_met_over_foretold/{t}", v[0], 0) for t, v in by.items()]; [log.add_scalar(f"{name}_slope_error_met_over_foretold/by_fifth_of_own_variance", v[0], i) for i, v in enumerate(fifths)]; log.add_scalar(f"{name}/nats_a_row_over_raw", g.mean().item(), 0); log.add_scalar(f"{name}/fall_met_over_foretold", ratio(fall, gain, kinds["all"])[0], 0); log.flush()

if "read" in sys.argv: read(torch.load(FILE, weights_only=False))
else: run()

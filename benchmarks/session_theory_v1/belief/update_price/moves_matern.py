# Can a no-noise Matern belief of unknown index foretell its misses of (state, act) -> change of the 17 numbers seen? Exact Gaussian solves, one step, lived rows only, nothing rolled out.
# Rows, units, contact and nets as in moves_belief.py / moves_power.py: spreads from the first 4/5 of n; nets fit those, stop on the next rows; the 6 episodes after n test. The belief holds ALL n rows.
# raw: k = a M_index(|(x - x') / l|), 23 inputs, one length each, per output. Index from {1/4, 1/2, 1, 3/2, 2, 5/2, 7/2} (1/4 is exp(-sqrt r); the rest are Matern). No noise term.
# features: distance also gets the second hidden layer of a net (one length) and that net's forecast of the output (one length); the raw lengths keep their ratios. The net sees no scored row, not even to stop.
# Evidence is one step ahead in life's order: each scored row given all rows before it. Scored: the second half of n (raw); the rows after those that stopped the net (features). Amplitude exact in closed form.
# Repeats: a body lying still writes the same row thousands of times. A row within 1e-5 spreads of an earlier kept one is left out of the belief and of the evidence; exact repeats say nothing.
# Known rounding (float32 rows; about 1e-15 to 1e-12 of a spread^2) sits on the diagonal in place of a noise term. Further jitter only if a factor fails, and is printed.
# Lengths climb that evidence with each scored row given its 128 nearest earlier rows (diagonal at least 1e-12 there); the index is then settled by the exact evidence, all earlier rows, among the climb's best, 1/2, 3/2 and 5/2.
# One length for all inputs ("alike") is weighed against 23 by the same evidence, never by test rows.
# Also: each fixed index; with a noise term (index picked again); scale-only: variances times c per output, c = mean miss^2/variance on the scored rows after the net's, told as unseen episodes.
# held: test rows told from the n rows. lived: each test row told after writing those before it.
# Pass, set beforehand: in both lives, at 10,000 and 30,000, for smooth and contact-changing rows separately, positions and velocities, every tenth's met/foretold (held) is in [1/2, 2],
# and its mean miss is within 1.5 of the net's: the better on test of the net that chose its width on the stopping rows and the same refitted on all n rows.
# tilt: slope of the lived evidence on adding B exp(-distance), same metric, at B = 0, from the raw solve only (moves_matern_read.py reads it with the saved forecasts).
#   moves_matern.py LIFE N        everything
#   moves_matern.py LIFE N tilt   raw only: climb again from the same seed to the index already saved, check the saved forecasts come back, save the tilt
exec(open("benchmarks/session_theory_v1/belief/update_price/moves_belief.py").read().split("fits, foretold = {}")[0])
import time
torch.cuda.set_per_process_memory_fraction(8.2 * 2 ** 30 / torch.cuda.get_device_properties(0).total_memory)  # fail here rather than crowd out the other job
# --- kernels and solves
INDEX, T, NEAR = (.25, .5, 1., 1.5, 2., 2.5, 3.5), 1000, 128
class Matern(torch.autograd.Function):  # squared distance -> correlation; slope in squared distance by hand
    @staticmethod
    def forward(ctx, d2, v):
        z = (2 * v * d2).sqrt(); e = torch.exp(-z); k0, k1 = torch.special.modified_bessel_k0, torch.special.modified_bessel_k1
        if v == .25: r = d2.sqrt(); k = torch.exp(-r.sqrt()); g = -.25 * r ** -1.5 * k
        elif v == .5: k = e; g = -.5 * e / z
        elif v == 1: g = -k0(z); k = z * k1(z)
        elif v == 1.5: k, g = (1 + z) * e, -1.5 * e
        elif v == 2: a = z * k1(z); k, g = .5 * z * z * k0(z) + a, -a
        elif v == 2.5: k, g = (1 + z + z * z / 3) * e, -5 / 6 * (1 + z) * e
        elif v == 3.5: k, g = (1 + z + .4 * z * z + z ** 3 / 15) * e, -7 / 30 * (3 + 3 * z + z * z) * e
        same = d2 == 0; ctx.save_for_backward(g.masked_fill(same, 0)); return k.masked_fill(same, 1)
    @staticmethod
    def backward(ctx, out): return out * ctx.saved_tensors[0], None

gap2 = lambda a, b: torch.cdist(a, b, compute_mode="donot_use_mm_for_euclid_dist").square()  # by differences: nearby rows must not drown in rounding
def ahead(z, y, rows, v, noise=1e-12):
    """each row given its nearest earlier rows: (miss / spread, spread^2), both in units of the amplitude"""
    with torch.no_grad():
        d = torch.cdist(z[rows].float(), z[: int(rows.max())].float()); d.masked_fill_(torch.arange(d.shape[1], device=z.device)[None] >= rows[:, None], torch.inf)
        i = torch.cat([d.topk(NEAR, largest=False).indices, rows[:, None]], 1)
    eye = torch.eye(NEAR + 1, device=z.device, dtype=dd); p = z[i]; L = torch.linalg.cholesky(Matern.apply(gap2(p, p), v) + noise * eye)
    return torch.linalg.solve_triangular(L, y[i][:, :, None], upper=False)[:, -1, 0], L[:, -1, -1].square()
cost = lambda e, s: .5 * (e.square().mean().log() + s.log().mean() + 1 + math.log(2 * math.pi))  # nats a row, amplitude at its best

def climb(place, start, y, first, n, v, steps, noisy):
    """place(numbers) -> scaled inputs; the last number is log noise when noisy"""
    w = start.clone().requires_grad_(); opt = torch.optim.Adam([w], lr=.08, betas=(.9, .99)); g = torch.Generator(w.device).manual_seed(1); add = lambda: 1e-12 + (w[-1].exp() if noisy else 0.)
    for t in range(steps):
        opt.param_groups[0]["lr"] = .08 * min(1, 2 * (1 - t / steps)); e, s = ahead(place(w), y, torch.randint(first, n, (256,), device=w.device, generator=g), v, add())
        opt.zero_grad(); cost(e, s).backward(); opt.step()
        with torch.no_grad(): w[: -1 if noisy else None].clamp_(-3, 6); w[-1:].clamp_(-23 if noisy else -3, 6)
    with torch.no_grad(): e, s = zip(*[ahead(place(w), y, r, v, add()) for r in torch.linspace(first, n - 1, min(4096, n - first), device=w.device).long().split(256)])
    return w.detach(), cost(torch.cat(e), torch.cat(s)).item()

def solve(z, y, v, noise, edges):
    """rows of the exact lower factor of the correlation of all rows, in strips of at most T that break at the edges, and its solve of y; the least further jitter that factorises"""
    at = [slice(i, min(i + T, b)) for a, b in zip(edges, edges[1:]) for i in range(a, b, T)]
    for jitter in (0., *[10. ** x for x in range(-12, -3)]):
        R, out = [], torch.zeros_like(y)
        for i, a in enumerate(at):
            r = z.new_empty(a.stop - a.start, a.stop)
            for b in at[: i + 1]: r[:, b] = Matern.apply(gap2(z[a], z[b]), v)
            r[:, a].diagonal().add_(noise + jitter)
            for j, b in enumerate(at[: i + 1]):
                if j: r[:, b] -= r[:, : b.start] @ (R[j] if j < i else r)[:, : b.start].T
                if j < i: r[:, b] = torch.linalg.solve_triangular(R[j][:, b], r[:, b].T, upper=False).T
            c, bad = torch.linalg.cholesky_ex(r[:, a])
            if bad: break
            r[:, a] = c; out[a] = torch.linalg.solve_triangular(c, (y[a] - r[:, : a.start] @ out[: a.start])[:, None], upper=False)[:, 0]; R.append(r)
        if not bad: return R, out, jitter
        del R, r, c
    raise RuntimeError("no jitter up to 1e-4 factorises")
def strips(R, first, last): return [r for r in R if first <= r.shape[1] - len(r) and r.shape[1] <= last]
def told(R, out, first, last):  # rows first..last given the rows before first: miss, variance
    m, s = zip(*[(r[:, first:] @ out[first : r.shape[1]], r[:, first:].square().sum(1)) for r in strips(R, first, last)]); return torch.cat(m), torch.cat(s)
def step_ahead(R, out, first, last): return out[first:last], torch.cat([r[:, -len(r) :].diagonal().square() for r in strips(R, first, last)])  # each given all before it: miss / spread, variance
def tilt(z, R, out, first):
    """for each row from first on, given all before it, with U = exp(-distance): slope of its variance over its variance, and of its forecast over its spread"""
    stops = [r.shape[1] for r in R]; at = [slice(b - len(r), b) for r, b in zip(R, stops)]; i0 = next(i for i, a in enumerate(at) if a.start == first)
    past, rest = torch.zeros_like(out), out[:first].clone()  # K^-1 y of the rows before
    for a, r in reversed(list(zip(at[:i0], R))): past[a] = torch.linalg.solve_triangular(r[:, a].T, rest[a][:, None], upper=True)[:, 0]; rest[: a.start] -= r[:, : a.start].T @ past[a]
    wide, lean = [], []
    for i in range(i0, len(at)):
        a = at[i]; W = z.new_zeros(len(R[i]), a.stop); W[:, a] = torch.eye(len(R[i]), device=z.device, dtype=dd)  # these rows of the factor's inverse
        for j in range(i, -1, -1): b = at[j]; W[:, b] = torch.linalg.solve_triangular(R[j][:, b], W[:, b], upper=False, left=False); W[:, : b.start] -= W[:, b] @ R[j][:, : b.start]
        G = torch.zeros_like(W)
        for b in at[: i + 1]:
            for c in at[: i + 1]: G[:, b] += W[:, c] @ torch.cdist(z[c], z[b], compute_mode="donot_use_mm_for_euclid_dist").neg().exp()
        M = G @ W.T; wide.append(M.diagonal().clone()); lean.append(G @ past[: a.stop] + M.tril(-1) @ out[a]); past[: a.stop] += W.T @ out[a]
    return torch.cat(wide), torch.cat(lean)
# --- the test
n = ns[0]; held = max(1000, n // 5 // 1000 * 1000); cutat, mid, half, end = n - held, n - held // 2000 * 1000, n // 2, n + 6000; begun = time.time()
mx, sx, my, sy = X[:cutat].mean(0), X[:cutat].std(0), Y[:cutat].mean(0), Y[:cutat].std(0); x, y = (X[:end] - mx) / sx, (Y[:end] - my) / sy; del X, Y
kinds, off = contacts(n, end); turning = kinds == 2; test = slice(n, end); nets = {}; again_only = "tilt" in sys.argv; tilts = dict(wide=[], lean=[], z=[], amplitude=[], index=[], logs=[])
for width in (() if again_only else (64, 256, 1024)): p, stop = train(x[:cutat], y[:cutat], x[cutat:mid], y[cutat:mid], width); nets[width] = ((net(p, x[cutat:mid])[0] - y[cutat:mid]).square().mean().item(), p, stop)
if not again_only:
    width = min(nets, key=lambda k: nets[k][0]); p = nets[width][1]; again, _ = train(x[:n], y[:n], x[:n:7], y[:n:7], width)
    part = lambda m: [m[:, g].mean().item() for g in GROUPS.values()]; unseen = lambda p: (net(p, x[test])[0] - y[test]).square(); bar = min(part(unseen(p)), part(unseen(again)), key=sum)
    print(f"life {life} n {n}, simulator lands within {off:.2g}, contact changes in {turning.double().mean():.2f} of test turns. nets, unseen miss^2 positions, velocities: "
          + "; ".join(f"{k}: {say(part(unseen(q[1])))} (stopped {q[2]})" for k, q in nets.items()) + f"; chosen {width}, refitted on all rows {say(part(unseen(again)))}; to beat within 1.5: {say(bar)}", flush=True)
    with torch.no_grad(): guess, _, h = net(p, x); h = h - h[:cutat].mean(0); h = h / h[:cutat].square().sum(1).mean().sqrt()
del nets; torch.cuda.empty_cache(); beliefs = {}; FORECASTS = f"/var/tmp/oab/leak/matern_{life}_{n}.pt"
ulp = lambda v: 2. ** (v.abs().clamp(min=1e-30).log2().floor() - 23); r = rows[:n].to(dev); at = ulp(r).square() / 12; rounding = ((at[:, 23:40] + at[:, :17]).mean(0) / sy ** 2 + (at[:, :23].mean(0) / sx ** 2).sum()).tolist(); del r, at
keep = torch.ones(n, dtype=torch.bool, device=dev)  # in life's order, against kept rows only
for a in range(0, n, 1000):
    d = torch.cdist(x[a : a + 1000], x[: a + 1000], compute_mode="donot_use_mm_for_euclid_dist") <= 1e-5; keep[a : a + 1000] &= ~(d[:, :a] & keep[:a]).any(1); inner = d[:, a:].cpu(); mine = keep[a : a + 1000].cpu()
    for i in inner.tril(-1).any(1).nonzero()[:, 0].tolist(): mine[i] &= not (inner[i, :i] & mine[:i]).any()
    keep[a : a + 1000] = mine.to(dev)
order = torch.cat([keep.nonzero()[:, 0], torch.arange(n, end, device=dev)]); turn = n; half, mid, n = (int(keep[:b].sum()) for b in (half, mid, n)); end = n + 6000; x, y = x[order], y[order]; guess, h = (None, None) if again_only else (guess[order], h[order]); test = slice(n, end); edges = [0, half, mid, n, end]
print(f"   repeats left out: {turn - n} of {turn} rows; the belief holds {n}, evidence scores {n - half} (raw), {n - mid} (features); known rounding {min(rounding):.0e} to {max(rounding):.0e} of a spread^2", flush=True)
def put(name, k, miss, var, **more):
    b = beliefs.setdefault(name, dict(miss=torch.zeros(6000, 17, device=dev, dtype=dd), var=torch.zeros(6000, 17, device=dev, dtype=dd), more=[])); b["miss"][:, k], b["var"][:, k] = miss, var; b["more"].append(more)

def tilted(v, w, k):
    z = x / w.exp(); R, out, _ = solve(z, y[:, k], v, rounding[k], edges); a = step_ahead(R, out, half, n)[0].square().mean().item(); wide, lean = tilt(z, R, out, n); m, u = told(R, out, n, end)
    for name, q in dict(wide=wide.cpu(), lean=lean.cpu() / a ** .5, z=out[n:].cpu() / a ** .5, amplitude=a, index=v, logs=w.cpu()).items(): tilts[name].append(q)
    del R; torch.cuda.empty_cache(); return m, a * u
def nearest_row(rows, among, before=False):  # plain distance in spreads, 23 inputs
    d = torch.cdist(x[rows], x[among], compute_mode="donot_use_mm_for_euclid_dist"); return (d.masked_fill(torch.ones_like(d, dtype=torch.bool).triu(), torch.inf) if before else d).min(1).values
def save_forecasts(old): held = nearest_row(test, slice(0, n)); old.update(kinds=kinds.cpu(), held=held.cpu(), any=torch.minimum(held, nearest_row(test, test, True)).cpu(), rounding=rounding, tilt={a: torch.stack(b, 1) if a in ("wide", "lean", "z", "logs") else b for a, b in tilts.items()}); torch.save(old, FORECASTS)
if again_only:
    old = torch.load(FORECASTS, weights_only=False)
    for k in range(17):
        v = old["beliefs"]["raw, held"]["more"][k]["index"]; raw = lambda w: x[:n] / w[:23].exp(); start = torch.full((23,), math.log(5.), device=dev, dtype=dd); w = climb(raw, start, y[:, k], half, n, 1.5, 200, False)[0]
        if v != 1.5: w = climb(raw, w, y[:, k], half, n, v, 60, False)[0]
        m, u = tilted(v, w, k); b = old["beliefs"]["raw, held"]; print(f"   output {k}: index {v:g}; saved forecasts come back within {(m.cpu() - b['miss'][:, k]).abs().max():.1e}, variances within {(u.cpu() / b['var'][:, k] - 1).abs().max():.1e}", flush=True)
    save_forecasts(old); sys.exit()

for k in range(17):
    t, base = y[:, k], time.time(); ways, start = {}, torch.full((23,), math.log(5.), device=dev, dtype=dd); raw = lambda w: x[:n] / w[:23].exp()
    def settle(name, z, v, first, noise=0.):
        """exact: evidence a row from first and from mid; the tests"""
        R, out, jitter = solve(z, t, v, noise + rounding[k], edges); e, s = step_ahead(R, out, first, n); a = e.square().mean(); late = cost(*step_ahead(R, out, mid, n)).item(); m, u = told(R, out, mid, n); c = (m.square() / u).mean()
        known = cost(e, s).item(); m, u = told(R, out, n, end); e, s2 = step_ahead(R, out, n, end); r = dict(index=v, evidence=known, late=late, jitter=jitter, noise=noise, amplitude=a.item(), held=(m, a * u), lived=(e * s2.sqrt(), a * s2), scaled=(m, c * u)); del R; torch.cuda.empty_cache(); return r
    ways[1.5] = climb(raw, start, t, half, n, 1.5, 200, False)
    for v in INDEX:
        if v != 1.5: ways[v] = climb(raw, ways[1.5][0], t, half, n, v, 60, False)
    alike = min(climb(lambda w: x[:n] / w.exp(), start[:1], t, half, n, v, 30, False)[1] for v in (.5, 1.5, 2.5)); best = min(ways, key=lambda v: ways[v][1])
    exact = {v: settle("raw", x / ways[v][0].exp(), v, half) for v in sorted({best, .5, 1.5, 2.5})}; pick = min(exact, key=lambda v: exact[v]["evidence"])
    for name, r in (("raw", exact[pick]), *((f"index {v}", exact[v]) for v in (.5, 1.5, 2.5))):
        for way in ("held", "lived", "scaled"): put(f"{name}, {way}", k, *r[way], index=r["index"], jitter=r["jitter"])
    noisy = {v: climb(raw, torch.cat([ways[v][0], start[:1] * 0 - 7]), t, half, n, v, 60, True) for v in {best, 1.5, 2.5, 3.5}}; v = min(noisy, key=lambda v: noisy[v][1]); w = noisy[v][0]
    r = settle("noise", x / w[:23].exp(), v, half, w[23].exp().item()); more = dict(index=v, jitter=r["jitter"]); [put(f"noise, {way}", k, *r[way], **more) for way in ("held", "lived", "scaled")]; loud = r
    feats = {}
    for v in INDEX:
        shape = ways[v][0].exp(); join = lambda w, m=n: torch.cat([x[:m] / shape / w[0].exp(), h[:m] / w[1].exp(), guess[:m, k : k + 1] / w[2].exp()], 1)
        w, e = climb(join, torch.tensor([.7, .7, .7], device=dev, dtype=dd), t, mid, n, v, 60, False); feats[v] = (w, e, join(w, end))
    found = {v: settle("features", feats[v][2], v, mid) for v in sorted({min(feats, key=lambda v: feats[v][1]), pick})}; v = min(found, key=lambda v: found[v]["evidence"]); f = found[v]
    [put(f"features, {way}", k, *f[way], index=v, jitter=f["jitter"]) for way in ("held", "lived", "scaled")]
    tilted(pick, ways[pick][0], k); r = exact[pick]; met = lambda r: r["held"][0].square().mean().item()
    whole = " ".join(f"{v:g}:{q['evidence']:.3f}" for v, q in exact.items()); chosen = min(found, key=lambda v: found[v]["evidence"])
    print(f"   output {k}: nats a row by index, near rows {' '.join(f'{v:g}:{ways[v][1]:.3f}' for v in INDEX)} (alike {alike:.3f}); exact {whole} -> {pick:g}; lengths {say(ways[pick][0].exp().sort().values[[0, 5, 11, 17, 22]].tolist())}"
          f" | noise: index {loud['index']:g} share {loud['noise']:.1e} {loud['evidence']:.3f} | late rows raw {r['late']:.3f} noise {loud['late']:.3f} features {f['late']:.3f} index {chosen:g} scales {say(feats[chosen][0].exp().tolist())}"
          f" | jitter {r['jitter']:.0e} {f['jitter']:.0e} | met raw {met(r):.3g} noise {met(loud):.3g} features {met(f):.3g} net {(guess[test, k] - t[test]).square().mean():.3g} | {time.time() - base:.0f} s, peak {torch.cuda.max_memory_allocated() / 2 ** 30:.1f} GiB", flush=True)
    del exact, found, feats, r, f, loud; torch.cuda.empty_cache()

save_forecasts(dict(beliefs={a: dict(miss=b["miss"].cpu(), var=b["var"].cpu(), more=b["more"]) for a, b in beliefs.items()}, bar=bar))
for name, b in beliefs.items():
    good, lines, m2 = True, [], b["miss"].square()
    for g, at in GROUPS.items():
        near = m2[:, at].mean().item() / bar[list(GROUPS).index(g)]; good &= near <= 1.5; line = f"      {g}: miss {m2[:, at].mean():.3g} = {near:.2f} of the net's, score {score(b['miss'], b['var'])[:, at].mean():.3f};"
        for title, side in (("smooth", ~turning), ("changing", turning)):
            m, s = m2[side][:, at], b["var"][side][:, at]; order = s.argsort(0); cut = lambda q: torch.stack([c.sum() for c in q.gather(0, order).chunk(10)]); ratio = cut(m) / cut(s); good &= bool(((ratio >= .5) & (ratio <= 2)).all())
            line += f" {title} met/foretold {m.mean() / s.mean():.2f}, tenths {say(ratio.tolist())};"
        lines.append(line)
    index = [q["index"] for q in b["more"]]; print(f"   {name}: {'PASSES' if good else 'fails'} here; index by output {say(index)}; most jitter {max(q['jitter'] for q in b['more']):.0e}\n" + "\n".join(lines), flush=True)
print(f"done in {(time.time() - begun) / 60:.0f} min", flush=True)

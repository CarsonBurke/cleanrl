# moves_slope_matern.py asks what one written row teaches about the act's effect; there the miss had the right size but shared only half of what was foretold with the slope's error. Here the move is a smooth part plus
# a rough one, and the slope is read from the SMOOTH part alone. Covariance a [(1 - s) S(d) + s exp(-d / o)], S Matern of index 3/2 or 5/2, d with a length per input, o the remainder's own overall length.
# This linear read is the same for a rough Gaussian remainder and for a map that jumps between cells (equal covariances); in the cells the smooth part's slope is the real one almost everywhere.
# Fit: 23 lengths, o and s climb the one-step-ahead evidence of moves_matern.py with its optimiser, seed, batches and 200 steps, from the pure kernel's lengths, o = 1, s = 1/2. The exact evidence then picks among
#   S 3/2, S 5/2 (s = 0: no split) and the two splits. a in closed form. No slope, simulator or unseen row enters it.
# Write of row z0: the slope moves by g m, g = c_S(J, z0) / (q + rho): c_S the belief's covariance of the smooth part's J with the whole new value. Foretold fall a c_S^2 / (q + rho); foretold squared error a c_SS(J, J).
#   c_SS is of the smooth part's slope only; the true difference over .05 near a contact also holds jumps it doesn't count.
# "raw" is the old belief, refitted by the same code, on the same rows. Rows: 2,000, 100 through each of the episodes 21 to 40 after n; nothing was looked at there before.
# Target, the same for both: rows smooth by moves_slope_matern.py's test, the simulator's difference at .001 (belief: derivative; raw with index 1 or under: its own difference at .05); near and other rows, at .05 on both sides. All of g uses c_S itself, not half the slope of the whole variance (equal only when s = 0).
# Fall = shared - |step|^2, shared = 2 e . step. If the belief is right |step|^2 averages the foretold fall and shared twice that; each is printed over its foretelling. (The row's miss with a random sign would give -|step|^2.)
# scale: shared / (2 |step|^2), the share of the step that would have been best. +- by episode, linearised for ratios.
# Diagnostic, no part of the mark: all rows in tenths by the belief's surprise on the turn BEFORE the written one, sum over outputs of miss^2 / foretold.
# Mark, set beforehand: on ALL rows (the main one; smooth uses the true slope) and on smooth ones, in both lives: fall above nought by 2 se and met/foretold in [1/2, 2]. Nearby-miss falls must not be worse than raw's.
#   moves_slope_split.py LIFE N [check | read]     check: output 0 only, the split forced, prints how well formulas agree with brute force
import sys
FOLDER = "benchmarks/session_theory_v1/belief/update_price/"; OLD = f"/var/tmp/oab/leak/slope_matern_{sys.argv[1]}_{sys.argv[2]}.pt"; FILE = OLD.replace("matern", "split"); SKIP, EPISODES, EACH, AFTER = 20, 20, 100, 10
source = open(FOLDER + "moves_slope_matern.py").read(); exec(source[source.index("def true_slopes"):source.index("def fit_and_save")])

class Law:
    """correlation from squared distance; v a plain index, or (index, s, o)"""
    @staticmethod
    def apply(d2, v): return (1 - v[1]) * Plain.apply(d2, v[0]) + v[1] * Plain.apply(d2 / v[2] ** 2, .5) if isinstance(v, tuple) else Plain.apply(d2, v)

def climb_split(start, y, first, n, v, steps):  # climb() of moves_matern.py with o and s among the numbers
    w = torch.cat([start, start.new_zeros(2)]).requires_grad_(); opt = torch.optim.Adam([w], lr=.08, betas=(.9, .99)); g = torch.Generator(w.device).manual_seed(1); law = lambda: (v, w[24].sigmoid(), w[23].exp())
    for t in range(steps):
        opt.param_groups[0]["lr"] = .08 * min(1, 2 * (1 - t / steps)); e, s = ahead(x[:n] / w[:23].exp(), y, torch.randint(first, n, (256,), device=w.device, generator=g), law())
        opt.zero_grad(); cost(e, s).backward(); opt.step()
        with torch.no_grad(): w[:23].clamp_(-3, 6); w[23].clamp_(-6, 6)
    w = w.detach(); return w[:23], (v, w[24].sigmoid().item(), w[23].exp().item())

def rows_at(base):
    at = (base + 1000 * torch.arange(EPISODES)[:, None] + torch.linspace(5, 985, EACH).long()).flatten(); N = len(at); norm = lambda s: (((r := rows[s].to(dev))[:, :23] - mx) / sx, (r[:, 23:40] - r[:, :17] - my) / sy)
    x0, y0 = norm(at); xb, yb = norm(at - 1); later = torch.stack([i + 1 + torch.cdist(x0[j : j + 1], norm(slice(i + 1, i // 1000 * 1000 + 1000))[0])[0].topk(AFTER, largest=False).indices.cpu() for j, i in enumerate(at.tolist())])
    x1, y1 = norm(later.flatten()); acts = rows[at][:, 17:23].to(dev); up, down = x0[:, None].repeat(1, 6, 1), x0[:, None].repeat(1, 6, 1)
    for j in range(6): up[:, j, 17 + j], down[:, j, 17 + j] = [(z - mx[17 + j]) / sx[17 + j] for z in ((acts[:, j] + .05).clamp(max=1), (acts[:, j] - .05).clamp(min=-1))]
    return dict(at=at, x0=x0, y0=y0, x1=torch.cat([x1.view(N, AFTER, 23), xb[:, None]], 1), y1=torch.cat([y1.view(N, AFTER, 17), yb[:, None]], 1), up=up, down=down, apart=torch.stack([up[:, j, 17 + j] - down[:, j, 17 + j] for j in range(6)], 1))

def smooth_of(v): return (v[0], 1 - v[1]) if isinstance(v, tuple) else (v, 1.)  # index and weight of the part whose slope is read
def back(R, out):
    w = out.clone()
    for r in reversed(R): a = slice(r.shape[1] - len(r), r.shape[1]); w[a] = torch.linalg.solve_triangular(r[:, a].T, w[a][:, None], upper=True)[:, 0]; w[: a.start] -= r[:, : a.start].T @ w[a]
    return w

def look(R, out, seen, l, v, rho, D, i, k):
    """rows i of D, output k: miss, q + rho; nearby misses and their covariance with z0; the read part's J, its covariance with z0 and its variance, as a derivative (fine) and between acts .05 apart (wide); all over a"""
    whole, square, flat, b = (lambda d2: Law.apply(d2, v)), (lambda q: q.square().sum(-1)), (lambda q: q.reshape(-1, 23)), len(i); u_, m_ = smooth_of(v); part = lambda d2: m_ * Plain.apply(d2, u_)
    z, near, u, w, apart = D["x0"][i] / l, D["x1"][i] / l, D["up"][i] / l, D["down"][i] / l, D["apart"][i]
    right = [whole(gap2(seen, z)), whole(gap2(seen, flat(near))), (part(gap2(seen, flat(u))) - part(gap2(seen, flat(w)))) / apart.flatten()]
    if u_ > 1: g = -m_ * u_ / (u_ - 1) * Plain.apply(gap2(seen, z) * u_ / (u_ - 1), u_ - 1); right.append((g[:, :, None] * (z[None, :, 17:] - seen[:, None, 17:]) / l[17:]).flatten(1))
    B = torch.cat(right, 1); V = torch.zeros_like(B)
    for r in R: a = slice(r.shape[1] - len(r), r.shape[1]); V[a] = torch.linalg.solve_triangular(r[:, a], B[a] - r[:, : a.start] @ V[: a.start], upper=False)
    P = V.split([q.shape[1] for q in right], 1); V0, said = P[0], [(q * out[:, None]).sum(0) for q in P]; V1 = P[1].view(-1, b, AFTER + 1); with0 = lambda q: (q * V0[:, :, None]).sum(0)
    start = [(part(square(u - z[:, None])) - part(square(w - z[:, None]))) / apart, 0.]; var = [(2 * m_ - 2 * part(square(u - w))) / apart.square(), m_ * u_ / (u_ - 1) / l[17:].square() if u_ > 1 else 0.]
    r = dict(q=(1 - V0.square().sum(0)).clamp(min=0) + rho, miss=D["y0"][i, k] - said[0], miss1=D["y1"][i, :, k] - said[1].view(b, AFTER + 1), c1=whole(square(near - z[:, None])) - with0(V1))
    r |= dict(miss_before=r["miss1"][:, -1], q_before=(1 - V1[:, :, -1].square().sum(0)).clamp(min=0) + rho, miss1=r["miss1"][:, :-1], c1=r["c1"][:, :-1])  # the last of them is the turn before
    for name, s, q, a, c in zip(("wide", "fine"), said[2:], P[2:], start, var): q = q.view(-1, b, 6); r |= {f"{name}_said": s.view(b, 6), f"{name}_c": a - with0(q), f"{name}_var": c - q.square().sum(0)}
    if u_ <= 1: r |= {f"fine_{q}": r[f"wide_{q}"] for q in ("said", "c", "var")}
    return r

def brute(t, l, v, rho, D, edges):
    """output 0, row 0: the read slope against differences of the read part's mean, and the write against solving with the row in"""
    seen = x[:n] / l; R, out, _ = solve(seen, t, v, rho, edges); i = torch.arange(1, device=dev); r = look(R, out, seen, l, v, rho, D, i, 0); u_, m_ = smooth_of(v); name = "fine" if u_ > 1 else "wide"
    e = torch.zeros(6, 23, device=dev, dtype=dd); e[range(6), range(17, 23)] = 1e-4; z = D["x0"][:1]; diff = (m_ * Plain.apply(gap2(torch.cat([z + e, z - e]) / l, seen), u_) @ back(R, out)).view(2, 6); diff = (diff[0] - diff[1]) / 2e-4
    del R; more = torch.cat([seen, z / l]); R, out, _ = solve(more, torch.cat([t, D["y0"][:1, 0]]), v, rho, [*edges, n + 1]); now = look(R, out, more, l, v, rho, D, i, 0)[f"{name}_said"][0]; was = r[f"{name}_said"][0]; by = r[f"{name}_c"][0] / r["q"][0] * r["miss"][0]
    print(f"   check, law {v}: slope {say(was.tolist())}, off differences by {(diff - was).norm() / was.norm():.1e}; write {say(by.tolist())}, off a full solve by {(now - was - by).norm() / by.norm():.1e}", flush=True)

def fit_and_save(check):
    exec(open(FOLDER + "moves_matern.py").read().split("\nfor k in range(17):")[0], globals()); globals().update(Plain=Matern, Matern=Law)
    old, fresh = rows_at(turn), rows_at(turn + SKIP * 1000); at, N, edges = fresh["at"], len(fresh["at"]), [0, half, mid, n]; saved = torch.load(OLD, weights_only=False); assert (saved["at"] == old["at"]).all()
    J, flips, turns, off = true_slopes(at[:20] if check else at); J = J * (sx[17:23] / sy[:, None]).cpu(); rough = (J[1] - J[0]).flatten(1).norm(dim=1) / J[0].flatten(1).norm(dim=1); kind = torch.where(flips, 1, torch.where(rough > .1, 2, 0))
    z = fresh["x0"].clone().requires_grad_(); nets_own = torch.stack([torch.autograd.grad(net(again, z)[0][:, k].sum(), z)[0][:, 17:23] for k in range(17)], 1).cpu()
    print(f"   rows {at[0]} to {at[-1]}, simulator lands within {off:.2g}; smooth {(kind == 0).double().mean():.2f} near {(kind == 1).double().mean():.2f} other {(kind == 2).double().mean():.2f}", flush=True); keep, laws = dict(raw={}, split={}), []
    for k in range(1 if check else 17):
        begun, t = time.time(), y[:n, k]; start = torch.full((23,), math.log(5.), device=dev, dtype=dd); raw = lambda w: x[:n] / w[:23].exp(); ways = {1.5: climb(raw, start, t, half, n, 1.5, 200, False)}
        for v in INDEX:
            if v != 1.5: ways[v] = climb(raw, ways[1.5][0], t, half, n, v, 60, False)
        splits = [climb_split(ways[v][0], t, half, n, v, 200) for v in (1.5, 2.5)]; best = min(ways, key=lambda v: ways[v][1]); tried = {v: ways[v][0] for v in sorted({best, .5, 1.5, 2.5})}; tried |= {v: w for w, v in splits}
        with torch.no_grad():
            seen_by = {}
            for v, w in tried.items(): R, out, jitter = solve(x[:n] / w.exp(), t, v, rounding[k], edges); e, s = step_ahead(R, out, half, n); seen_by[v] = (cost(e, s).item(), e.square().mean().item(), jitter); del R
            pick = dict(raw=min((v for v in tried if not isinstance(v, tuple)), key=lambda v: seen_by[v][0]), split=min((v for v in tried if isinstance(v, tuple) or v in (1.5, 2.5)), key=lambda v: seen_by[v][0]))
            for name, v in pick.items():
                l, a = tried[v].exp(), seen_by[v][1]; seen = x[:n] / l; torch.cuda.empty_cache(); R, out, jitter = solve(seen, t, v, rounding[k], edges); rho = rounding[k] + jitter; laws.append(dict(output=k, belief=name, law=v, lengths=l.cpu(), a=a, evidence=seen_by[v][0], jitter=jitter))
                if name == "raw":  # against the finished run, its first 50 rows
                    i = torch.arange(50, device=dev); r = look(R, out, seen, l, v, rho, old, i, k); far = " ".join(f"{q} {(r[q].cpu() - saved[q][:50, k]).norm() / saved[q][:50, k].norm():.0e}" for q in ("q", "miss", "fine_said", "fine_c", "wide_said", "c1")); far += f" a {abs(a / saved['size'][k].item() - 1):.0e}"
                if k == 0 and name == "raw":
                    one, two = [look(R, out, x[:n] / l, l, q, rho, old, i, k) for q in (v, (v, 0., 1.))]; print(f"   check: s = 0 through the split's code differs from raw by at most {max(((one[q] - two[q]).norm() / one[q].norm()).item() for q in one):.0e}", flush=True)
                if not check:
                    for i in torch.arange(N, device=dev).split(50):
                        for q, z in (look(R, out, seen, l, v, rho, fresh, i, k) | dict(size=torch.full((len(i),), a, dtype=dd))).items(): keep[name].setdefault(q, torch.zeros(N, 17, *z.shape[1:], dtype=dd))[i.cpu(), k] = z.cpu()
                del R
            if k == 0:
                for v in {pick["split"], min((v for _, v in splits), key=lambda v: seen_by[v][0])}: brute(t, tried[v].exp(), v, rounding[k] + seen_by[v][2], old, edges)
            torch.cuda.empty_cache()
        v = pick["split"]; v = v if isinstance(v, tuple) else (v, 0., 1.)
        print(f"   output {k}: raw index {pick['raw']:g} evidence {seen_by[pick['raw']][0]:.3f} (off the finished run: {far}) | split: smooth {v[0]:g}, rough share {v[1]:.2g}, its length {v[2]:.2g}, evidence {seen_by[pick['split']][0]:.3f}; all tried "
              + " ".join((f"{q[0]:g}+{q[1]:.2g}" if isinstance(q, tuple) else f"{q:g}") + f":{e[0]:.3f}" for q, e in seen_by.items()) + f" | jitter {jitter:.0e} | {time.time() - begun:.0f} s, peak {torch.cuda.max_memory_allocated() / 2 ** 30:.1f} GiB", flush=True)
    if not check: torch.save(dict(**keep, laws=laws, J=J, net=nets_own, kind=kind, turns=turns, rough=rough, sign=saved["sign"], at=at), FILE)

def read():
    d = torch.load(FILE, weights_only=False); ep, kind = d["at"] // 1000, d["kind"]; fine = (kind == 0)[:, None, None]; T = torch.where(fine, d["J"][0], d["J"][1]); sq = lambda z: z.square().flatten(1).sum(1); one = torch.ones(len(ep), dtype=dd); got = {}
    for name in ("raw", "split"):
        r = d[name]; a, q, m = r["size"], r["q"], r["miss"]; pick = lambda s: torch.where(fine, r["fine_" + s], r["wide_" + s]); e, c = T - pick("said"), pick("c"); step = c / q[..., None] * m[..., None]; s1 = r["c1"] / q[..., None] * m[..., None]
        got[name] = dict(before=sq(e), told_before=(a[..., None] * pick("var")).flatten(1).sum(1), dot=(e * step).flatten(1).sum(1), step2=sq(step), told=(a[..., None] * c.square() / q[..., None]).flatten(1).sum(1), surprise=(r["miss_before"].square() / (a * r["q_before"])).sum(1), miss=sq(m), told_miss=(a * q).sum(1),
                         near=(r["miss1"].square() - (r["miss1"] - s1).square()).mean(-1).sum(1), told_near=(a[..., None] * r["c1"].square() / q[..., None]).mean(-1).sum(1)); g = got[name]; g["fall"] = 2 * g["dot"] - g["step2"]
    size, nets = sq(T), sq(T - d["net"]); print(f"== life {sys.argv[1]} n {sys.argv[2]}, episodes 21 to 40 after n; sums over 17 outputs, means over rows, +- by episode")
    shares = [w["law"][1] if isinstance(w["law"], tuple) else 0. for w in d["laws"] if w["belief"] == "split"]; gain = [a["evidence"] - b["evidence"] for a, b in zip(d["laws"][::2], d["laws"][1::2])]
    print(f"   rough share by output {say(shares)}; nats a row the split gains on raw {say(gain)}")
    def ratio(a, b, side):  # value, and each episode's pull on it
        a, b, who = a[side], b[side], ep[side]; r = a.sum() / b.sum(); return r.item(), torch.stack([(a - r * b)[who == i].sum() for i in who.unique()]) / b.sum()
    se = lambda u: (u.square().sum() * len(u) / (len(u) - 1)).sqrt().item(); pm = lambda p: f"{p[0]:.3g} +- {se(p[1]):.2g}"
    for title, side in (("ALL", one > 0), ("smooth", kind == 0), ("near and other, at .05", kind > 0), ("near", kind == 1), ("other", kind == 2)):
        print(f"   {title} ({side.sum()} rows); true size^2 {size[side].mean():.3g}, a net's error/size {(nets[side].sum() / size[side].sum()).sqrt():.2f}"); mean = lambda q: ratio(q, one, side)
        for name, g in got.items():
            f, w = mean(g["fall"]), g["told"][side].mean().item(); v = f" -> {'PASSES' if f[0] > 2 * se(f[1]) and .5 <= f[0] / w <= 2 else 'fails'}" if name == "split" and title in ("ALL", "smooth") else ""
            print(f"      {name}: slope error^2 before {g['before'][side].mean():.3g} (error/size {(g['before'][side].sum() / size[side].sum()).sqrt():.2f}, met/foretold {(g['before'][side].sum() / g['told_before'][side].sum()):.2f}); fall {pm(f)}, foretold {w:.3g}, met/foretold {f[0] / w:.2f}{v}; scale {pm(ratio(g['dot'], g['step2'], side))}; shared over foretold {pm(ratio(2 * g['dot'], 2 * g['told'], side))}, |step|^2 over foretold {pm(ratio(g['step2'], g['told'], side))}"
                  f" | miss^2 {g['miss'][side].mean():.3g} foretold {g['told_miss'][side].mean():.3g}; nearby fall {pm(mean(g['near']))}, foretold {g['told_near'][side].mean():.3g}", flush=True)
        r, s = got["raw"], got["split"]; paired = lambda q: pm(mean(s[q] - r[q])); (a, u), (b, w) = (ratio(g["dot"], g["step2"], side) for g in (s, r))
        print(f"      split less raw, paired: before {paired('before')}, fall {paired('fall')}, scale {pm((a - b, u - w))}, miss^2 {paired('miss')}, nearby fall {paired('near')}", flush=True)

    for name, g in got.items():
        print(f"   {name}, ALL rows by surprise on the turn before, least to most (surprise a number seen / fall met +- / foretold / scale / slope error^2 before)")
        for part in g["surprise"].argsort().chunk(10): side = torch.zeros(len(ep), dtype=torch.bool); side[part] = True; print(f"      {g['surprise'][side].mean() / 17:.3g} / {pm(ratio(g['fall'], one, side))} / {g['told'][side].mean():.3g} / {pm(ratio(g['dot'], g['step2'], side))} / {g['before'][side].mean():.3g}", flush=True)

if "read" in sys.argv: import torch; dd = torch.double; say = lambda x: " ".join(f"{y:.2g}" for y in x)
else: fit_and_save("check" in sys.argv)
if "check" not in sys.argv: read()

# The raw belief of moves_matern.py has one amplitude for a whole life, so what a place answered never changes how sure it is there. Here the amplitude is unknown and local, and is integrated out.
# For a query: the k earlier rows nearest it in the fitted lengths; S_k = y'K^-1 y over them. Amplitude ~ inverse gamma, prior worth w rows at the life-wide a0. Then the forecast is Student with w + k degrees of
#   freedom, scale^2 = A q, A = (w a0 + S_k) / (w + k), q the raw belief's own variance over the amplitude; an expected square is A (w + k) / (w + k - 2) times what raw has over a0. Slopes likewise.
# Centre, q and the write (gain c / q times the miss) use all n rows and hold no amplitude: they are raw's. So the write's MET fall is raw's too; only what is foretold can change.
#   Every query has its own neighbourhood, so this is a rule for forecasts, each a proper density given earlier rows, and not one joint law of all moves.
# k in 1, 2, 4 .. 512 and w in 2, 4 .. 4096, or raw itself (w infinite), per output, by exact one-step-ahead log density on the lived rows raw's own index is chosen on. Lengths, index, a0, rounding: raw's, unchanged.
# Lives: "fresh" (keep_lives_fresh.py: never read before; the mark is judged here) and "varied" (keep_lives_varied.py: all its episodes after n were read by moves_slope_varied.py; here other rows of them).
# Belief: first n rows. (1) The next 10 episodes written row by row, every 4th scored, given all rows before it. (2, 3) 4,000 rows, 100 through each of the 40 episodes after n, told from the n rows.
# Slope: smooth rows against the derivative (index 1 or under: difference at .05), near and other rows against the difference at .05, as in moves_slope_varied.py.
# Mark, set beforehand, both lives, each part told apart: (1) log density over raw's above nought by 2 se by episode; (2) slope error^2 before the write, met/foretold in [1/2, 2] on smooth, near and other rows
#   and in every tenth of rows by local scale (mean over outputs of log A/a0, earlier rows only); (3) over all rows the write's fall above nought by 2 se and met/foretold in [1/2, 2].
#   moves_local.py fresh|varied LIFE N [read]
import sys
LIVES, life_, n_ = sys.argv[1:4]; FOLDER = "benchmarks/session_theory_v1/belief/update_price/"; KEPT = "/var/tmp/oab/leak/kept_300000.pt"; FILE = f"/var/tmp/oab/leak/local_{LIVES}_{life_}_{n_}.pt"; reading = "read" in sys.argv
sys.argv = [sys.argv[0], life_, n_]; EPISODES, EACH, AFTER, MOST, NEXT = 40, 100, 1, 512, 10; KS = [2 ** i for i in range(10)]; WS = [2. ** i for i in range(1, 13)]
split = open(FOLDER + "moves_slope_split.py").read(); exec(open(FOLDER + "moves_slope_matern.py").read().split("def true_slopes")[1].split("def fit_and_save")[0].join(["def true_slopes", ""]))
exec(split[split.index("class Law"):split.index("def climb_split")] + split[split.index("def rows_at"):split.index("def back(")] + split[split.index("def look("):split.index("def brute(")])

def student(m2, var, dof): return torch.lgamma((dof + 1) / 2) - torch.lgamma(dof / 2) - .5 * (dof * math.pi * var).log() - (dof + 1) / 2 * (m2 / (var * dof)).log1p()
def gauss(m2, var): return -.5 * ((2 * math.pi * var).log() + m2 / var)

def around(seen, t, z, before, v, rho, size=48):
    """S_k, k = 1, 2, 4 .., of each query z over its nearest rows among the first `before` ones: one factor in order of nearness holds every k"""
    out = []; eye = rho * torch.eye(MOST, device=dev, dtype=dd); line = torch.arange(len(seen), device=dev); take = torch.tensor(KS, device=dev) - 1; low = seen.float()
    for i in torch.arange(len(z), device=dev).split(size):
        d = torch.cdist(z[i].float(), low); d.masked_fill_(line[None] >= before[i, None], torch.inf); j = d.topk(MOST, largest=False).indices; p = seen[j]
        L = torch.linalg.cholesky(Law.apply(gap2(p, p), v) + eye); out.append(torch.linalg.solve_triangular(L, t[j][:, :, None], upper=False)[:, :, 0].square().cumsum(1)[:, take])
    return torch.cat(out)

def fit_and_save():
    ROWS = f"/var/tmp/oab/leak/{LIVES}_lives_50000.pt"; head = open(FOLDER + "moves_matern.py").read().split("\nfor k in range(17):")[0]; belief = open(FOLDER + "moves_belief.py").read(); assert belief.count(KEPT) == 1 and head.count('moves_belief.py").read()') == 1
    exec(head.replace('moves_belief.py").read()', f'moves_belief.py").read().replace("{KEPT}", "{ROWS}")'), globals()); globals().update(Plain=Matern, Matern=Law)
    assert turn == n, "rows left out"; D = rows_at(turn + (0 if LIVES == "fresh" else 5)); at, N = D["at"], len(D["at"]); r = rows[: n + NEXT * 1000].to(dev); x_, y_ = (r[:, :23] - mx) / sx, (r[:, 23:40] - r[:, :17] - my) / sy; del r
    J, flips, turns, off = true_slopes(at); J = J * (sx[17:23] / sy[:, None]).cpu(); rough = (J[1] - J[0]).flatten(1).norm(dim=1) / J[0].flatten(1).norm(dim=1); kind = torch.where(flips, 1, torch.where(rough > .1, 2, 0))
    print(f"   rows {at[0]} to {at[-1]}, simulator lands within {off:.2g}; smooth {(kind == 0).double().mean():.2f} near {(kind == 1).double().mean():.2f} other {(kind == 2).double().mean():.2f}", flush=True)
    keep, laws, edges, later = {}, [], [0, half, mid, n, len(x_)], torch.arange(n, len(x_), 4, device=dev); gains, raw_density = torch.zeros(2, len(later), 17, dtype=dd)
    for k in range(17):
        begun, t = time.time(), y_[:, k]; start = torch.full((23,), math.log(5.), device=dev, dtype=dd); raw = lambda w: x[:n] / w[:23].exp(); ways = {1.5: climb(raw, start, t[:n], half, n, 1.5, 200, False)}
        for v in INDEX:
            if v != 1.5: ways[v] = climb(raw, ways[1.5][0], t[:n], half, n, v, 60, False)
        with torch.no_grad():
            tried = {}
            for v in sorted({min(ways, key=lambda v: ways[v][1]), .5, 1.5, 2.5}): R, out, _ = solve(x_[:n] / ways[v][0].exp(), t[:n], v, rounding[k], edges[:4]); e, s = step_ahead(R, out, half, n); tried[v] = (cost(e, s).item(), e.square().mean().item()); del R
            v = min(tried, key=lambda v: tried[v][0]); a0 = tried[v][1]; l = ways[v][0].exp(); seen = x_ / l; torch.cuda.empty_cache(); R, out, jitter = solve(seen, t, v, rounding[k], edges); rho = rounding[k] + jitter
            lived = torch.arange(half, n, device=dev); S = around(seen, t, seen[lived], lived, v, rho); e, s = step_ahead(R, out, half, n); m2 = e.square() * s; base = gauss(m2, a0 * s).mean().item()
            table = torch.stack([torch.stack([student(m2, (w * a0 + S[:, i]) / (w + q) * s, torch.tensor(w + q, device=dev, dtype=dd)).mean() for w in WS]) for i, q in enumerate(KS)]); i, j = divmod(table.argmax().item(), len(WS)); K, w = KS[i], WS[j]; won = table.max().item() - base; local = won > 0
            scale = lambda S: (w * a0 + S[:, i]) / (w + K); dof = torch.tensor(w + K, device=dev, dtype=dd)
            e, s = step_ahead(R, out, n, len(x_)); e, s = e[later - n], s[later - n]; m2 = e.square() * s; raw_density[:, k] = gauss(m2, a0 * s).cpu()
            if local: gains[:, k] = (student(m2, scale(around(seen, t, seen[later], later, v, rho)) * s, dof) - gauss(m2, a0 * s)).cpu()
            A = scale(around(seen, t, D["x0"] / l, torch.full((N,), n, device=dev), v, rho)) if local else torch.full((N,), a0, device=dev, dtype=dd); Rn, front = strips(R, 0, n), out[:n]
            for b in torch.arange(N, device=dev).split(50):
                for q, z in look(Rn, front, seen[:n], l, v, rho, D, b, k).items(): keep.setdefault(q, torch.zeros(N, 17, *z.shape[1:], dtype=dd))[b.cpu(), k] = z.cpu()
            keep.setdefault("A", torch.zeros(N, 17, dtype=dd))[:, k] = A.cpu(); del R, Rn; torch.cuda.empty_cache()
        laws.append(dict(index=v, lengths=l.cpu(), a0=a0, k=K if local else 0, w=w if local else math.inf, won=won, table=table.cpu() - base, jitter=jitter))
        print(f"   output {k}: index {v:g}, a0 {a0:.3g} | nearest {K}, prior worth {w:g} rows, lived evidence over raw {won:+.3f} nats a row (best by k {say((table.max(1).values - base).tolist())}) | next 10 episodes {gains[:, k].mean():+.3f} | local scale/a0, 10, 50, 90%: "
              f"{say((A / a0).quantile(torch.tensor([.1, .5, .9], device=dev, dtype=dd)).tolist())} | jitter {jitter:.0e} | {time.time() - begun:.0f} s, peak {torch.cuda.max_memory_allocated() / 2 ** 30:.1f} GiB", flush=True)
    torch.save(dict(**keep, laws=laws, gains=gains, raw_density=raw_density, later=later.cpu(), J=J, kind=kind, turns=turns, at=at), FILE)

def read():
    d = torch.load(FILE, weights_only=False); L = d["laws"]; col = lambda f: torch.tensor([f(q) for q in L], dtype=dd); a0, dof = col(lambda q: q["a0"]), col(lambda q: q["w"] + q["k"]); fine = (d["kind"] == 0)[:, None, None]; ep = d["at"] // 1000; one = torch.ones(len(ep), dtype=dd)
    pick = lambda s: torch.where(fine, d["fine_" + s], d["wide_" + s]); e, c, var = torch.where(fine, d["J"][0], d["J"][1]) - pick("said"), pick("c"), pick("var"); q, m = d["q"], d["miss"]; step = c / q[..., None] * m[..., None]; sq = lambda z: z.square().flatten(1).sum(1)
    factor = torch.where(dof.isinf(), torch.ones_like(dof), dof / (dof - 2)); amps = dict(raw=a0.expand(len(ep), 17), local=d["A"] * factor); before, fall = sq(e), 2 * (e * step).flatten(1).sum(1) - sq(step); order = (d["A"] / a0).log().mean(1).argsort()
    def ratio(a, b, side):
        a, b, who = a[side], b[side], ep[side]; r = a.sum() / b.sum(); u = torch.stack([(a - r * b)[who == i].sum() for i in who.unique()]) / b.sum(); return r.item(), (u.square().sum() * len(u) / max(len(u) - 1, 1)).sqrt().item()
    pm = lambda p: f"{p[0]:.3g} +- {p[1]:.2g}"; kinds = {"all": one > 0, "smooth": d["kind"] == 0, "near": d["kind"] == 1, "other": d["kind"] == 2}; print(f"== {LIVES} life {life_} n {n_}; nearest rows by output {[q['k'] for q in L]}, prior worth {[q['w'] for q in L]}")
    g = d["gains"].sum(1).view(NEXT, -1).mean(1); mean, se = g.mean().item(), (g.std() / NEXT ** .5).item(); print(f"   (1) next 10 episodes, nats a row over raw, 17 outputs summed: {mean:.3g} +- {se:.2g} -> {'PASSES' if mean > 2 * se else 'fails'}; by episode {say(g.tolist())}; by output {say(d['gains'].mean(0).tolist())}; on the lived rows it was chosen on {sum(max(q['won'], 0) for q in L):.3g}")
    for name, a in amps.items():
        told, move = (a[..., None] * var).flatten(1).sum(1), (a * q).sum(1); line = []; good = True
        for title, side in kinds.items(): r = ratio(before, told, side); good &= title == "all" or .5 <= r[0] <= 2; line.append(f"{title} ({side.sum()}) met {before[side].mean():.3g} foretold {told[side].mean():.3g} = {pm(r)}")
        tenths = [(before[p].sum() / told[p].sum()).item() for p in order.chunk(10)]; good &= all(.5 <= r <= 2 for r in tenths)
        print(f"   (2) {name}: slope error^2 before, met/foretold: {'; '.join(line)}; tenths by local scale, least first {say(tenths)} -> {'PASSES' if good else 'fails'}")
        print(f"       {name}: miss^2 of the move, met/foretold: " + "; ".join(f"{t} {pm(ratio(sq(m), move, s))}" for t, s in kinds.items()) + f"; tenths {say([(sq(m)[p].sum() / move[p].sum()).item() for p in order.chunk(10)])}")
        gain = (a[..., None] * c.square() / q[..., None]).flatten(1).sum(1)
        for title, side in kinds.items():
            f, r = ratio(fall, one, side), ratio(fall, gain, side); print(f"   (3) {name}, {title}: fall {pm(f)}, foretold {gain[side].mean():.3g}, met/foretold {pm(r)}" + (f" -> {'PASSES' if f[0] > 2 * f[1] and .5 <= r[0] <= 2 else 'fails'}" if title == "all" else ""))
    print(f"   share of each tenth by local scale that is near / other: {say([(d['kind'][p] == 1).double().mean().item() for p in order.chunk(10)])} / {say([(d['kind'][p] == 2).double().mean().item() for p in order.chunk(10)])}; slope error^2 met by tenth {say([before[p].mean().item() for p in order.chunk(10)])}", flush=True)

if reading: import torch, math; dd = torch.double; say = lambda x: " ".join(f"{y:.2g}" for y in x)
else: fit_and_save()
read()

# Is the true miss^2 a POWER of the unsure part, with no noise number? Exact belief and 1,024 net of moves_rich.py; one step, lived rows only, nothing rolled out.
# The body has no noise. In noise-free kriging a prior rougher or smoother than the truth leaves miss^2 ~ unsure^p, p set by the two roughnesses.
# Rows, by whole episodes of 1,000: first 4/5 of n fit; the earlier half of the last fifth stops the net and picks v; the last episodes of its later half (3 at 30,000; 6 at 100,000) fit c and p; the 6 after n test.
# So the net and v rest on half the held-out rows moves_rich.py used, and numbers can differ a little from its.
# v per output: picked by log score; 1e-6; and the least that still factorises with every unsure part above nought ("zero").
# (a) picked v + unsure. (b) c unsure^p, no noise. (b') c (unsure^p + r), r >= 0. (c) one spread per output. c, r per output, ONE p per case; all by likelihood on the calibration episodes.
# Set beforehand. (a) is dropped late in life if log(foretold, most over least unsure tenth) is under half of met's in both lives at 100,000.
# (b) is judged at v "zero", the noise-free belief; at the other v it is printed only. It passes if in all four cases, positions and velocities alike, every tenth's met/foretold is in [1/2, 2]
# and its score beats (a) and the better (c) of picked v and "zero". p by single episode shows how far p moves by chance.
# (b) is a diagnostic only: variances under a fitted power stop adding up over writes, so it can't be a consistent belief.
# (d) c (q - v |A k|^2), A = (K + v)^-1, q the unsure part: the variance of the actual miss of the same ridge answer when the rows carry NO noise (k** - 2 k'Ak + k'A K A k). It keeps the bias the ridge
#     causes and drops the noise imagined in the labels. c per output, no noise number, power 1. Judged at the picked v by (b)'s pass mark; the other v are printed only. Set beforehand.
# Rows are sorted by q (not q + v, nor by d's own scale) in every table.
# Outside / among past rows: a test row is outside if its nearest row of the belief (23 inputs, each in units of its spread) is farther than 95 percent of the belief's rows are from their own nearest. q/k** is printed too.
#   moves_power.py LIFE N        fit, save rows to /var/tmp/oab/leak/power_LIFE_N.pt, read them
#   moves_power.py LIFE N read   read the saved rows again
import sys
sys.argv = [sys.argv[0], *sys.argv[1:3], "exact", *sys.argv[3:]]
exec(open("benchmarks/session_theory_v1/belief/update_price/moves_rich.py").read().split("\nfor n in ns:")[0])
n = ns[0]; FILE = f"/var/tmp/oab/leak/power_{life}_{n}.pt"; LEVELS = ("picked", "1e-6", "zero"); LADDER = [10.0 ** x for x in range(-12, -6)]

class Belief2(Exact):
    def tell2(self, seen):  # miss, q, |A k|^2, k**
        cross, own, label = seen; half = torch.linalg.solve_triangular(self.L, cross, upper=False); q = own - half.square().sum(0)
        return label - (half.T @ self.z)[:, 0], q.clamp(min=0), torch.linalg.solve_triangular(self.L.T, half, upper=True).square().sum(0), own
def nearest(x, z, itself=False):
    near = lambda d: d.kthvalue(2 if itself else 1, 1).values
    return torch.cat([near(torch.cdist(a, z)) for a in x.split(2000)])

def fit_and_save():
    held = max(1000, n // 5 // 1000 * 1000); cutat, mid = n - held, n - held // 2000 * 1000; cal = range(max(mid, n - 6000), n)
    mx, sx, my, sy = X[:cutat].mean(0), X[:cutat].std(0), Y[:cutat].mean(0), Y[:cutat].std(0); norm = lambda a, b: ((X[a:b] - mx) / sx, (Y[a:b] - my) / sy)
    fit, hold, then = norm(0, cutat), norm(cutat, mid), norm(cal.start, n + 6000); p, stop = train(*fit, *hold, WIDTH); hold = [z[:: -(-len(z) // 4000)] for z in hold]
    pick = torch.linspace(0, cutat - 1, min(MOST, cutat), device=dev).long(); fit = [z[pick] for z in fit]; kinds, off = contacts(cal.start, n + 6000)
    print(f"life {life} n {n}: rows in the belief {len(pick)}, net stopped {stop}, calibration rows {len(cal)}, test 6000, simulator lands within {off:.2g}", flush=True)
    blank = lambda: torch.zeros(3, len(then[0]), 17, dtype=dd); miss, know, lean, prior, vs, at = blank(), blank(), blank(), blank()[0], torch.zeros(3, 17, dtype=dd), 0
    far, usual = nearest(then[0], fit[0]).cpu(), nearest(fit[0], fit[0], True).cpu()
    def tell(b, x, y): m, u = zip(*[b.tell(b.look(x[i], y[i])) for i in pieces(len(x))]); return torch.cat(m), torch.cat(u)
    for k in range(17):
        b, found = Belief2(p, *fit, k), {}
        def attempt(j):
            if not b.solve(VS[j]): return -1e9
            m, u = tell(b, *hold); found[j] = score(m, u + VS[j]).mean().item(); return found[j]
        first = attempt(5)
        for step in (-1, 1):  # as in moves_rich.py
            top, worse, j = first, 0, 5 + step
            while 0 <= j < len(VS) and worse < 2:
                now = attempt(j); worse = 0 if now > top else worse + 1; top = max(top, now); j += step
                if now == -1e9: break
        def keep(i, v):
            m, u, a, own = map(torch.cat, zip(*[b.tell2(b.look(then[0][j], then[1][j])) for j in pieces(len(then[0]))]))
            miss[i, :, k], know[i, :, k], lean[i, :, k], prior[:, k], vs[i, k] = m.cpu(), u.cpu(), a.cpu(), own.cpu(), v; return u.min() > 0
        v = VS[max(found, key=found.get)]; assert b.solve(v); keep(0, v); assert b.solve(1e-6); keep(1, 1e-6)
        while not (b.solve(LADDER[at]) and keep(2, LADDER[at])): at += 1
        print(f"   output {k}: v {vs[0, k]:.0e} / 1e-6 / {vs[2, k]:.0e}; met on test {' / '.join(f'{z:.3g}' for z in miss[:, len(cal):, k].square().mean(1))}; unsure {' / '.join(f'{z:.3g}' for z in know[:, len(cal):, k].mean(1))}", flush=True)
        del b; torch.cuda.empty_cache()
    row = torch.arange(cal.start, n + 6000)
    torch.save(dict(miss2=miss.square(), unsure=know, lean2=lean, prior=prior, far=far, usual=usual, noise=vs, levels=LEVELS, contact=kinds.cpu(), episode=row // 1000, row=row, test=row >= n, life=life, n=n), FILE)

PS, RS = torch.arange(0, 4.01, .02, dtype=dd), torch.cat([torch.zeros(1), 10 ** torch.arange(-4, 4.01, .1)]).double()
def power(m, u, noise=False):  # rows x 17 -> p shared, c and r per output; exact in c, by grid in p and r
    unit = u.median(0).values; w, best = u / unit, None
    for q in PS:
        f = w ** q; r = (RS if noise else RS[:1])[:, None]; s = f[:, None] + r[None]  # rows, r, outputs
        c = (m[:, None] / s).mean(0); cost, i = (c.log() + s.log().mean(0)).min(0)
        if best is None or cost.sum() < best[0]: best = (cost.sum().item(), q.item(), c.gather(0, i[None])[0], r[i, 0])
    _, q, c, r = best; return q, (lambda z: c * ((z / unit) ** q + r)), c * r

def read():
    d = torch.load(FILE, weights_only=False); test = d["test"]; kinds, ep = d["contact"][test], d["episode"][~test]; S = lambda m, s: -.5 * ((2 * math.pi * s).log() + m / s)
    print(f"== life {d['life']} n {d['n']}; changing contact {(kinds == 2).double().mean():.2f} of test turns")
    M, U = d["miss2"], d["unsure"]; flat = [M[i][~test].mean(0).expand(6000, 17) for i in range(3)]; told = {("a", 0): U[0][test] + d["noise"][0]}
    for i, name in enumerate(LEVELS):
        m, u = M[i][~test], U[i][~test].clamp(min=1e-14); q, f, _ = power(m, u); q2, f2, add = power(m, u, True); t = U[i][test].clamp(min=1e-14); told["b", i], told["b'", i], told["c", i] = f(t), f2(t), flat[i]
        single = [power(m[ep == e], u[ep == e])[0] for e in ep.unique()]; group = [power(m[:, g], u[:, g])[0] for g in GROUPS.values()]
        after = [power(M[i][test][:, g], t[:, g])[0] for g in (slice(None), *GROUPS.values())]
        print(f"   v {name}: p {q:.2f} (positions, velocities alone {say(group)}; by single episode {say(single)}; on the test rows, not used, {say(after)}); with noise allowed p {q2:.2f}, noise {(add.sum() / f2(t).mean(0).sum()):.2f} of foretold")
    real = [U[i] - d["noise"][i] * d["lean2"][i] for i in range(3)]; out = d["far"] > d["usual"].quantile(.95); part_q = (U[0] / d["prior"])[test]
    for i, name in enumerate(LEVELS):
        w = real[i].clamp(min=1e-14); c = (M[i] / w)[~test].mean(0); told["d", i] = c * w[test]
        print(f"   (d) v {name}: imagined-noise part {((U[i] - real[i])[test].mean() / U[i][test].mean()):.2f} of q; at or under nought {(real[i] <= 0).double().mean():.1e}; c by output {say(c.tolist())}")
    print(f"   q/k** on test at picked v: median {part_q.median():.1e}, 95% {part_q.flatten().kthvalue(int(.95 * part_q.numel())).values:.1e}, most {part_q.max():.1e}; share over 1/2 {(part_q > .5).double().mean():.4f} | outside by distance: test {out[test].double().mean():.3f}, calibration {out[~test].double().mean():.3f}")
    for name, side in (("among", ~out), ("outside", out)):
        a, b = side & ~test, side & test
        if min(a.sum(), b.sum()) < 200: print(f"   {name}: too few rows ({a.sum()}, {b.sum()})"); continue
        print(f"   {name}: p on calibration / test rows " + "; ".join(f"v {LEVELS[i]} {power(M[i][a], U[i][a].clamp(min=1e-14))[0]:.2f} / {power(M[i][b], U[i][b].clamp(min=1e-14))[0]:.2f}" for i in range(3)))
        for g, at in GROUPS.items():
            for key in (("a", 0), ("d", 0), ("b", 2)):
                m, s, q = (z[:, at] for z in (M[key[1]][b], told[key][side[test]], U[key[1]][b])); order = q.argsort(0); cut = lambda z: torch.stack([c.sum() for c in z.gather(0, order).chunk(10)])
                print(f"      {name} {g} ({key[0]}) v {LEVELS[key[1]]}: score {S(m, s).mean():.3f} met {m.mean():.3g} foretold {s.mean():.3g} tenths {say((cut(m) / cut(s)).tolist())}")
    for g, at in GROUPS.items():
        for (rule, i), s in told.items():
            m, s = M[i][test][:, at], s[:, at]; order = (U[i][test][:, at]).argsort(0); cut = lambda z: torch.stack([c.sum() for c in z.gather(0, order).chunk(10)])
            a, b = cut(s), cut(m); spread = lambda z: (z[-1] / z[0]).log().item(); ratio = b / a; con = lambda z: (z[kinds == 2].mean() / z[kinds == 0].mean()).item(); part = lambda j: (m[kinds == j].mean() / s[kinds == j].mean()).item()
            print(f"   {g} ({rule}) v {LEVELS[i]}: score {S(m, s).mean():.3f} | met {m.mean():.3g} foretold {s.mean():.3g} | tenths {say(ratio.tolist())} {'all within' if ((ratio >= .5) & (ratio <= 2)).all() else 'NOT all within'} 1/2..2 | log spread foretold {spread(a):.2f} met {spread(b):.2f} | changing/free foretold {con(s):.2f} met {con(m):.2f}; met/foretold free {part(0):.2f} changing {part(2):.2f}", flush=True)

if "read" not in sys.argv: fit_and_save()
read()

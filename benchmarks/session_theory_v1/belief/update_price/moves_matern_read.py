# A second reading of moves_matern.py's "raw, lived" from its saved forecasts (CPU, no fit). The original mark, split by the contact seen on landing, stands as set beforehand.
# That split looks at the landing, so even a perfect belief fails it somewhat. Here the split is by what is known before landing.
# Q, q: variance of a test row from the held rows alone, and with the test rows lived before it. y - m_frozen, e = y - m_lived. w = 1 - q/Q, u = m_lived - m_frozen.
# Near repeats (within 1e-5 spreads of any earlier row, as left out of training) are read apart. Standard errors over the 6 episodes.
# tilt: slope of the lived evidence on adding B exp(-distance) at B = 0, a mere rescaling removed. Outputs of index 1/2 are an identity control, kept out of the pool.
# Six episodes: estimate and spread, no test level. A positive score says squared misses are larger than told where rows are close; it can't tell a rough field from a smooth map with jumps.
#   moves_matern_read.py LIFE N
import sys, math, torch
life, n = sys.argv[1:3]; d = torch.load(f"/var/tmp/oab/leak/matern_{life}_{n}.pt", weights_only=False); B = d["beliefs"]; GROUPS = dict(both=slice(0, 17), positions=slice(0, 8), velocities=slice(8, 17)); ep = torch.arange(6000) // 1000
say = lambda x: " ".join(f"{y:.2g}" for y in x)
def ratios(m, s, by, parts=10):  # rows ordered within each output, sums over outputs, as in moves_matern.py
    o = by.argsort(0); cut = lambda z: torch.stack([c.sum() for c in z.gather(0, o).chunk(parts)]); return (cut(m) / cut(s)).tolist()
mark = lambda r: "within" if min(r) >= .5 and max(r) <= 2 else "NOT within"
def cluster(x, e=ep):  # rows (any columns) -> total, standard error by episode, t
    t = torch.stack([x[e == i].sum() for i in range(6)]); s = (t - t.mean()).square().sum().mul(6 / 5).sqrt(); return t.sum().item(), s.item(), (t.sum() / s).item(), t.tolist()
fresh = d["any"] > 1e-5; far = d["held"]; e0, Q, e, q = B["raw, held"]["miss"], B["raw, held"]["var"], B["raw, lived"]["miss"], B["raw, lived"]["var"]; left = (q / Q).clamp(max=1); w, u = 1 - left, e0 - e
print(f"life {life} n {n}: near repeats {int((~fresh).sum())} of 6000 test rows; q/Q quantiles 5 25 50 75 95: {say(left.flatten()[::7].quantile(torch.tensor([.05, .25, .5, .75, .95], dtype=torch.double)).tolist())}; nearest held row, spreads: {say(far.quantile(torch.tensor([.05, .25, .5, .75, .95], dtype=torch.double)).tolist())}")
for name, side in (("all rows", torch.ones(6000, dtype=torch.bool)), ("without near repeats", fresh)):
    for g, at in GROUPS.items():
        for way, m, s in (("lived", e, q), ("held", e0, Q)):
            m2, s2, l = m[side][:, at].square(), s[side][:, at], left[side][:, at]; r = [ratios(m2, s2, by) for by in (s2, far[side][:, None].expand_as(m2), l)]
            print(f"   {name}, {way}, {g}: met/foretold {m2.sum() / s2.sum():.2f}; tenths by variance {say(r[0])} {mark(r[0])}; by distance to nearest held row, near first {say(r[1])} {mark(r[1])}; by q/Q, most taught first {say(r[2])} {mark(r[2])}")
for g, at in GROUPS.items():
    E, S, W, U = e[fresh][:, at], q[fresh][:, at], w[fresh][:, at], u[fresh][:, at]; c = ep[fresh]; a = cluster(W * (E.square() / S - 1), c); b = cluster(W * U * E, c); full = (W * U * U).sum().item()
    print(f"   write, {g}: sum w (e^2/q - 1) = {a[0]:.0f} +- {a[1]:.0f} (t {a[2]:.1f}), per unit of w {a[0] / W.sum():.2f}, by episode {say(a[3])}; sum w u e = {b[0]:.3g} +- {b[1]:.2g} (t {b[2]:.1f}), as a share of sum w u^2 {b[0] / full:.3f} +- {b[1] / full:.3f}, by episode {say(b[3])}")
if (~fresh).any():
    z = e[~fresh].square() / q[~fresh]; floor = torch.tensor(d["rounding"], dtype=torch.double) * torch.tensor(d["tilt"]["amplitude"], dtype=torch.double)
    print(f"   near repeats, lived: met {e[~fresh].square().mean():.2g} foretold {q[~fresh].mean():.2g}, median e^2/q {z.median():.2g}, 95% {z.flatten().kthvalue(int(.95 * z.numel())).values:.2g}, most {z.max():.2g}; rounding is over half of q in {(floor / q[~fresh] > .5).double().mean():.2f} of them")
print(f"   fresh rows: rounding is over a tenth of q in {((torch.tensor(d['rounding'], dtype=torch.double) * torch.tensor(d['tilt']['amplitude'], dtype=torch.double)) / q[fresh] > .1).double().mean():.1e} of them")
t = {k: v[fresh] if torch.is_tensor(v) and len(v) == 6000 else v for k, v in d["tilt"].items()}; c = ep[fresh]; use, own = [k for k in range(17) if t["index"][k] != .5], [k for k in range(17) if t["index"][k] == .5]
def tests(k):  # rows' terms and null variances
    a, m, z = t["wide"][:, k], t["lean"][:, k], t["z"][:, k]; earlier = torch.cat([a[:1], a.cumsum(0)[:-1] / torch.arange(1, len(a))]); f, p = a - a.mean(), a - earlier; g = z.square() - 1
    return dict(score=(.5 * f * g + m * z, .5 * f.square() + m.square()), variance=(.5 * p * g, .5 * p.square()), mean=(m * z, m.square()))
print(f"   outputs whose index is 1/2 (exp(-distance) IS their belief; sums should be rounding): " + ("; ".join(f"{k}: spread of wide about its mean {t['wide'][:, k].std():.1e}, size of lean {t['lean'][:, k].abs().max():.1e}, score {tests(k)['score'][0].sum():.1e}" for k in own) or "none"))
for name, what in (("score", "score, scale removed over the same rows (descriptive)"), ("variance", "variance only, scale removed by earlier rows only"), ("mean", "mean only")):
    line, total = [], 0
    for k in use:
        a, v = tests(k)[name]; V = v.sum(); r = cluster(a / V, c); line.append(f"{k}: {r[0]:.2g} +- {r[1]:.1g} ({a.sum() / V.sqrt():.1f})"); total = total + a / V.sqrt()
    r = cluster(total / len(use), c); print(f"   tilt, {what}: one-step guess of B/A by output, +- over episodes (null spreads): " + "; ".join(line) + f" | mean over {len(use)} outputs {r[0]:.1f} +- {r[1]:.1f} null spreads, by episode {say(r[3])}")
print(f"   nats a row the score promises at best, one step: {say([max(0, tests(k)['score'][0].sum().item()) ** 2 / (2 * tests(k)['score'][1].sum().item()) / len(c) for k in use])}")
order = lambda z, k: (z[:, k]).argsort()
print("   by how rough-exposed a row is (wide, tenths, least first), mean of xi^2, those outputs pooled: " + say(torch.stack([torch.stack([t["z"][o, k].square().mean() for o in t["wide"][:, k].argsort().chunk(10)]) for k in use]).mean(0).tolist()))

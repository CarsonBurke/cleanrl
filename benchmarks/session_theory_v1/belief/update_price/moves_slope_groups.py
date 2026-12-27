# Where does the step of moves_slope_matern.py / moves_slope_split.py overshoot? Exploratory, no mark; read from their saved rows, nothing refitted.
# One item is a (row, output). Groups: by z^2 = miss^2 / foretold of the written row (edges for display only); by the told variance of the slope, tenths; by act.
# shared = 2 e . step, step2 = |step|^2, told = foretold fall: a right Gaussian belief has shared = 2 told, step2 = told, scale = shared / (2 step2) = 1 in every group. +- by episode.
#   moves_slope_groups.py LIFE N split|matern
import sys, torch
life, n, which = sys.argv[1:4]; d = torch.load(f"/var/tmp/oab/leak/slope_{which}_{life}_{n}.pt", weights_only=False); ep = d["at"] // 1000; fine = (d["kind"] == 0)[:, None, None]
if which == "matern": beliefs = dict(raw=d); T = d["J_own"]; read = lambda r, s: r["fine_" + s]
else: beliefs = {q: d[q] for q in ("raw", "split")}; T = torch.where(fine, d["J"][0], d["J"][1]); read = lambda r, s: torch.where(fine, r["fine_" + s], r["wide_" + s])
def ratio(a, b, side):
    a, b, who = a[side], b[side], ep.view(-1, *[1] * (side.dim() - 1)).expand(side.shape)[side]; r = a.sum() / b.sum(); u = torch.stack([(a - r * b)[who == i].sum() for i in who.unique()]) / b.sum(); return f"{r:.2f} +- {(u.square().sum() * len(u) / max(len(u) - 1, 1)).sqrt():.2f}"
for name, r in beliefs.items():
    a, q, m = r["size"].expand(len(ep), 17), r["q"], r["miss"]; e, c = T - read(r, "said"), read(r, "c"); step = c / q[..., None] * m[..., None]
    shared, step2, told, var = 2 * e * step, step.square(), a[..., None] * c.square() / q[..., None], a[..., None] * read(r, "var"); S, P, W, V, before = (z.sum(-1) for z in (shared, step2, told, var, e.square())); z2 = m.square() / (a * q); every = torch.ones_like(z2, dtype=torch.bool)
    print(f"== {which} file, {name}, life {life} n {n}, ALL rows, {z2.numel()} items; scale over all {ratio(S / 2, P, every)}; totals a row: shared {S.sum(1).mean():.3g}, step2 {P.sum(1).mean():.3g}, told {W.sum(1).mean():.3g}")
    line = lambda side: f"{side.sum():6d} items | shared {S[side].sum() / len(ep):.3g}, step2 {P[side].sum() / len(ep):.3g}, told {W[side].sum() / len(ep):.3g} (a row) | scale {ratio(S / 2, P, side)} | step2/told {ratio(P, W, side)}, shared/(2 told) {ratio(S / 2, W, side)}"
    edges = [0, .1, .5, 1, 2, 4, 9, 25, float("inf")]
    for lo, hi in zip(edges, edges[1:]): side = (z2 >= lo) & (z2 < hi); print(f"   z^2 {lo:g} to {hi:g}: " + (line(side) if side.sum() > 1 else "none"))
    for i, part in enumerate(V.flatten().argsort().chunk(10)): side = torch.zeros(V.numel(), dtype=torch.bool); side[part] = True; side = side.view(V.shape); print(f"   told slope variance, tenth {i + 1} (mean {V[side].mean():.2g}, met error^2 {before[side].mean():.2g}): " + line(side))
    for j in range(6): S, P, W = shared[..., j], step2[..., j], told[..., j]; print(f"   act {j} (told variance a row {var[..., j].sum(1).mean():.2g}, met error^2 {e[..., j].square().sum(1).mean():.2g}): " + line(every))

"""One look that may end in following any goal. index(z) = the largest level m such that, for some b >= 1,
    (pay while practising z for b episodes) + E max((n - b) m, max over goals x of F_x) >= n m,
n episodes left; F_x = what following x to the end of the life then pays, by the belief after b rows at z and from the state that z leaves. Take the first step for the largest index, decide again every episode.
  exact   the true law of what the b rows show, all steps of the episode included
  gauss   the vector of all F_x after the look taken as normal, with its true mean and covariance. If the rows show one number that is one normal Z and an upper envelope of lines.
Goals x and z: in `practice` the actions; else the best behaviours of the single worlds and, new here, "go to state g and stay" for every state g. Without these no goal is a look at a clue.

CRITERIA AND FORECASTS, written before the first run (2026-12-25). Worlds, draws 6 and 7, and pass lines as in level_index.py.
`runs1` of blocks.py allows more (a free episode, or repeating with best stopping, then settling) and takes the best value, so this rule should score about as much where that is one look:
  exact   climb 90, clues_far 20, luck 93, practice 96, practice_linked 75, practice_probe 97; wrong priors: climb 65, practice 65, overcount 90. So it fails clues_far and practice_linked, two of the
          main six: both need two different looks.
  gauss   climb 85, clues_far 10, luck 58, practice 84, linked 62, probe 80.
  10 skills with probes, one good and independent: 99 or more in both forms; tests_skipped 99 or more; shop 1 lost; map with 10 and 40 skills 99 or more, gauss too.
  finds worlds: above the 16 / 37 / 41 / 39 of the index without the others, near 25 / 40 / 45 / 50, so not clearly above the finds rule. Changes of plan: mostly real news.
A change of plan (another state to build or another want to live by, while building) is put down to
  clock   it happens with the memory of the episode before too: time and position alone, b grid included
  tie     else, if the old plan's index is within 0.1% of the new one's
  news    else

usage: look_index.py toys DRAW [members] | skills | finds | finds_b | finds_draws"""
import itertools, json, math, sys, time
from pathlib import Path
import torch
import agents, toys
import level_index as old
from solver import unique, dev, D
ARMS = ("exact", "gauss")
_z = {}


def normals(C, R=1024):
    """[C, R] fixed normal numbers in pairs z, -z; for one column evenly spread quantiles."""
    if (C, R) not in _z:
        u = (torch.arange(R // 2, dtype=D)[:, None] + .5) / R if C == 1 else torch.quasirandom.SobolEngine(C, scramble=True, seed=1).draw(R // 2, dtype=D).clamp(1e-9, 1 - 1e-9); z = torch.special.ndtri(u).T; _z[C, R] = torch.cat([z, -z], 1).to(dev)
    return _z[C, R]


def level(pay, rest, n, mass, top):
    """pay, rest [...]; mass, top [..., cells]: chance of each outcome, and chance times the most that following some goal then pays."""
    lo, hi = torch.full_like(pay, -100.), torch.full_like(pay, 100.)
    for _ in range(55): m = (lo + hi) / 2; ok = pay + torch.maximum(rest[..., None] * m[..., None] * mass, top).sum(-1) >= n * m; lo, hi = torch.where(ok, m, lo), torch.where(ok, hi, m)
    return (lo + hi) / 2


def outcomes(mass, G, arm, R=1024):
    """From G [..., cells, x] = chance of the cell times F_x in it, to (mass, top) for `level`."""
    if arm == "exact": return mass, G.amax(-1)
    mean = G.sum(-2); dev_ = (G - mass[..., None] * mean[..., None, :]) / mass.clamp_min(1e-300).sqrt()[..., None] * (mass > 1e-12)[..., None]; top = (mean[..., None, :] + torch.einsum("...cx,cr->...rx", dev_, normals(G.shape[-2], R))).amax(-1) / R; return torch.full_like(top, 1 / R), top


def behaviours(w):
    """Best behaviours of the single worlds and "go to g and stay": policies [K, H, S], pay J [I, K], and which worlds one episode of each cannot tell apart [I, K]."""
    c = agents.facts(w)
    if "all" in c: return c["all"]
    P, R = torch.einsum("i,isat->sat", w.w, w.P), torch.einsum("i,isa->sa", w.w, w.R); goal = torch.eye(w.S, device=dev, dtype=D)[:, :, None] + 1e-3 * R; pi = c["pi"]
    if w.I != 4: pi = torch.cat([pi, agents.best_response(w, P.expand(w.S, -1, -1, -1), goal)])
    K = len(pi); i, k = torch.arange(w.I, device=dev)[:, None], torch.arange(K, device=dev)[None]
    if w.I == 4: J, sig = c["J"], None; _, keep, _ = unique(((J.T * 1e8).round().long() * w.code[:w.I]).sum(1))
    else:  # no chance within a world: one life per world and behaviour
        assert (w.P.amax(-1) > 1 - 1e-12).all(); s = torch.zeros(w.I, K, dtype=torch.long, device=dev); J = torch.zeros(w.I, K, device=dev, dtype=D); h = torch.zeros(w.I, K, dtype=torch.long, device=dev)
        for t in range(w.H): a = pi[k, t, s]; r = w.R[i, s, a]; s = w.P[i, s, a].argmax(-1); J += r; h = h * 1000003 + (r * 1e6).round().long() * 131 + s
        sig = torch.stack([torch.unique(x, return_inverse=True)[1] for x in h.T], 1); _, keep, _ = unique(((torch.cat([(J * 1e8).round().long(), sig]).T) * torch.cat([w.code[:w.I], w.code[:w.I] * 7 + 4])).sum(1))
    c["all"] = (pi[keep], J[:, keep], None if sig is None else sig[:, keep]); return c["all"]


def looks(w, q, s, n, arm):
    """Index and pay of the next episode for every goal [B, K]."""
    B = len(q)
    if hasattr(w, "top"):
        T = min(8, n); nxt = w.P[0].argmax(-1); A = torch.arange(w.A, device=dev); z = s[:, None].expand(-1, w.A); F = toys_course(w); same = torch.ones(w.I, w.I, B, w.A, dtype=torch.bool, device=dev); paid = 0; best = []
        for b in range(1, T + 1):
            r = w.R[:, z, A]; paid = paid + torch.einsum("bi,iba->ba", q, r); now = paid if b == 1 else now; same = same & ((r[:, None] - r[None]).abs() < 1e-9); z = nxt[z, A]
            cell = torch.nn.functional.one_hot(same.to(torch.int8).argmax(1), w.I).to(D); G = torch.einsum("bi,ibac,ibax->bacx", q, cell, F[n - b][:, z]); mass = torch.einsum("bi,ibac->bac", q, cell); best.append(level(paid, torch.full_like(paid, n - b), n, *outcomes(mass, G, arm)))
        return torch.stack(best).amax(0), now
    pi, J, sig = behaviours(w); mu = q @ J; K = J.shape[1]; out = []
    for k in range(K):
        if w.I == 4:
            good = J[:, k] / 5 + .5; b_ = range(1, n + 1); best = []
            if J[:, k].max() - J[:, k].min() < 1e-9: b_ = (1,)
            for b in b_:
                x = torch.arange(b + 1, device=dev, dtype=D)[:, None]; lik = torch.exp(math.lgamma(b + 1) - torch.lgamma(x + 1) - torch.lgamma(b - x + 1)) * good ** x * (1 - good) ** (b - x) if len(b_) > 1 else torch.ones(1, w.I, device=dev, dtype=D); G = torch.einsum("bi,ci,ix->bcx", q, lik, J) * (n - b); best.append(level(b * mu[:, k], torch.full_like(mu[:, k], n - b), n, *outcomes(q @ lik.T, G, arm)))
            out.append(torch.stack(best).amax(0)); continue
        C = int(sig[:, k].max()) + 1; mass = torch.zeros(B, C, device=dev, dtype=D).index_add_(1, sig[:, k], q); parts = []
        for rows in torch.arange(B, device=dev).split(256):
            G = torch.zeros(len(rows), C, K, device=dev, dtype=D).index_add_(1, sig[:, k], q[rows][:, :, None] * J[None] * (n - 1)); parts.append(level(mu[rows, k], torch.full_like(mu[rows, k], n - 1), n, *outcomes(mass[rows], G, arm, 512)))
        out.append(torch.cat(parts))
    return torch.stack(out, 1), mu


def toys_course(w):
    from rules import course
    return course(w, 1.0, w.N)


def rule(arm):
    def act(o):
        w = o.w
        if o.h == 0: _, one, inv = unique(w.key(o.q, o.s)); o.mem["do"] = old.pick(*looks(w, o.q[one], o.s[one], o.left, arm))[inv]
        return o.mem["do"] if hasattr(w, "top") else behaviours(w)[0][o.mem["do"], o.h, o.s]
    return act


def on_toys(draw, members):
    import rules
    path = Path(__file__).with_name("shape_scores") / f"look_{draw}.json"; t0 = time.time()
    for m in members:
        worlds, belief = toys.build(m, draw); reps = 64 if m == "luck_overcount" else {4: 512, 16: 64, 64: 16, 256: 4}[worlds[0].I]; rows = {}
        for k, w in enumerate(worlds):
            seed = 1 + 1000 * k; lived = toys.live(w, rules.RULES["perfect"], "exact", seed, reps); value = toys.solve(w, w.w[None], torch.zeros(1, dtype=torch.long, device=dev))[0].item(); know = w.N * (w.w @ (w.top if hasattr(w, "top") else agents.facts(w)["J"].diagonal())).item()
            for a in ARMS: rows.setdefault(a, []).append((lived - toys.live(w, rule(a), belief, seed, reps), value, know))
            w.cache.clear(); torch.cuda.empty_cache()
        out = json.loads(path.read_text()) if path.exists() else {}
        for a, y in rows.items(): l, b, know = torch.tensor(y).T; out[f"{m},{a}"] = dict(score=100 * (1 - l.sum() / b.sum()).item(), loss=l.tolist(), best=b.tolist(), ratio=(1 + l / (know - b)).tolist())
        path.write_text(json.dumps(out)); print(m + ": " + "  ".join(f"{a} {out[f'{m},{a}']['score']:.0f} [" + " ".join(f"{100 * (1 - u / v):.0f}" for u, v in zip(out[f'{m},{a}']['loss'], out[f'{m},{a}']['best'])) + "]" for a in ARMS) + f"  {time.time() - t0:.0f}s", flush=True)


# Looks in the bit worlds of level_index: for each goal and b, (episodes b, coefficients of the pay meanwhile on one bit, its constant, which bit is seen: -1 none, -2 all, state after, first action);
# follow(c, left): F_x = const + coefficient * bit x.
def skills_looks(x, c):
    K, out = x.K, []; k = torch.arange(K, device=dev); need = x.M - c
    for i in range(K):
        one = torch.zeros_like(c); one[:, i] = 1; z = torch.zeros(len(c), device=dev, dtype=D); ready = need[:, i] <= 0
        out.append((z + 1, ready.to(D), z, i, torch.where(ready, i, -1), c + one, i)); b = need[:, i].clamp_min(0) + 1; out.append((b.to(D), z + 1, z, i, torch.full_like(b, i), c + one * b[:, None], i))
        if x.probes: out.append((z + 1, z + .1, z, i, torch.full_like(b, i), c, K + i))
    if x.map: out.append((z + 1, z, z, 0, torch.full_like(b, -2), c, 2 * K))
    return out
def skills_follow(x, c, left): build = (left[:, None] - (x.M - c).clamp_min(0)).clamp_min(0); return torch.cat([build, .1 * left[:, None].expand_as(build)] if x.probes else [build], 1), 0., torch.arange(x.K, device=dev).repeat(2 if x.probes else 1)
def prepare_looks(x, c):
    v = c[:, 0]; z = torch.zeros(len(c), device=dev, dtype=D); works = lambda v: torch.where(v >= x.n, 1., torch.where(v >= 1, x.trace, 0.)).to(D); need = (x.n - v).clamp_min(0); first = (1 - v).clamp_min(0); none = torch.full_like(v, -1); see = torch.zeros_like(v); x.next = torch.where(v >= 1, 1, 0)
    return [(z + 1, torch.where(need > 0, 0., 1.).to(D), z, 0, torch.where(need > 0, none, see), c + (need > 0).long()[:, None], 0), (need + 1. + z, z + 1, z, 0, see, c + need[:, None], 0), (z + 1, works(v), z, 0, torch.where(v >= 1, see, none), c, 1), (first + 1. + z, works(v + first), z, 0, see, c + first[:, None], 2), (z + 1, z, z + x.s, 0, none, c, 3)]
def prepare_follow(x, c, left): v = c[:, 0]; works = torch.where(v >= x.n, 1., torch.where(v >= 1, x.trace, 0.)); z = torch.zeros_like(left); return torch.stack([(left - (x.n - v).clamp_min(0)).clamp_min(0), works * left, z], 1), torch.stack([z, z, x.s * left], 1), torch.zeros(3, dtype=torch.long, device=dev)
def shop_looks(x, c): z = torch.zeros(len(c), device=dev, dtype=D); see = lambda i: torch.full((len(c),), i, device=dev); return [(z + 1, z + 1, z - 1, i, see(i), c, i) for i in range(3)] + [(z + 1, z, z - 1, 0, see(-1), c, 3), (z + 1, z, torch.where(c[:, 0] > 0, 0., -x.c).to(D), 0, see(-1), c + 1, 4)]
def shop_follow(x, c, left): l = left[:, None]; z = torch.zeros_like(l); return torch.cat([l, l, l, z, z], 1), torch.cat([-l, -l, -l, -l, torch.where(c > 0, 0., -x.c) * (l > 0)], 1), torch.tensor([0, 1, 2, 0, 0], device=dev)
KIND = {"Skills": (skills_looks, skills_follow), "Prepare": (prepare_looks, prepare_follow), "Shop": (shop_looks, shop_follow)}


def play(x, arm):
    I = len(x.w); q = x.w.expand(I, -1).clone(); c = x.fresh(I); total = torch.zeros(I, device=dev, dtype=D); give, follow = KIND[type(x).__name__]; g = torch.Generator(dev).manual_seed(0); code = torch.randint(-2 ** 40, 2 ** 40, (I + c.shape[1],), generator=g, device=dev) * 2 + 1
    for t in range(x.N):
        n = x.N - t; _, one, inv = unique((torch.cat([(q * 1e8 + .3183).round().long(), c], 1) * code).sum(1)); Q, C = q[one], c[one]; ix, now, first = [], [], []
        for b, coef, const, bit, see, after, a in give(x, C):
            ok = b <= n; left = (n - b).clamp_min(0); p = Q @ x.bits; paid = coef * p[:, bit] + const; F, F0, on = follow(x, after, left)
            if (see == -2).all(): mass = Q; G = Q[..., None] * (F[:, None] * x.bits[:, on][None] + (F0[:, None] if torch.is_tensor(F0) else F0))
            else:
                k = see.clamp_min(0); w1 = Q * x.bits[:, k].T; w1 = torch.where((see >= 0)[:, None], w1, 0 * w1); w = torch.stack([Q - w1, w1], 1); mass = w.sum(-1); G = (w @ x.bits)[..., on] * F[:, None] + (mass[..., None] * F0[:, None] if torch.is_tensor(F0) else 0)
            if arm == "gauss" and G.shape[1] == 2:  # one number seen: one normal
                mean = G.sum(1); sd = ((G[:, 1] * mass[:, :1] - G[:, 0] * mass[:, 1:]) / (mass[:, :1] * mass[:, 1:]).clamp_min(1e-300).sqrt()) * (mass.amin(1) > 1e-12)[:, None]; top = (mean[:, None] + sd[:, None] * normals(1)[0][None, :, None]).amax(-1) / 1024; m_ = torch.full_like(top, 1 / 1024)
            else: m_, top = outcomes(mass, G, arm)
            ix.append(torch.where(ok, level(paid, left, n, m_, top), -1e18)); now.append(torch.where(b > 1, 0., paid)); first.append(a)
        a = torch.tensor(first, device=dev)[old.pick(torch.stack(ix, 1), torch.stack(now, 1))][inv]; pay, see, c = x.step(c, a); total += pay
        if see.any(): q = q * ((x.bits[:, None] - x.bits[None]).abs() * see[:, None] < .5).all(-1); q = q / q.sum(1, keepdim=True)
    return (total @ x.w).item(), total.min().item()


def on_skills():
    K, M, N, p = 10, 100, 1000, .1; every = torch.tensor(list(itertools.product((0, 1), repeat=K)), device=dev, dtype=D); chance = (p ** every * (1 - p) ** (1 - every)).prod(1); one = lambda k: (torch.eye(k, device=dev, dtype=D), torch.full((k,), 1 / k, device=dev, dtype=D))
    show = lambda name, x, best: print(f"{name}: best {best:.2f} | " + "  ".join("{} {:.2f} ({:.1f}%, worst {:.1f})".format(a, *(lambda g: (g[0], 100 * g[0] / abs(best), g[1]))(play(x, a))) for a in ARMS), flush=True)
    show("shop, N = 100, c = 60 (pay = -loss)", old.Shop(100, 60.), -1.)
    for n, m, s, e in ((80, 20, .15, .1), (100, 900, .5, .1)): T = n + m; show(f"tests_skipped, prepare {n}, use {m}, earn {s}, trace {e}", old.Prepare(n, m, s, e), max(T * s, .5 * (e + T - 1 - n) + .5 * (T - 2) * s, .5 * m + .5 * (m - 1) * s))
    show("10 skills, one good, probes", old.Skills(*one(K), M, N), 894.69)
    for k in (10, 40): show(f"{k} skills, one good, a map and no probes", old.Skills(*one(k), M, N, False, True), N - M - 1)
    show("10 skills, each good with chance .1, probes", old.Skills(every, chance, M, N), sum(p * (1 - p) ** (i - 1) * (.1 + N - M - i) for i in range(1, K + 1)))


def on_finds(lives=(10, 20, 40, 80), every_b=False, R=128):
    import numpy as np
    src = (Path(__file__).resolve().parents[1] / "bamdp_reference_v1/finds.py").read_text().split("\ntable(")[0]; ref = {}; exec(src, ref); V, E = ref["V"], torch.float32; Z = normals(6, R).to(E); GRID = list(range(81)) if every_b else [0, 1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 80]
    def feat(c, a, L): o = torch.nn.functional.one_hot(a, 2).to(D); return torch.cat([o, (o[..., None, :] * (c / L)[..., None]).flatten(-2)], -1)
    def rows(p, c, L):
        """Sum of the features met when building from p to c, first want 0, then want 1."""
        d = c - p; d0, d1 = d[..., 0], d[..., 1]; return torch.stack([d0, d1, (d0 * p[..., 0] + d0 * (d0 - 1) / 2) / L, d1 * c[..., 0] / L, d0 * p[..., 1] / L, (d1 * p[..., 1] + d1 * (d1 - 1) / 2) / L], -1)
    def plans(P, S, saved, C, n, L):
        """Index of every look (state to build, want to live by, episodes of it), and how it starts."""
        X = len(C); ok = (saved[None] <= C[:, None]).all(-1); far = torch.where(ok, (C[:, None] - saved).sum(-1), 1e9); need, src_ = far.min(1); z = saved[src_]; d = C - z; J = int(need.max()); j = torch.arange(J, device=dev, dtype=D)[None]; e = (j >= d[:, :1]).long(); at = torch.stack([z[:, :1] + torch.minimum(j, d[:, :1]), z[:, 1:] + (j - d[:, :1]).clamp_min(0)], -1); f_ = feat(at, e, L) * (j < need[:, None])[..., None]; Q = P.expand(X, 6, 6)
        for k in range(J): f = f_[:, k]; g = torch.einsum("bij,bj->bi", Q, f); Q = Q - g[:, :, None] * g[:, None] / (V + (f * g).sum(1))[:, None, None]
        own = rows(z, C, L); live = torch.stack([feat(C, torch.full((X,), a, device=dev), L) for a in (0, 1)], 1)  # [X, 2, 6]
        # after look y: x is built from the nearest of the saved selves and those on the way to y
        i = torch.minimum(d[:, None, 0], C[None, :, 0] - z[:, None, 0]); j2 = torch.where(i >= d[:, None, 0], torch.minimum(d[:, None, 1], C[None, :, 1] - z[:, None, 1]), 0.); way = torch.stack([z[:, None, 0] + i, z[:, None, 1] + j2], -1); fits = (z[:, None] <= C[None]).all(-1); wd = torch.where(fits, (C[None] - way).sum(-1), 1e9); use = wd < need[None]; start = torch.where(use[..., None], way, z[None]); nd = torch.minimum(wd, need[None]); base = rows(start, C[None], L)  # [y, x, 6]
        looks_, ix, pay = [], [], []
        for a in (0, 1):
            for k in [x for x in GRID if x <= n]:
                if k == 0 and a == 1: continue
                f = live[:, a]; g = torch.einsum("bij,bj->bi", Q, f); u = (f * g).sum(1); QQ = Q - (g[:, :, None] * g[:, None]) * (k / (V + k * u))[:, None, None]; b = need + k; ok = (b >= 1) & (b <= n); y = ok.nonzero()[:, 0]
                if not len(y): continue
                ev, U = torch.linalg.eigh(P - QQ[y]); root = U * ev.clamp_min(0).sqrt()[:, None]; th = (S[None, :, None] + root @ Z.to(D)).to(E); left = (n - b)[y]; paid = own[y] @ S + k * (f[y] @ S); top = []
                for part in torch.arange(len(y), device=dev).split(64):
                    yy = y[part]; stay = (left[part][:, None] - nd[yy]); can = stay >= 0; g_ = (base[yy][:, :, None] + stay[..., None, None].clamp_min(0) * live[None]).to(E); val = torch.einsum("yxai,yir->yxar", g_, th[part]); top.append(torch.where(can[:, :, None, None], val, -1e9).amax((1, 2)).to(D) / R)
                top = torch.cat(top); lev = level(paid, left, n, torch.full_like(top, 1 / R), top); ix.append(lev); pay.append(torch.where(need[y] > 0, own[y] @ S * 0, mu_ := f[y] @ S)); looks_.append(torch.stack([y.to(D), torch.full_like(left, a if k else -1), torch.full_like(left, k)], 1))
        ix, pay, L_ = torch.cat(ix), torch.cat(pay), torch.cat(looks_); w = torch.where(ix >= ix.max() - 1e-7, pay - 1e-6 * need[L_[:, 0].long()], -1e18).argmax().item(); y = int(L_[w, 0]); return ix, L_, w, (int(need[y]), z[y], int(e[y, 0]) if J and need[y] > 0 else int(L_[w, 1]))
    def life(N, i):
        rng = np.random.default_rng([1, i, N, N // 2]); G = ref["world"](i); th = old_t(np.concatenate([np.zeros(2), G.ravel()])); L, M = N, N // 2; C = old_t([(x, y) for x in range(M + 1) for y in range(M + 1 - x)]); P, S, saved, real = torch.eye(6, device=dev, dtype=D), torch.zeros(6, device=dev, dtype=D), torch.zeros(1, 2, device=dev, dtype=D), 0.; prev = None; why = dict(clock=0, tie=0, news=0); built = 0
        for t in range(N):
            ix, L_, w, (need, z, e) = plans(P, S, saved, C, N - t, L); plan = tuple(L_[w, :2].tolist())
            if prev and prev[3] and plan != prev[2]:
                _, L2, w2, _ = plans(prev[0], prev[1], saved, C, N - t, L); same = ix[(L_[:, 0] == prev[2][0]) & (L_[:, 1] == prev[2][1])]
                why["clock" if tuple(L2[w2, :2].tolist()) == plan or tuple(L2[w2, :2].tolist()) != prev[2] else "tie" if len(same) and same.max() >= ix.max() - 1e-3 * ix.max().abs() else "news"] += 1
            f = feat(z, torch.tensor(e, device=dev), L); prev = (P, S, plan, need > 1)
            if need: new = z.clone(); new[e] += 1; saved = torch.cat([saved, new[None]]); built += 1
            true = (f @ th).item(); real += true; y = true + ref["NOISE"] * rng.normal(); g = P @ f; v = V + f @ g; S = S + g / v * (y - f @ S); P = P - torch.outer(g, g) / v
        return real, built, why
    old_t = lambda x: torch.as_tensor(x, device=dev, dtype=D)
    for N in lives:
        rs = [ref["life"](N, 0, N // 2, ref["world"](i), "weighed", i) for i in range(6)]; best = np.mean([x["best"] for x in rs]); got = [life(N, i) for i in range(6)]; tot = {k: sum(x[2][k] for x in got) for k in ("clock", "tie", "news")}
        print(f"finds N={N}: share of the best improving plan: finds rule {100 * np.mean([x['real'] for x in rs]) / best:.0f}  this rule {100 * np.mean([x[0] for x in got]) / best:.0f} [" + " ".join(f"{100 * x[0] / best:.0f}" for x in got) + f"], building episodes {np.mean([x[1] for x in got]):.1f}, changes of plan while building, 6 lives: {tot}", flush=True)


if __name__ == "__main__":
    from rules import NEW
    if sys.argv[1] == "toys": on_toys(int(sys.argv[2]), sys.argv[3].split(",") if len(sys.argv) > 3 else NEW)
    elif sys.argv[1] == "skills": on_skills()
    elif sys.argv[1] == "finds_b": on_finds((20, 40), True)  # every b instead of a grid
    elif sys.argv[1] == "finds_draws": on_finds((20, 40), False, 512)  # four times the normal numbers
    else: on_finds()

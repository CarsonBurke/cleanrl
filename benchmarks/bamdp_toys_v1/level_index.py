"""The index of a goal: the largest level m such that, for some b >= 1, (pay while practising z for b episodes) + (n - b) E max(m, pay of z after b) >= n m,
with n episodes left. Follow the goal of largest index, decide again every episode; ties go to the goal that pays more now. b = 0 would let every level through,
and b = 1 already gives a known saved self its own pay, so b starts at 1.

A goal is one behaviour with the course that practising it takes. Four versions of the value of a goal:
  gauss   as defined: b fixed beforehand, the pay after b Gaussian. In worlds with finitely many hypotheses its mean and variance are those of the belief (moment match).
  fixed   the same with the true law of the pay after b. gauss against fixed is the cost of the moment match.
  look    not asked for, a repair with the same closed form: pay for b + E max((n - b) m, all that z will still pay if its course is followed to the end). It credits a look that comes
          before the skill pays; where the pay does not change with practice it equals gauss.
  stop    best stopping on everything the course shows, exact. stop against fixed is the cost of the fixed b.

CRITERIA AND FORECASTS, written before the first run (2026-12-25)
 1. toys, draws 6 and 7 together, pass 80 right belief, 60 wrong belief. Goals: the best behaviours of the single worlds; in `practice` the actions. Forecast gauss / fixed / look / stop:
      climb 80 all; clues_far under 40 all (no goal is a look at a clue); luck 90 / 93 / 90 / 97; practice 50 / 55 / 90 / 97 (a fixed b has to pay for the whole course of a bad skill);
      practice_linked 35 / 40 / 65 / 70 (the drill pays nothing itself); practice_probe 55 / 60 / 80 / 85; climb_wrong 55 all; practice_wrong 35 / 40 / 65 / 70; luck_overcount 85 or more.
      So no version passes everything; the defined one fails `practice` too.
 2. 10 skills, 100 episodes to build one, 1000 of life, a probe of one episode pays a tenth. Goals: build i, probe i, probe i then build it. Pass: at least 850 with one good skill, and 95% of
    the best with independent ones (chance .1 each). Forecast with one good: gauss and fixed about 450, no better than BamdpFinds, since the probe's own pay is worth little and a fixed b
    builds whatever the probe says; look and stop 893 to 895. Independent: gauss and fixed under 65% of the best, look and stop 99%.
    tests_skipped, chance 1/2 (prepare 80, use 20, earn .15, trace .1; and 100, 900, .5, .1): pass 90% of the best. Forecast: passed by all; gauss and fixed lose the test's value.
    shop of fallback_fails, N = 100, c = 60: every version loses 1, the optimum.
    finds.py worlds, N = 10 to 80: share of the best improving plan (the finds rule: 26 to 55%). Pass: above the finds rule at every N. Forecast 45 to 75%, look within 5 points of gauss.
 3. one behaviour pays nothing and shows which one skill is good (`map`), no probes. Forecast: never taken; 45 to 50% of the best with 10 skills, 12 to 13% with 40, and as low as one likes with more.

usage: level_index.py toys DRAW [members] | skills | finds"""
import itertools, json, math, sys, time
from pathlib import Path
import torch
import agents, toys
from solver import unique, dev, D
ARMS = ("gauss", "fixed", "look", "stop")


def emax(m, mu, s):
    """E max(m, X), X normal."""
    s = s.clamp_min(1e-12); x = (mu - m) / s; return m + s * (x * torch.special.ndtr(x) + torch.exp(-x * x / 2) / math.sqrt(2 * math.pi))


def level(gain, lo, hi):
    """Largest m with gain(m) >= 0, for a gain that falls with m; lo and hi are tensors."""
    for _ in range(45): m = (lo + hi) / 2; ok = gain(m) >= 0; lo, hi = torch.where(ok, m, lo), torch.where(ok, hi, m)
    return (lo + hi) / 2


def two(p, r, n, arm):
    """Index of goals whose course depends on one hidden bit. p [...]: chance it is good; r [..., T, 2]: pay in episode j of the course if bad, if good; constant from T - 2 on."""
    T = min(r.shape[-2] - 1, n); known = ((r[..., 0] - r[..., 1]).abs() > 1e-12) & (p > 1e-12)[..., None] & (p < 1 - 1e-12)[..., None]; w = torch.stack([1 - p, p], -1)
    seen = known.cumsum(-1) > 0; b = torch.arange(1, T + 1, device=dev); rest = (n - b).to(D); S = r.cumsum(-2); paid, after, told = S[..., b - 1, :], r[..., b, :], seen[..., b - 1]  # after b episodes
    mean = lambda x: (x * w[..., None, :]).sum(-1); dev_ = lambda x: told * (p * (1 - p)).clamp_min(0).sqrt()[..., None] * (x[..., 1] - x[..., 0]).abs(); C = mean(paid)
    lo, hi = r.amin((-1, -2)) - 1e-9, r.amax((-1, -2)) + 1e-9
    if arm == "gauss": mu, s = mean(after), dev_(after); f = lambda m: (C + rest * emax(m[..., None], mu, s)).amax(-1) - n * m
    elif arm == "look":
        end = r.shape[-2] - 1; whole = S[..., n - 1, :] if n - 1 <= end else S[..., end, :] + (n - 1 - end) * r[..., end, :]; left = whole[..., None, :] - paid; mu, s = mean(left), dev_(left); f = lambda m: (C + emax(rest * m[..., None], mu, s)).amax(-1) - n * m
    else:
        def f(m):
            m_ = m[..., None]; each = rest[:, None] * torch.maximum(m_[..., None], after); blind = C + rest * torch.maximum(m_, mean(after))
            if arm == "fixed": return (C + torch.where(told, mean(each), rest * torch.maximum(m_, mean(after)))).amax(-1) - n * m
            best = torch.where(told[..., None], paid + each, -1e18).amax(-2); return torch.maximum(torch.where(told, -1e18, blind).amax(-1), torch.where(told.any(-1), (best * w).sum(-1), -1e18)) - n * m
    return level(f, lo, hi), mean(r)[..., 0]


def once(q, J, n, arm):
    """Index of behaviours that show their exact pay J [world, behaviour] the first time and never change."""
    mu = q @ J; lo, hi = J.amin(0).expand_as(mu) - 1e-9, J.amax(0).expand_as(mu) + 1e-9; s = (q @ J ** 2 - mu ** 2).clamp_min(0).sqrt()
    return level(lambda m: mu + (n - 1) * (emax(m, mu, s) if arm in ("gauss", "look") else torch.einsum("bi,bik->bk", q, torch.maximum(m[:, None], J))) - n * m, lo, hi), mu


def coin(q, J, n, arm):
    """`luck`: an episode pays 2.5 or -2.5; the chance is one of two numbers. A behaviour with one possible J is known."""
    out = []; mu = q @ J
    for k in range(J.shape[1]):
        bad, good = J[:, k].min(), J[:, k].max()
        if good - bad < 1e-9: out.append(mu[:, k]); continue
        p = q @ (J[:, k] > bad + 1e-9).to(D); b = torch.arange(1, n + 1, device=dev, dtype=D); rest = n - b; C = p * (1 - p) * (good - bad) ** 2; v = p * (6.25 - good ** 2) + (1 - p) * (6.25 - bad ** 2); u = mu[:, k]
        lo, hi = torch.full_like(u, bad.item() - 1e-9), torch.full_like(u, good.item() + 1e-9)
        if arm in ("gauss", "look"): s = (C[:, None] ** 2 / (C[:, None] + v[:, None] / b).clamp_min(1e-300)).sqrt(); f = lambda m: (b * u[:, None] + rest * emax(m[:, None], u[:, None], s)).amax(1) - n * m
        else:
            j = torch.arange(n + 1, device=dev, dtype=D); x = j[None]; t = j[:, None]; choose = torch.lgamma(t + 1) - torch.lgamma(x + 1) - torch.lgamma((t - x).clamp_min(0) + 1); law = [torch.where(x <= t, torch.exp(choose + x * math.log(z / 5 + .5) + (t - x) * math.log(.5 - z / 5)), 0.) for z in (bad.item(), good.item())]
            mass = (1 - p)[:, None, None] * law[0] + p[:, None, None] * law[1]; post = p[:, None, None] * law[1] / mass.clamp_min(1e-300); X = bad + (good - bad) * post  # [belief, tries, successes]
            def f(m):
                m_ = m[:, None, None]
                if arm == "fixed": return (b * u[:, None] + rest * (mass * torch.maximum(m_, X))[:, 1:].sum(2)).amax(1) - n * m
                V = torch.zeros(len(u), n + 1, device=dev, dtype=D)  # after n tries nothing is left
                for t in reversed(range(n)):
                    x = X[:, t, :t + 1]; win = x / 5 + .5; go = x + win * V[:, 1:t + 2] + (1 - win) * V[:, :t + 1]; V = go if t == 0 else torch.maximum(go, (n - t) * torch.maximum(m[:, None], x))
                return V[:, 0] - n * m
        out.append(level(f, lo, hi))
    return torch.stack(out, 1), mu


def pick(ix, now): return torch.where(ix >= ix.amax(-1, keepdim=True) - 1e-7, now, -1e18).argmax(-1)


def rule(arm):
    def act(o):
        w, n = o.w, o.left
        if o.h == 0:
            _, one, inv = unique(w.key(o.q, o.s)); q, s = o.q[one], o.s[one]
            if hasattr(w, "top"):
                T = 8; nxt = w.P[0].argmax(-1); r, z = [], s[:, None].expand(-1, w.A)
                for _ in range(T): r.append(w.R[:, z, torch.arange(w.A, device=dev)]); z = nxt[z, torch.arange(w.A, device=dev)]
                r = torch.stack(r, -1); hi = r[..., -1].argmax(0); lo = r[..., -1].argmin(0); take = lambda i: r.gather(0, i[None, ..., None].expand(1, -1, -1, T))[0]; H_, L_ = take(hi), take(lo)
                good = ((r - H_).abs() < 1e-9).all(-1); bad = ((r - L_).abs() < 1e-9).all(-1); odd = ~(good | bad).all(0); p = torch.einsum("bi,iba->ba", q, good.to(D)); mean = torch.einsum("bi,ibat->bat", q, r)
                assert not odd[:, w.info["order"].index(0)].any(); H_, L_ = [torch.where(odd[..., None], mean, x) for x in (H_, L_)]; ix, now = two(p, torch.stack([L_, H_], -1), n, arm); o.mem["do"] = pick(ix, now)[inv]
            else:
                c = agents.facts(w)
                if "goals" not in c: _, keep, _ = unique(((c["J"].T * 1e8).round().long() * w.code[:w.I]).sum(1)); c["goals"] = keep
                k = c["goals"]; J = c["J"][:, k]; ix, now = (coin if w.I == 4 else once)(q, J, n, arm); o.mem["do"] = k[pick(ix, now)][inv]
        return o.mem["do"] if hasattr(w, "top") else agents.facts(w)["pi"][o.mem["do"], o.h, o.s]
    return act


def on_toys(draw, members):
    import rules
    path = Path(__file__).with_name("shape_scores") / f"index_{draw}.json"; t0 = time.time()
    for m in members:
        worlds, belief = toys.build(m, draw); reps = 64 if m == "luck_overcount" else {4: 512, 16: 64, 64: 16, 256: 4}[worlds[0].I]; rows = {}
        for k, w in enumerate(worlds):
            seed = 1 + 1000 * k; lived = toys.live(w, rules.RULES["perfect"], "exact", seed, reps); value = toys.solve(w, w.w[None], torch.zeros(1, dtype=torch.long, device=dev))[0].item(); know = w.N * (w.w @ (w.top if hasattr(w, "top") else agents.facts(w)["J"].diagonal())).item()
            for a in ARMS: rows.setdefault(a, []).append((lived - toys.live(w, rule(a), belief, seed, reps), value, know))
            w.cache.clear(); torch.cuda.empty_cache()
        out = json.loads(path.read_text()) if path.exists() else {}
        for a, y in rows.items(): l, b, know = torch.tensor(y).T; out[f"{m},{a}"] = dict(score=100 * (1 - l.sum() / b.sum()).item(), loss=l.tolist(), best=b.tolist(), ratio=(1 + l / (know - b)).tolist())
        path.write_text(json.dumps(out)); print(m + ": " + "  ".join(f"{a} {out[f'{m},{a}']['score']:.0f}" for a in ARMS) + f"  {time.time() - t0:.0f}s", flush=True)


class Skills:
    """K skills, M episodes to build one, then it pays 1 if it is good. probes: an episode pays a tenth of that. map: an episode that pays 0 and shows which are good."""
    def __init__(self, bits, w, M, N, probes=True, map=False): self.bits, self.w, self.M, self.N, self.probes, self.map = bits, w, M, N, probes, map; self.K = bits.shape[1]; self.T = M + 4
    def fresh(self, B): return torch.zeros(B, self.K, dtype=torch.long, device=dev)
    def goals(self, c):
        B, K, j = len(c), self.K, torch.arange(self.T, device=dev); build = (j >= (self.M - c)[..., None]).to(D); r, bit, act = [build], [torch.arange(K, device=dev)], [torch.arange(K, device=dev)]
        if self.probes:
            probe = torch.full_like(build, .1); r += [probe, torch.cat([probe[..., :1], build[..., :-1]], -1)]; bit += bit * 2; act += [act[0] + K] * 2
        r = torch.cat(r, 1); r = torch.stack([torch.zeros_like(r), r], -1); bit, act = torch.cat(bit), torch.cat(act)
        if self.map: r = torch.cat([r, torch.zeros_like(r[:, :1])], 1); bit = torch.cat([bit, bit[:1]]); act = torch.cat([act, act.new_tensor([2 * K])])
        return r, bit, act
    def step(self, c, a):
        row = torch.arange(len(c), device=dev); k = a % self.K; good = self.bits[row, k]; build = a < self.K; ready = c[row, k] >= self.M; c = c.clone(); c[row[build], k[build]] += 1
        pay = torch.where(build, ready * good, torch.where(a < 2 * self.K, .1 * good, 0.)); see = torch.zeros_like(self.bits); see[row, k] = ((build & ready) | ((a >= self.K) & (a < 2 * self.K))).to(D); see[a == 2 * self.K] = 1; return pay, see, c


class Prepare:
    """The two worlds of tests_skipped: prepare n times, then using it pays 1 if it works; after one preparation it pays a trace if it works. Earning pays s."""
    def __init__(self, n, m, s, trace): self.n, self.N, self.s, self.trace, self.T = n, n + m, s, trace, n + 5; self.bits = torch.tensor([[0.], [1.]], device=dev, dtype=D); self.w = torch.tensor([.5, .5], device=dev, dtype=D)
    def fresh(self, B): return torch.zeros(B, 1, dtype=torch.long, device=dev)
    def goals(self, c):
        j = torch.arange(self.T, device=dev); left = (self.n - c).clamp_min(0); works = lambda x: torch.where(x >= self.n, 1., torch.where(x >= 1, self.trace, 0.)).to(D)
        whole = torch.where(j >= left, 1., 0.).to(D); use = works(c).expand(-1, self.T); first = (1 - c).clamp_min(0)  # first: preparations before the trace can be seen
        test = torch.where(j < first, 0., torch.where(j == first, works(torch.maximum(c, torch.ones_like(c))), torch.where(j - 1 >= left, 1., 0.))).to(D); z = torch.zeros_like(whole)
        good = torch.stack([whole, use, test, z + self.s], 1); bad = torch.stack([z, z, z, z + self.s], 1); self.next = torch.where(c >= 1, 1, 0)[:, 0]
        return torch.stack([bad, good], -1), torch.zeros(4, dtype=torch.long, device=dev), torch.tensor([0, 1, 2, 3], device=dev)
    def step(self, c, a):
        x = c[:, 0]; a = torch.where(a == 2, self.next, torch.where((a == 0) & (x >= self.n), 1, a)); g = self.bits[:, 0]; pay = torch.where(a == 1, g * torch.where(x >= self.n, 1., torch.where(x >= 1, self.trace, 0.)), torch.where(a == 3, self.s, 0.)); see = ((a == 1) & (x >= 1)).to(D)[:, None]
        return pay, see, c + (a == 0).long()[:, None]


class Shop:
    """fallback_fails: three cheap skills of which one loses nothing and the others 1; a safe one that loses 1; a dear one that loses c once."""
    def __init__(self, N, c): self.N, self.c, self.T = N, c, 4; self.bits = torch.eye(3, device=dev, dtype=D); self.w = torch.full((3,), 1 / 3, device=dev, dtype=D)
    def fresh(self, B): return torch.zeros(B, 1, dtype=torch.long, device=dev)
    def goals(self, c):
        B = len(c); r = torch.zeros(B, 5, self.T, 2, device=dev, dtype=D); r[:, :3, :, 0] = -1; r[:, 3] = -1; r[:, 4, 0] = torch.where(c > 0, 0., -self.c).to(D); return r, torch.tensor([0, 1, 2, 0, 0], device=dev), torch.arange(5, device=dev)
    def step(self, c, a):
        row = torch.arange(3, device=dev); see = torch.zeros_like(self.bits); cheap = a < 3; see[row[cheap], a[cheap]] = 1; pay = torch.where(cheap, self.bits[row, a.clamp_max(2)] - 1, torch.where(a == 3, -1., torch.where(c[:, 0] > 0, 0., -self.c))); return pay, see, c + (a == 4).long()[:, None]


def play(x, arm):
    """Mean pay of a life, worst pay, over all hypotheses."""
    I = len(x.w); q = x.w.expand(I, -1).clone(); c = x.fresh(I); total = torch.zeros(I, device=dev, dtype=D); used = {}
    for t in range(x.N):
        r, bit, act = x.goals(c); ix, now = two((q @ x.bits)[:, bit], r, x.N - t, arm); a = act[pick(ix, now)]; pay, see, c = x.step(c, a); total += pay
        if see.any(): q = q * ((x.bits[:, None] - x.bits[None]).abs() * see[:, None] < .5).all(-1); q = q / q.sum(1, keepdim=True)
    return (total @ x.w).item(), total.min().item()


def finds_rule(bits, w, M, N, v=.01):
    """finds_exact on the skills with probes, as in the independent check: features e_i and e_i / 10, one width, a new choice after one unit of log det."""
    import numpy as np
    K = bits.shape[1]; F = np.vstack([np.eye(K), np.eye(K) / 10]); B0 = np.r_[np.full(K, M), np.ones(K, int)]; got = np.zeros(len(w))
    for h, th in enumerate(bits.cpu().numpy()):
        P, S, t, built = np.eye(K), np.zeros(K), 0, set()
        while t < N:
            q = np.minimum(1, F @ S + np.sqrt(np.einsum("ij,jk,ik->i", F, P, F))); b = np.array([0 if x in built else B0[x] for x in range(2 * K)]); val = q * np.maximum(N - t - b, 0); x = int(np.flatnonzero(val >= val.max() - 1e-9)[0]); t += b[x]; built.add(x); d = 0
            while t < N and d < 1: f = F[x]; g = P @ f; s = v + f @ g; d += math.log(s / v); y = f @ th; got[h] += y; S = S + g / s * (y - f @ S); P = P - np.outer(g, g) / s; t += 1
    return float(got @ w.cpu().numpy())


def on_skills():
    K, M, N, p = 10, 100, 1000, .1; every = torch.tensor(list(itertools.product((0, 1), repeat=K)), device=dev, dtype=D); chance = (p ** every * (1 - p) ** (1 - every)).prod(1); one = lambda k: (torch.eye(k, device=dev, dtype=D), torch.full((k,), 1 / k, device=dev, dtype=D))
    show = lambda name, x, best, extra="": print(f"{name}: best {best:.2f}{extra} | " + "  ".join("{} {:.2f} ({:.0f}%, worst {:.1f})".format(a, *(lambda g: (g[0], 100 * g[0] / best if best > 0 else 0, g[1]))(play(x, a))) for a in ARMS), flush=True)
    show("shop, N = 100, c = 60 (pay = -loss)", Shop(100, 60.), -1.)
    for n, m, s, e in ((80, 20, .15, .1), (100, 900, .5, .1)):
        T = n + m; show(f"tests_skipped, prepare {n}, use {m}, earn {s}, trace {e}", Prepare(n, m, s, e), max(T * s, .5 * (e + T - 1 - n) + .5 * (T - 2) * s, .5 * m + .5 * (m - 1) * s))
    turn = sum((min(i, K - 1) * .1 * (i <= K - 1) / min(i, K - 1) if i < K else 0) + N - M - min(i, K - 1) for i in range(1, K + 1)) / K
    show("10 skills, one good, probes", Skills(*one(K), M, N), turn, f", probe all then build {N - M - K}, finds rule {finds_rule(*one(K), M, N):.0f}")
    show("10 skills, each good with chance .1, probes", Skills(every, chance, M, N), sum(p * (1 - p) ** (i - 1) * (.1 + N - M - i) for i in range(1, K + 1)), f", probe all then build {(1 - .9 ** K) * (N - M - K):.0f}, finds rule {finds_rule(every, chance, M, N):.0f}")
    for k in (10, 40): show(f"{k} skills, one good, a map and no probes", Skills(*one(k), M, N, False, True), N - M - 1)


def on_finds():
    import numpy as np
    src = (Path(__file__).parents[1] / "bamdp_reference_v1/finds.py").read_text().split("\ntable(")[0]; old = {}; exec(src, old); V = old["V"]; tt = lambda x: torch.as_tensor(x, device=dev, dtype=D)
    def feat(c, a, L): return torch.cat([torch.nn.functional.one_hot(a, 2).to(D), (torch.nn.functional.one_hot(a, 2).to(D)[..., None, :] * (c / L).clamp(max=1)[..., None]).flatten(-2)], -1)  # as in finds.py: want, then share of each practice by want
    def life(N, i, arm):
        rng = np.random.default_rng([1, i, N, N // 2]); G = old["world"](i); th = tt(np.concatenate([np.zeros(2), G.ravel()])); L, M = N, N // 2; C = tt([(x, y) for x in range(M + 1) for y in range(M + 1 - x)]); P, S, saved, real = torch.eye(6, device=dev, dtype=D), torch.zeros(6, device=dev, dtype=D), torch.zeros(1, 2, device=dev, dtype=D), 0.
        for t in range(N):
            n = N - t; ok = (saved[None] <= C[:, None]).all(-1); left = torch.where(ok, (C[:, None] - saved).sum(-1), 1e9); src_ = left.argmin(1); need = left.gather(1, src_[:, None])[:, 0].long(); ok = need < n; c, z, need = C[ok], saved[src_[ok]], need[ok]; d = (c - z)
            J = int(need.max()); j = torch.arange(J, device=dev, dtype=D)[None]; e = (j >= d[:, :1]).long(); at = torch.stack([z[:, :1] + torch.minimum(j, d[:, :1]), z[:, 1:] + (j - d[:, :1]).clamp_min(0)], -1); on = (j < need[:, None]); rows = feat(at, e, L) * on[..., None]  # wants in the order 0, 1, as in finds.py
            Q = P.expand(len(c), 6, 6); Qs = [Q]
            for k in range(J): f = rows[:, k]; g = torch.einsum("bij,bj->bi", Q, f); Q = Q - g[:, :, None] * g[:, None] / (V + (f * g).sum(1))[:, None, None]; Qs.append(Q)
            pays = torch.cat([torch.zeros(len(c), 1, device=dev, dtype=D), (rows @ S).cumsum(1)], 1); cum = torch.cat([torch.zeros(len(c), 1, 6, device=dev, dtype=D), rows.cumsum(1)], 1); best = []
            for a in (0, 1):
                f = feat(c, torch.full_like(need, a), L); mu = f @ S; u0 = torch.einsum("bi,ij,bj->b", f, P, f); u = torch.einsum("bi,bij,bj->b", f, Q, f); k = torch.arange(0, n + 1, device=dev, dtype=D)[None]; b = need[:, None] + k; valid = (b >= 1) & (b <= n); s = (u0[:, None] - u[:, None] / (1 + k * u[:, None] / V)).clamp_min(0).sqrt(); paid = pays[:, -1:] + k * mu[:, None]
                if arm == "look":
                    g = cum[:, -1:] - cum + (n - need)[:, None, None] * f[:, None]; QQ = torch.stack(Qs, 1); sd = torch.einsum("bji,bjik,bjk->bj", g, P - QQ, g).clamp_min(0).sqrt(); early = (torch.arange(J + 1, device=dev)[None] >= 1) & (torch.arange(J + 1, device=dev)[None] < need[:, None]); rest_mu = g @ S; bj = torch.arange(J + 1, device=dev, dtype=D)[None]
                def gain(m):
                    x = torch.where(valid, paid + (n - b) * emax(m[:, None], mu[:, None], s), -1e18).amax(1)
                    if arm == "look": x = torch.maximum(x, torch.where(early, pays + emax((n - bj) * m[:, None], rest_mu, sd), -1e18).amax(1))
                    return x - n * m
                best.append((level(gain, torch.full_like(mu, -10.), torch.full_like(mu, 10.)), mu))
            ix, mu = [torch.stack(x, 1) for x in zip(*best)]; w = (torch.where(ix >= ix.max() - 1e-7, mu - 1e-6 * need[:, None], -1e18)).argmax().item(); x, a = divmod(w, 2)
            if need[x] == 0: f = feat(c[x], torch.tensor(a, device=dev), L)
            else: f = rows[x, 0]; new = z[x].clone(); new[e[x, 0]] += 1; saved = torch.cat([saved, new[None]])
            true = (f @ th).item(); real += true; y = true + old["NOISE"] * rng.normal(); g = P @ f; v = V + f @ g; S = S + g / v * (y - f @ S); P = P - torch.outer(g, g) / v
        return real
    f = feat(tt([[3., 5.]]), torch.tensor([1], device=dev), 10)[0].tolist(); assert max(abs(x - y) for x, y in zip(f, [0, 1, 0, .3, 0, .5])) < 1e-9
    for N in (10, 20, 40, 80):
        R = {r: [old["life"](N, 0, N // 2, old["world"](i), r, i) for i in range(6)] for r in ("plain", "weighed")}; best = np.mean([x["best"] for x in R["plain"]])
        print(f"finds N={N}: best improving plan {best:.1f}, build then live {np.mean([x['live'] for x in R['plain']]):.1f} | share of the best: " + "  ".join(f"finds {k} {100 * np.mean([x['real'] for x in v]) / best:.0f}" for k, v in R.items()) + "  " + "  ".join(f"{a} {100 * np.mean([life(N, i, a) for i in range(6)]) / best:.0f}" for a in ("gauss", "look")), flush=True)


if __name__ == "__main__":
    from rules import NEW
    if sys.argv[1] == "toys": on_toys(int(sys.argv[2]), sys.argv[3].split(",") if len(sys.argv) > 3 else NEW)
    else: {"skills": on_skills, "finds": on_finds}[sys.argv[1]]()

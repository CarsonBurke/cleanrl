"""`Fair` of BamdpBuild.lean on the worlds of look_index.py: the next act is one more practice of a line, or stopping for good with the state that looks best, drawn with chance 1 / (expected loss of the act).
A practice loses the best pay of the world less what it pays. Stopping loses what an agent told the world makes in the whole life less what building the state from nothing and living by it makes.
Lines: the goals of look_index.py. In `practice_linked`, where a drill serves two skills (not covered by the theorem), the states to stop with include "d drills, then the skill".
finds.py worlds are left out: practices feed each other there and pay is noisy, so every order of practice would be a line.

FORECASTS, written before the first run (2026-12-25), pass lines as in level_index.py
  toys: practice 25, linked 30, probe 35 (a wrong practice costs a lot of so short a life), luck 60, climb 75, clues_far 0 or below (a leap is priced by its mean); wrong priors under 60. Fails all six main ones.
  10 skills with probes 98, independent 97; map with 10 skills 98, with 40 skills 95; tests_skipped 85 and 98; shop loses 3 instead of 1.
  34 skills of practice_sim.py (sign after 10 practices, pay 2 after 50, running pays 1), share of trying one after the other: N = 3000 about 90, N = 500 about 45. The look rule 99 or more in both.

usage: fair_rule.py toys DRAW [members] | skills"""
import itertools, json, math, sys, time
from pathlib import Path
import torch
import agents, toys
import level_index as old, look_index as look
from solver import dev, D


def draw(price, gen):
    """One act per row, chance as 1 / price; an act that loses nothing is taken, stopping (the last) first."""
    free = price <= 1e-9; pr = torch.where(free.any(1, keepdim=True), 0., 1 / price.clamp_min(1e-9)); a = torch.multinomial(torch.where(free.any(1, keepdim=True), free.to(D), pr), 1, generator=gen)[:, 0]; return torch.where(free[:, -1], price.shape[1] - 1, a)


def act(o):
    w, m, q, s, N = o.w, o.mem, o.q, o.s, o.w.N
    if o.h == 0:
        if hasattr(w, "top"):
            if o.t == 0:
                F, nxt, at = look.toys_course(w), w.P[0].argmax(-1), 0; drill = w.info["order"].index(w.info_skills + 1) if w.linked else None; m["plan"], m["whole"], cost = [], [], 0
                for d in range(5 if w.linked else 1):
                    for a in range(w.A): m["plan"].append((d, a)); m["whole"].append(d * cost + F[N - d][:, at, a])
                    if w.linked: cost = w.R[0, 0, drill]; at = nxt[at, drill]
                m["whole"] = torch.stack(m["whole"], 1); m["told"] = m["whole"].amax(1); m["plan"] = torch.tensor(m["plan"], device=dev); m["done"] = torch.zeros_like(s); m["stop"] = torch.full_like(s, -1); m["drill"] = drill
            pay = torch.einsum("bi,iba->ba", q, w.R[:, s]); top = q @ w.top
        else:
            pi, J, _ = look.behaviours(w)
            if o.t == 0: m["whole"] = N * J; m["told"] = N * J.amax(1); m["stop"] = torch.full_like(s, -1)
            pay = q @ J; top = q @ J.amax(1)
        short = (q @ m["told"])[:, None] - q @ m["whole"]; price, x = short.min(1); a = draw(torch.cat([top[:, None] - pay, price[:, None]], 1).clamp_min(0), o.gen); K = pay.shape[1]; m["stop"] = torch.where((m["stop"] < 0) & (a == K), x, m["stop"]); halt = m["stop"] >= 0
        if hasattr(w, "top"):
            d, k = m["plan"][m["stop"].clamp_min(0)].T; go = k if m["drill"] is None else torch.where(m["done"] < d, m["drill"], k); a = torch.where(halt, go, a)
            if m["drill"] is not None: m["done"] += a == m["drill"]
        else: a = torch.where(halt, m["stop"], a)
        m["do"] = a
    return m["do"] if hasattr(w, "top") else look.behaviours(w)[0][m["do"], o.h, s]


def on_toys(draw_, members):
    import rules
    path = Path(__file__).with_name("shape_scores") / f"fair_{draw_}.json"; t0 = time.time()
    for m in members:
        worlds, belief = toys.build(m, draw_); reps = 64 if m == "luck_overcount" else {4: 512, 16: 64, 64: 16, 256: 4}[worlds[0].I]; rows = []
        for k, w in enumerate(worlds):
            w.linked = m == "practice_linked"; w.info_skills = 4; seed = 1 + 1000 * k; lived = toys.live(w, rules.RULES["perfect"], "exact", seed, reps); value = toys.solve(w, w.w[None], torch.zeros(1, dtype=torch.long, device=dev))[0].item(); know = w.N * (w.w @ (w.top if hasattr(w, "top") else agents.facts(w)["J"].diagonal())).item()
            rows.append((lived - toys.live(w, act, belief, seed, reps), value, know)); w.cache.clear(); torch.cuda.empty_cache()
        out = json.loads(path.read_text()) if path.exists() else {}; l, b, know = torch.tensor(rows).T; out[f"{m},fair"] = dict(score=100 * (1 - l.sum() / b.sum()).item(), loss=l.tolist(), best=b.tolist(), ratio=(1 + l / (know - b)).tolist()); path.write_text(json.dumps(out)); print(f"{m}: fair {out[f'{m},fair']['score']:.0f} [" + " ".join(f"{100 * (1 - u / v):.0f}" for u, v in zip(l.tolist(), b.tolist())) + f"]  {time.time() - t0:.0f}s", flush=True)


def lives(x, B, top, whole, pays, live):
    """Pay of B lives. top [I], whole [I, X] by hypothesis; pays(c, q): expected pay of the next practice of every line; live(c, stop, bits): the pay of an episode after stopping, the new state."""
    gen = torch.Generator(dev).manual_seed(1); true = torch.multinomial(x.w, B, replacement=True, generator=gen); q = x.w.expand(B, -1).clone(); bits = x.bits; x.bits = bits[true]; c = x.fresh(B); total = torch.zeros(B, device=dev, dtype=D); stop = torch.full((B,), -1, device=dev); told = whole.amax(1)
    for t in range(x.N):
        price, best = ((q @ told)[:, None] - q @ whole).min(1); a = draw(torch.cat([(q @ top)[:, None] - pays(c, q), price[:, None]], 1).clamp_min(0), gen); stop = torch.where((stop < 0) & (a == pays(c, q).shape[1]), best, stop); a = torch.where(stop >= 0, live(c, stop), a); pay, see, c = x.step(c, a); total += pay
        if see.any(): q = q * ((x.bits[:, None] - bits[None]).abs() * see[:, None] < .5).all(-1); q = q / q.sum(1, keepdim=True)
    x.bits = bits; return total


def many(K, p, N, M=50, S=10, B=2000):
    """practice_sim.py: K independent skills. Pay of try one after the other, of Fair, and of the look rule in both forms (their course depends only on which skill is the first good one)."""
    gen = torch.Generator(dev).manual_seed(1); good = torch.rand(B, K, generator=gen, device=dev, dtype=D) < p; k = torch.zeros(B, K, dtype=torch.long, device=dev); stop = torch.full((B,), -1, device=dev); total = torch.zeros(B, device=dev, dtype=D); row = torch.arange(B, device=dev); rich = 2. * (N - M)
    for t in range(N):
        P = torch.where(k >= S, good.to(D), p); some = 1 - (1 - P).prod(1); pay = torch.cat([2 * P * (k >= M), torch.ones(B, 1, device=dev, dtype=D)], 1); whole = torch.cat([rich * P, torch.full((B, 1), float(N), device=dev, dtype=D)], 1); price, x = ((1 - some) * N + some * max(rich, N) - whole.amax(1)), whole.argmax(1)
        a = draw(torch.cat([(1 + some)[:, None] - pay, price[:, None]], 1).clamp_min(0), gen); stop = torch.where((stop < 0) & (a == K + 1), x, stop); a = torch.where(stop >= 0, stop, a); r = a < K; i = a.clamp_max(K - 1); total += torch.where(r, 2. * (good[row, i] & (k[row, i] >= M)), 1.); k[row[r], i[r]] += 1
    turn = lambda j: 2 * max(N - S * j - (M - S), 0) if j <= K else N - S * K  # the j-th skill is the first good one
    chance = [p * (1 - p) ** (j - 1) for j in range(1, K + 1)] + [(1 - p) ** K]; z = look.normals(1)[0].cpu(); out = {}
    def index(n, kk, others, arm, b):  # one look at a skill with progress kk, `others` untried
        left = max(n - b, 0); g = 2 * max(left - max(M - kk - b, 0), 0); rest = max(left, 2 * p * max(left - M, 0) if others else 0); f = lambda m: (p * max(left * m, g, rest) + (1 - p) * max(left * m, rest) if arm == "exact" else torch.maximum((p * g + g * math.sqrt(p * (1 - p)) * z), torch.tensor(float(max(left * m, rest)), dtype=D)).mean().item()) if b >= S - kk else max(left * m, rest, p * g); lo, hi = 0., 3.
        for _ in range(30): m = (lo + hi) / 2; lo, hi = (m, hi) if f(m) >= n * m else (lo, m)
        return lo
    for arm in ("exact", "gauss"):
        got = []; tried, t, on, alive = 0, 0, 0, True
        while tried < K and t < N:  # all skills tried so far were bad
            n = N - t; run = max(1., 2 * p * max(n - M, 0) / n); v = max(index(n, on, tried + 1 < K, arm, S - on), index(n, 0, True, arm, S) if on else 0)
            if v <= max(1., 1e-9 + 1.): break  # running for ever has index 1
            on += 1; t += 1
            if on == S: got.append((p * (1 - p) ** tried, 2 * max(N - t - (M - S), 0))); tried += 1; on = 0
        got.append(((1 - p) ** tried, N - t)); out[arm] = sum(a * b for a, b in got)
    best = sum(a * turn(j + 1) for j, a in enumerate(chance)); print(f"{K} skills, good with chance {p}, N = {N}: try in turn {best:.0f}, run {N} | fair {total.mean().item():.0f} ({100 * total.mean().item() / best:.0f}%, error {100 * total.std().item() / B ** .5 / best:.1f})  look exact {100 * out['exact'] / best:.0f}%  look gauss {100 * out['gauss'] / best:.0f}%", flush=True)


def on_skills():
    K, M, N, p = 10, 100, 1000, .1; every = torch.tensor(list(itertools.product((0, 1), repeat=K)), device=dev, dtype=D); chance = (p ** every * (1 - p) ** (1 - every)).prod(1); one = lambda k: (torch.eye(k, device=dev, dtype=D), torch.full((k,), 1 / k, device=dev, dtype=D))
    def show(name, best, x, B, *args): r = lives(x, B, *args); print(f"{name}: fair {r.mean().item():.2f} ({100 * r.mean().item() / abs(best):.1f}%, error {100 * r.std().item() / B ** .5 / abs(best):.1f})", flush=True)
    def skills(name, best, x, B):
        P = lambda q: q @ x.bits if q.shape[1] == len(x.w) else q; bits = x.bits; build = (x.N - x.M) * bits; whole = torch.cat([build, .1 * x.N * bits], 1) if x.probes else build
        def pays(c, q): g = q @ bits; r = [g * (c >= x.M)] + ([.1 * g] if x.probes else []) + ([0 * g[:, :1]] if x.map else []); return torch.cat(r, 1)
        lines = lambda a: a  # line numbers are the action numbers, but for the map, which is action 2 K
        if x.map: step = x.step; x.step = lambda c, a: step(c, torch.where(a == x.K, 2 * x.K, a))
        show(name, best, x, B, bits.amax(1), whole, pays, lambda c, s: s)
    skills("10 skills, one good, probes", 894.69, old.Skills(*one(K), M, N), 4096)
    for k in (10, 40): skills(f"{k} skills, one good, a map and no probes", N - M - 1, old.Skills(*one(k), M, N, False, True), 4096)
    skills("10 skills, each good with chance .1, probes", sum(p * (1 - p) ** (i - 1) * (.1 + N - M - i) for i in range(1, K + 1)), old.Skills(every, chance, M, N), 4096)
    for n, m, s, e in ((80, 20, .15, .1), (100, 900, .5, .1)):
        T = n + m; x = old.Prepare(n, m, s, e); g = x.bits; works = lambda c: torch.where(c >= n, 1., torch.where(c >= 1, e, 0.)).to(D); x.next = torch.zeros(1, dtype=torch.long, device=dev)
        show(f"tests_skipped, prepare {n}, use {m}, earn {s}, trace {e}", max(T * s, .5 * (e + T - 1 - n) + .5 * (T - 2) * s, .5 * m + .5 * (m - 1) * s), x, 4096, torch.maximum(g[:, 0], torch.full_like(g[:, 0], s)), torch.cat([g * m, g * e * (T - 1), 0 * g + s * T], 1),
             lambda c, q: torch.cat([torch.where(c >= n, (q @ g), 0.), (q @ g) * works(c), 0 * c + s], 1), lambda c, z: torch.where(z == 2, 3, torch.where(z == 0, torch.where(c[:, 0] >= n, 1, 0), torch.where(c[:, 0] >= 1, 1, 0))))
    x = old.Shop(100, 60.); row = torch.eye(3, device=dev, dtype=D); step = x.step
    def shop_step(c, a):
        r = torch.arange(len(c), device=dev); see = torch.zeros_like(x.bits); ch = a < 3; see[r[ch], a[ch]] = 1; return torch.where(ch, x.bits[r, a.clamp_max(2)] - 1, torch.where(a == 3, -1., torch.where(c[:, 0] > 0, 0., -x.c))), see, c + (a == 4).long()[:, None]
    x.step = shop_step; show("shop (pay = -loss)", -1, x, 4096, torch.zeros(3, device=dev, dtype=D), torch.cat([(row - 1) * 100, torch.full((3, 1), -100., device=dev, dtype=D), torch.full((3, 1), -60., device=dev, dtype=D)], 1), lambda c, q: torch.cat([q - 1, torch.full_like(q[:, :1], -1.), torch.where(c > 0, 0., -x.c)], 1), lambda c, z: z)
    for q_, n in ((.05, 3000), (.2, 3000), (.05, 500), (.2, 500)): many(34, q_, n)


if __name__ == "__main__":
    from rules import NEW
    if sys.argv[1] == "toys": on_toys(int(sys.argv[2]), sys.argv[3].split(",") if len(sys.argv) > 3 else NEW)
    else: on_skills()

"""The rule of BamdpFrozen / BamdpRefreeze on worlds whose belief really is (P, S), against the exact Bayes optimum.

y = w . phi(s, a) + noise of variance 1, w ~ N(0, I). The next state and a pay in [0, 1] are known functions of (s, a, y >= threshold). Outcomes live on
the integers, where the Gaussian memory is the exact posterior (see frozen_ratio.py). Relevant unknowns: 2. An irrelevant third one never helps, so
the optimum is computed without it.
  walk   positions 0, 1, 2, H = 4, 8 episodes. Home pays a known amount. Position 1 has phi = (2, 0), position 2 has (2, 2): neighbours pay alike.
  clue   H = 3, 8 episodes. Home; two probes (2, 0), (0, 2) that pay a little less than home and show one weight; an irrelevant probe; a leap
         (2, 2) that pays 1 for the rest of the episode if good and nothing for the rest of it if not.
  arms   H = 4, 30 episodes. Home or one of two arms with separate weights, phi = (2, 0) and (0, 2). The first step decides the whole episode.
The first ranges of all three left learning worth nothing (seen from the exact optimum, before any agent's score was read) and were replaced.
Beliefs: right; low / high: the prior mean of every weight is -1 / +1 while the truth is 0; over: every observation is written 3 times.
Rules, all planning in the world of the memory's mean w^, with b = sqrt(2 log(1 + episodes left)):
  var    c kappa phi'P phi / 2 per step, kappa = H sqrt(N d / (54 J)), J = d log(1 + N H max|phi|^2 / d): the proved rule, theory mean over the prior
  plan   c b sd(value of the plan): the plan's value carries its slope in w, Psi, and an action is chosen by value + c b sqrt(Psi'P Psi)
  step   c b |slope of this step's backup| sqrt(phi'P phi), added up along the plan
  cap    the smaller of var at c = 1 and step at c
  up     each step's chance of a good outcome is taken at mean + c b sd, towards the better outcome. Like step, but not a straight line: it still sees
         a gain where the slope at the mean is flat. Added after instances 0-2 of walk, draw 0, had shown the straight-line shapes stuck at 0 there.
  lai    BamdpEpisodicLai: sqrt(Var F (exp x - 1)), x = 2 log(1 + steps left in life x width / kappa) x width, width = phi'P phi, F = pay + value of the next
         state as the memory predicts it. In place of c it has kappa = 16, 32, 64. Added on 2026-12-25 before it was run; the same criteria apply.
  none   no bonus;  draw: act on one posterior draw per planning
Planning again: r0 at every step; r.5 at episode starts and once log det P has fallen by 0.5.

JUDGE, written before the first run (same for the finite worlds in shapes.py):
 1. Score = 100 (return - best without learning) / (exact optimum - best without learning), a cell = world x belief, mean over instances.
 2. A shape gets ONE scale c for all cells, picked as the best worst cell on instances 0-3 (draw 0). It is then judged on fresh instances (draw 1)
    at that scale. Shape X beats Y if its worst fresh cell is higher by more than 2 standard errors of the paired difference over instances.
 3. A shape SURVIVES if on fresh instances every right-belief cell is >= 80 and every wrong-belief cell is >= 60 and not below `none` by more than 5.
 4. The theory's scale is usable if c = 1 is within 5 points of the picked c on the worst fresh cell.
 5. Replanning every step and at a fall of 0.5 are equivalent if no fresh cell differs by more than 5 points.
 6. Gaussian and finite worlds are judged apart. A verdict counts as general only if both give it.
"""
import json, math, sys, time
from pathlib import Path
import torch
torch.cuda.set_per_process_memory_fraction(0.3)
dev, D, F32 = "cuda", torch.float64, torch.float32; K = torch.arange(-20, 21, device=dev); HERE = Path(__file__).parent
SCALES = (1 / 16, 1 / 8, 1 / 4, 1 / 2, 1, 2, 4); BELIEFS = ("right", "low", "high", "over")


def world(kind, k, draw):
    """feat[s, a, 3], good / bad: next state and pay; threshold; H; N. Instance numbers are drawn from ranges."""
    g = torch.Generator().manual_seed({"walk": 0, "clue": 100, "arms": 200}[kind] + k + 1000 * draw); u = lambda a, b: a + (b - a) * torch.rand(1, generator=g).item(); pick = lambda *x: x[int(torch.randint(len(x), (1,), generator=g))]
    if kind == "walk":
        home, thr = u(.5, .6), pick(1, 2); S, A = 3, 3; f = torch.zeros(S, A, 3); ng = torch.zeros(S, A, dtype=torch.long); rg, rb = torch.zeros(S, A), torch.zeros(S, A)
        for s in range(3):
            for a in range(3): x = max(0, min(2, s + a - 1)); ng[s, a] = x; f[s, a] = torch.tensor([(0, 0, 0), (2, 0, 0), (2, 2, 0)][x]).float(); rg[s, a], rb[s, a] = (home, home) if x == 0 else (1, 0)
        return dict(f=f, ng=ng, nb=ng.clone(), rg=rg, rb=rb, thr=thr, H=4, N=8, d=2, z=2)
    if kind == "clue":  # states: hub, leapt well, leapt badly
        home, thr, fee = u(.6, .75), pick(2, 3), u(.05, .15); f = torch.zeros(3, 5, 3); f[0, 1, 0] = f[0, 2, 1] = f[0, 3, 2] = 2; f[0, 4, :2] = 2; ng = torch.arange(3)[:, None].expand(3, 5).clone(); nb = ng.clone(); ng[0, 4], nb[0, 4] = 1, 2
        rg, rb = torch.zeros(3, 5), torch.zeros(3, 5); rg[0, :4] = rb[0, :4] = home - fee; rg[0, 0] = rb[0, 0] = home; rg[0, 4] = 1; rg[1] = rb[1] = 1; return dict(f=f, ng=ng, nb=nb, rg=rg, rb=rb, thr=thr, H=3, N=8, d=3, z=2)
    home, thr = u(.5, .65), pick(1, 2); f = torch.zeros(4, 3, 3); f[0, 1, 0] = f[0, 2, 1] = 2; ng = torch.arange(4)[:, None].expand(4, 3).clone(); nb = ng.clone(); ng[0], nb[0] = torch.tensor([3, 1, 1]), torch.tensor([3, 2, 2])
    rg, rb = torch.zeros(4, 3), torch.zeros(4, 3); rg[0, 0] = rb[0, 0] = home; rg[0, 1:] = 1; rg[3] = rb[3] = home; rg[1] = rb[1] = 1; return dict(f=f, ng=ng, nb=nb, rg=rg, rb=rb, thr=thr, H=4, N=30, d=2, z=2)


def pmf(mu, var=1.0):
    p = torch.exp(-(K - mu[..., None]) ** 2 / (2 * var)); return p / p.sum(-1, keepdim=True)


def exact(w, relevant=None):
    """Optimal return, by dynamic programming over (step, state, tries per feature, b = sum of phi y / z). `relevant` False hides what the probes show."""
    H, N = w["H"], w["N"]; T, z = H * N, w["z"]; f = (w["f"][..., :2] / z).round().long(); S, A = f.shape[:2]; idle = w["f"][..., 2] != 0
    kinds = [v for v in sorted({tuple(x) for x in f.flatten(0, 1).tolist()}) if v != (0, 0)]; which = torch.tensor([[-1 if tuple(f[s, a].tolist()) == (0, 0) else kinds.index(tuple(f[s, a].tolist())) for a in range(A)] for s in range(S)])
    per = [H if not (w["nb"] != w["ng"])[which == g].any() else 1 for g in range(len(kinds))]  # how often per episode a feature can be tried
    phi = [torch.tensor(v, dtype=D) for v in kinds]; good = (K >= w["thr"])

    def shape(c):
        M = z * z * sum((n * torch.outer(v, v) for n, v in zip(c, phi)), torch.zeros(2, 2, dtype=D)); sd = (M + M @ M).diagonal().sqrt() / z; return M, [int(math.ceil(4.7 * x)) + 1 if x > 0 else 0 for x in sd.tolist()]
    import itertools
    counts = [c for c in itertools.product(*[range(p * N + 1) for p in per]) if sum(c) <= T]; info = {c: shape(c) for c in counts}
    can = lambda c, t: sum(c) <= t and all(n <= p * (t // H) + min(p, t % H) for n, p in zip(c, per)) and (len(set(per)) > 1 or max(per) > 1 or sum(c) <= t // H + (t % H > 0))
    V = {c: torch.zeros(S, 2 * r[0] + 1, 2 * r[1] + 1, device=dev) for c, (_, r) in info.items() if can(c, T)}
    for t in reversed(range(T)):
        last = (t + 1) % H == 0; new = {}
        for c in counts:
            if not can(c, t): continue
            M, (r0, r1) = info[c]; P = torch.linalg.inv(torch.eye(2, dtype=D) + M); b0, b1 = torch.arange(-r0, r0 + 1, device=dev), torch.arange(-r1, r1 + 1, device=dev); Q = torch.full((S, A, len(b0), len(b1)), -torch.inf, device=dev); ex = {}
            for g, v in enumerate(phi):
                if not any((which[s] == g).any() for s in range(S)): continue
                c2 = c[:g] + (c[g] + 1,) + c[g + 1:]
                if c2 not in V: continue
                q = z * P @ v; mean = (z * q[0].item() * b0)[:, None] + (z * q[1].item() * b1)[None]; p = pmf(mean.to(F32), 1 + z * (v @ q).item()).permute(2, 0, 1); R0, R1 = info[c2][1]
                i = (b0[None] + int(v[0]) * K[:, None] + R0).clamp(0, 2 * R0); j = (b1[None] + int(v[1]) * K[:, None] + R1).clamp(0, 2 * R1); ex[g] = (p, V[c2], i, j)
            for s in range(S):
                for a in range(A):
                    g = which[s, a].item(); ng, nb = (0, 0) if last else (w["ng"][s, a].item(), w["nb"][s, a].item()); rg, rb = w["rg"][s, a].item(), w["rb"][s, a].item()
                    if g < 0 or (relevant is False and w["rg"][s, a] == w["rb"][s, a]):
                        if not idle[s, a] and c in V: Q[s, a] = rg + V[c][ng]
                        continue
                    if g not in ex: continue
                    p, v2, i, j = ex[g]; nxt = torch.where(good[:, None, None], v2[ng][i[:, :, None], j[:, None, :]] + rg, v2[nb][i[:, :, None], j[:, None, :]] + rb); Q[s, a] = (p * nxt).sum(0)
            new[c] = Q.amax(1)
        V = new
    return V[(0,) * len(kinds)][0, 0, 0].item()


class Sim:
    """Many lives of one instance. Losses are sums of V* - Q* of the told world, so only the choices are random."""
    def __init__(self, w, lives=4096):
        self.w = w; self.H, self.N, self.d = w["H"], w["N"], w["d"]; self.f = w["f"].to(dev, D); self.S, self.A = self.f.shape[:2]; self.ng, self.nb = w["ng"].to(dev), w["nb"].to(dev); self.rg, self.rb = w["rg"].to(dev, D), w["rb"].to(dev, D)
        x = torch.linspace(-60, 60, 120001, device=dev, dtype=D); wide = torch.arange(-70, 71, device=dev); G = []
        for c in x.split(20000): p = torch.exp(-(wide - c[:, None]) ** 2 / 2); G.append((p * (wide >= w["thr"])).sum(1) / p.sum(1))
        self.G = torch.cat(G); self.dG = torch.gradient(self.G, spacing=0.001)[0]; g = torch.Generator(dev).manual_seed(1); self.W = torch.randn(lives // 2, 3, device=dev, dtype=D, generator=g); self.W = torch.cat([self.W, -self.W]); self.u = torch.rand(lives, self.H * self.N, device=dev, dtype=D, generator=g)
        self.gaps = self.told(self.W)[1]; z = torch.linspace(-6, 6, 241, device=dev, dtype=D); q = torch.exp(-z * z / 2); q = q / q.sum(); grid = torch.cartesian_prod(z, z); self.best = (self.told(torch.cat([grid, 0 * grid[:, :1]], 1))[0] * (q[:, None] * q).flatten()).sum().item() * self.N
        P0 = self.f.square().sum(-1); wide_ = torch.arange(-70, 71, device=dev); g0 = torch.stack([(torch.exp(-wide_ ** 2 / (2 * (1 + v))) * (wide_ >= w["thr"])).sum() / torch.exp(-wide_ ** 2 / (2 * (1 + v))).sum() for v in P0.flatten()]).view_as(P0)
        V = torch.zeros(1, self.S, device=dev, dtype=D)
        for _ in range(self.H): V = self.back(g0[None], V).amax(-1)
        self.blind = V[0, 0].item() * self.N

    def at(self, table, mu): x = ((mu + 60) * 1000).clamp(0, 119999); i = x.long(); r = x - i; return table[i] * (1 - r) + table[i + 1] * r
    def back(self, G, V): return G * (self.rg + V[:, self.ng]) + (1 - G) * (self.rb + V[:, self.nb])

    def told(self, W):
        G = self.at(self.G, torch.einsum("sad,md->msa", self.f, W)); V = torch.zeros(len(W), self.S, device=dev, dtype=D); gaps = []
        for _ in range(self.H): Q = self.back(G, V); V = Q.amax(-1); gaps.append(V[..., None] - Q)
        return V[:, 0], gaps

    def choose(self, rule, c, m, P, s, left, more, steps):
        """Best action, with scale c per life, for memories (mean m, covariance P) in states s with `left` steps to go in the episode and `more` episodes after it."""
        mu = torch.einsum("sad,md->msa", self.f, m); G = self.at(self.G, mu); V = torch.zeros(len(m), self.S, device=dev, dtype=D); L = self.f.square().sum(-1).max().item(); J = self.d * math.log(1 + self.N * self.H * L / self.d)
        kappa = self.H * math.sqrt(self.N * self.d / (54 * J)); c = c[:, None, None]; beta = c * math.sqrt(2 * math.log(1 + more)); wid = torch.einsum("sad,mde,sae->msa", self.f, P, self.f).clamp_min(0); slope = self.at(self.dG, mu) if rule in ("plan", "step", "cap") else None
        Psi = torch.zeros(len(m), self.S, 3, device=dev, dtype=D)
        for h in range(1, left + 1):
            Q = self.back(G, V)
            if rule == "up": good = self.rg + V[:, self.ng] >= self.rb + V[:, self.nb]; Q = self.back(self.at(self.G, mu + torch.where(good, beta, -beta) * wid.sqrt()), V)
            if rule == "lai": x = 2 * torch.log1p(steps * wid / c) * wid; Q = Q + (G * (1 - G)).clamp_min(0).sqrt() * ((self.rg + V[:, self.ng]) - (self.rb + V[:, self.nb])).abs() * torch.expm1(x.clamp_max(50)).sqrt()
            if rule in ("plan", "step", "cap"): jump = slope * ((self.rg + V[:, self.ng]) - (self.rb + V[:, self.nb]))
            if rule == "plan":
                Y = jump[..., None] * self.f + G[..., None] * Psi[:, self.ng] + (1 - G)[..., None] * Psi[:, self.nb]; X = Q + beta * torch.einsum("msad,mde,msae->msa", Y, P, Y).clamp_min(0).sqrt(); a = X.argmax(-1, keepdim=True)
                V = Q.gather(2, a)[..., 0]; Psi = Y.gather(2, a[..., None].expand(-1, -1, -1, 3))[:, :, 0]; continue
            if rule == "var": Q = Q + c * kappa * wid / 2
            elif rule == "step": Q = Q + beta * jump.abs() * wid.sqrt()
            elif rule == "cap": Q = Q + torch.minimum(beta * jump.abs() * wid.sqrt(), kappa * wid / 2)
            a = Q.argmax(-1, keepdim=True); V = Q.amax(-1).clamp(max=float(h))
        return a.gather(1, s[:, None, None])[:, 0, 0]

    def live(self, rule, scales, r):
        """Loss [belief, scale, life], all lived in one batch on the same worlds and the same luck."""
        X, n = len(BELIEFS) * len(scales), len(self.W); M = X * n; W, u = self.W.repeat(X, 1), self.u.repeat(X, 1); who = torch.arange(n, device=dev).repeat(X); c = torch.tensor(scales, device=dev, dtype=D).repeat_interleave(n).repeat(len(BELIEFS)); kind = torch.arange(len(BELIEFS), device=dev).repeat_interleave(len(scales) * n)
        eye = torch.eye(3, device=dev, dtype=D); L = eye.expand(M, 3, 3).clone(); b = torch.tensor([{"low": -1.0, "high": 1.0}.get(x, 0.0) for x in BELIEFS], device=dev, dtype=D)[kind, None].repeat(1, 3); ld = torch.zeros(M, device=dev, dtype=D); old = ld.clone(); loss = ld.clone(); row = torch.arange(M, device=dev)
        since = torch.zeros(M, device=dev, dtype=D); times = 1.0 + 2 * (kind == BELIEFS.index("over")); m = b.clone(); P = L.clone(); g = torch.Generator(dev).manual_seed(5)
        for t in range(self.H * self.N):
            if t % self.H == 0: s = torch.zeros(M, dtype=torch.long, device=dev)
            new = torch.ones(M, dtype=torch.bool, device=dev) if r == 0 or t % self.H == 0 else ld - old >= r
            if new.any():
                Pn = torch.linalg.inv(L); mn = (Pn @ b[..., None])[..., 0]
                if rule == "draw": mn = mn + (torch.linalg.cholesky(Pn) @ torch.randn(M, 3, 1, device=dev, dtype=D, generator=g))[..., 0]
                since = torch.where(new, float(self.H * self.N - t), since); P, m, old = torch.where(new[:, None, None], Pn, P), torch.where(new[:, None], mn, m), torch.where(new, ld, old)
            if t % self.H and (self.f[1:] == 0).all() and self.gaps[0].shape[1] == 4: continue  # arms: only the first step matters
            left = self.H - t % self.H; a = self.choose(rule, c, m, P, s, left, self.N - 1 - t // self.H, since[:, None, None]); loss += self.gaps[left - 1][who, s, a]; f = self.f[s, a]; true = (W * f).sum(1); wide = torch.arange(-6, 7, device=dev) + true.round()[:, None]
            p = torch.exp(-(wide - true[:, None]) ** 2 / 2); y = wide[row, (p.cumsum(1) / p.sum(1, keepdim=True) < u[:, t, None]).sum(1).clamp_max(12)]
            ld = ld + torch.log1p(times * (f * torch.linalg.solve(L, f)).sum(1)); L = L + times[:, None, None] * f[:, :, None] * f[:, None]; b = b + (times * y)[:, None] * f; s = torch.where(y >= self.w["thr"], self.ng[s, a], self.nb[s, a])
        return loss.view(len(BELIEFS), len(scales), n)


def optimum(kind, k, draw):
    """Exact optimum, remembered in gauss_optimum.json."""
    path = HERE / "gauss_optimum.json"; book = json.loads(path.read_text()) if path.exists() else {}; key = f"{kind}_{draw}_{k}"
    if key not in book: w = world(kind, k, draw); book[key] = [exact(w), exact({**w, "N": 1})]; tmp = path.with_suffix(f".{draw}.tmp"); tmp.write_text(json.dumps(book, indent=0)); tmp.replace(path)
    return book[key]


if __name__ == "__main__":
    draw, only = int(sys.argv[1]), sys.argv[2:] == ["optimum"]; rules = (("none", (1,)), ("draw", (1,)), ("var", SCALES), ("plan", SCALES), ("step", SCALES), ("cap", SCALES), ("up", SCALES), ("lai", (16, 32, 64))); out = {}; t0 = time.time()
    for kind in ("walk", "clue", "arms"):
        for k in range(4):
            sim = Sim(world(kind, k, draw)); opt, one = optimum(kind, k, draw); gain = opt - sim.blind; print(f"{kind} {k}: told {sim.best:.3f} optimum {opt:.3f} blind {sim.blind:.3f}; one episode gains {one - sim.blind / sim.N:.3f} of {gain / sim.N:.3f} per episode; {time.time() - t0:.0f}s", flush=True)
            if only: continue
            for r in (0.0, 0.5):
                for rule, cs in rules:
                    loss = sim.live(rule, cs, r)
                    for i, belief in enumerate(BELIEFS):
                        for j, c in enumerate(cs): x = loss[i, j]; out[f"{kind},{belief},{r},{rule},{c},{k}"] = [100 * (sim.best - x.mean().item() - sim.blind) / gain, 100 * x.std().item() / len(x) ** 0.5 / gain]
            (HERE / f"shape_scores/gauss_{draw}.json").write_text(json.dumps(out))
    print(f"done {time.time() - t0:.0f}s")

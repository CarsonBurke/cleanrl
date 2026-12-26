"""Draw a time scale, follow its campaign for a whole block of episodes, then draw again; and the cheapest campaigns that still pass. Same draws and scores as rules.py.

The arms. A block of scale k has 2^k episodes. Shares: told (equal, up to the first 2^k >= N: told a range for N), slow 1/((k+1)(k+2)), spread (the block shares of
BamdpBeliefOnlyRate). Scales past 64 episodes are played and priced as 64.
  disc_*     campaign of scale k = best plan at discount 1 - 2^-k; drawn with chance share / (its expected loss over the whole block)
  first_*    the same blocks, drawn with the old price: share / (expected loss of the first episode)
  price_told the block price, but a new draw every episode
  fin_*      campaign of scale k = best plan for 2^k episodes, so its block loss is the least there is. This is the version the proof below is about.
  fin_free   no grid: any length h, with chance (1/(1 + log2 h) - 1/(1 + log2(h + 1))) / (least expected loss over h episodes)
  doubling   no draw: best plans for 1, 2, 4, 8, ... episodes one after the other, each from what is known by then. Remembers which block it is in.
  runs1, 2   told N. Whole-life planning with few campaigns: one (two) times "one free episode" or "repeat one fixed behaviour for as long as you like", then settle. Planned
             again every episode. The fixed behaviours are the best ones of the single worlds; in `practice` the actions.

Expected, written before the first run (2026-12-25). The pass line is that of rules.py: 80 with a right belief, 60 with a wrong one.
 The draw gives scale k its share of what is LOST, not of the time. On `practice` a safe episode loses as much as a scale k block is worth waiting for, so before the first long block
 the agent has lost about (least loss of that block) / share, five times that loss with told shares, and never learning loses only 2.4 times the optimum there. So:
  disc_told, fin_told   practice 10 to 35, linked and probe 20 to 45, luck 65 to 80, climb and clues_far 80 to 92. Fail.
  disc/fin slow, spread practice below 20, luck 45 to 65, climb and clues_far 70 to 85. Fail.
  first_told            better than disc_told on practice, 35 to 60, because long blocks get more of the time; luck 75 to 90. Fail. It has no proof: a campaign can begin cheap.
  price_told            practice at most 18, the score of the redraw. So the length of the block helps and the price of the block takes it back.
  fin_free              within 10 points of fin_slow.
  doubling              practice 20 to 45, luck 60 to 85, climb and clues_far 75 to 90. Fail.
  wrong priors          no block rule above 60 on practice; odds too low hurt more. Commitment costs most on luck, where a long block goes on trying: there first_* should
                        lose more to its long blocks than disc_* does.
  runs1                 practice and probe >= 80, clues_far below 60 (needs two different episodes), linked below 80 (drill, then practise). Fails.
  runs2                 passes all.
Added after draw 5 had been read for the right-belief members and draw 4 for the first two (runs1 22 and 42 on clues_far, 79 on linked; runs2 94 or more everywhere so far):
  either     told N. The better of two very small sets: two free episodes then settle; or repeat one fixed behaviour for as long as you like, then settle. Planned again every episode.
             Chosen after seeing scores, so it is judged on draws 6 and 7, together with runs2. Expected: 95 or more on all right-belief members but linked, 75 to 90 there,
             60 to 80 on the wrong priors.
Added last, before its run, when the scores of the other arms were known:
  scale_free no grid and no shares to choose: any length up to 2N, density 1/x (rounded down), then as fin_*. This is `blocks_scale_free` in BamdpBlocks.lean, at a bound of N on the life.
             Expected within 5 points of fin_told everywhere, so it fails too."""
import json, math, sys, time
from pathlib import Path
import torch
import agents, toys
import rules
from rules import NEW, RULES, Rule, Scales, WIDE, course, settled, dev, D
CAP = 6; R = 2 ** CAP


def follow(x, e, acts, v):
    """Value of episode e under given actions [per step: node, column], if its end is worth v."""
    for t in reversed(range(e * x.w.H, (e + 1) * x.w.H)):
        _, r, at, inv, p, _ = x.lay[t - x.first * x.w.H]; n, a, out = len(r), acts[t % x.w.H], []
        for c in range(0, v.shape[1], WIDE): b = a[:, c:c + WIDE].long(); out.append(r.flatten()[:, None].expand(-1, b.shape[1]).clone().index_add_(0, at, p[:, None] * v[inv, c:c + WIDE]).view(n, x.w.A, -1).gather(1, b[:, None])[:, 0])
        v = torch.cat(out, 1)
    return v


def shares(kind, N):
    """Chance of the block lengths 1..R before the price."""
    v = torch.zeros(R, dtype=D, device=dev)
    if kind == "free": F = 1 / (1 + torch.log2(torch.arange(1, R + 1, device=dev, dtype=D))); v[:-1] = F[:-1] - F[1:]; v[-1] = F[-1]; return v
    if kind == "even": h = torch.arange(1, 2 * N, device=dev, dtype=D); return v.index_add_(0, h.long().clamp_max(R) - 1, torch.log2(1 + 1 / h) / math.log2(2 * N))
    for k in range(4096):
        j = int(math.log2(k + 1)); last = math.ceil(math.log2(N)); v[2 ** min(k, CAP) - 1] += (k <= last) / (last + 1) if kind == "told" else 1 / ((k + 1) * (k + 2)) if kind == "slow" else 1 / (2 ** j * (j + 1) * (j + 2))
    v[-1] += 1 - v.sum(); return v


class Blocks(Rule):
    def __init__(self, plans, kind, price="block", keep=True): self.plans, self.kind, self.price, self.stay = plans, kind, price, keep
    def far(self, w): return 12 if hasattr(w, "top") else 6 if w.I == 4 else 3
    def reach(self, w, e): return w.N + 3
    def solve(self, x):
        w, N = x.w, x.w.N; rest = torch.stack([torch.zeros(len(x.end[0]), device=dev, dtype=D)] + [settled(w, *x.end, r)[0] for r in range(1, R + 1)], 1); x.cost, x.loss = {}, {}; r = torch.arange(1, R + 1, device=dev, dtype=D)
        if self.plans == "fin":
            for e in reversed(range(x.first, x.last)):
                v, acts, _ = x.episode(e, rest[:, :-1]); rest = torch.cat([torch.zeros_like(v[:, :1]), v], 1)
                if e < N: self.keep(x, e, acts); x.cost[e] = (r * x.at[e]["top"][:, None] - v).clamp_min(1e-9)
            return
        g = 1 - 0.5 ** torch.arange(CAP + 1, device=dev, dtype=D); v = torch.stack([x.far(y) for y in g.tolist()], 1); who = torch.cat([torch.full((2 ** k,), k, device=dev) for k in range(CAP + 1)]); step = torch.cat([torch.arange(1, 2 ** k + 1, device=dev) for k in range(CAP + 1)]); full = (step == 2 ** who).nonzero()[:, 0]; got = rest[:, step]
        for e in reversed(range(x.first, x.last)):  # column (k, r): what campaign k earns in r more episodes
            v, acts, own = x.episode(e, g * v, True); back = torch.cat([torch.zeros_like(got[:, :1]), got[:, :-1]], 1) * (step > 1); got = follow(x, e, [a[:, who] for a in acts], back)
            if e < N: self.keep(x, e, acts); top = x.at[e]["top"][:, None]; x.cost[e] = (2 ** torch.arange(CAP + 1, device=dev) * top - got[:, full]).clamp_min(1e-9); x.loss[e] = (top - own).clamp_min(1e-9)
    def start(self, o, x, e, i, rows):
        m = o.mem
        if e == 0: m["left"], m["pick"], m["count"], m["blocks"] = (torch.zeros_like(o.s) for _ in range(4)); m["share"] = shares(self.kind, x.w.N) if self.kind != "double" else None
        new = (m["left"][rows] == 0) | (not self.stay); a, j = rows[new], i[new]
        if len(a):
            if self.kind == "double": h = 2 ** m["count"][a].clamp_max(CAP); m["count"][a] += 1
            elif self.plans == "fin": h = torch.multinomial(m["share"] / x.cost[e][j], 1, generator=o.gen)[:, 0] + 1
            else: h = 2 ** torch.multinomial(m["share"][2 ** torch.arange(CAP + 1, device=dev) - 1] / (x.cost if self.price == "block" else x.loss)[e][j], 1, generator=o.gen)[:, 0]
            m["left"][a] = m["pick"][a] = h; m["blocks"][a] += 1
        m["mode"][rows] = m["left"][rows] - 1 if self.plans == "fin" else torch.log2(m["pick"][rows].double()).round().long(); m["left"][rows] -= 1


class Runs(Rule):
    def __init__(self, depth, either=False): self.depth, self.either = depth, either
    def solve(self, x):
        w, N, H = x.w, x.w.N, x.w.H; plain = hasattr(w, "top"); pi = None if plain else agents.facts(w)["pi"]; x.what = {}
        if plain: ids = torch.arange(w.A, device=dev)
        else: _, inv = torch.unique(pi.flatten(1), dim=0, return_inverse=True); ids = torch.full((int(inv.max()) + 1,), len(pi), device=dev).scatter_reduce(0, inv, torch.arange(len(pi), device=dev), "amin")
        zero = torch.zeros(len(x.at[N]["key"]), 1, device=dev, dtype=D); F = zero; L = [zero] * (self.depth + 1); U = [zero.expand(-1, len(ids))] * (self.depth + 1)
        for e in reversed(range(x.first, N)):
            calm, k = x.at[e]["settle"]; new, runs = [calm[:, None]], [None]; fixed = [(ids if plain else pi[ids, h][:, x.lay[(e - x.first) * H + h][5]].T).expand(len(x.lay[(e - x.first) * H + h][5]), -1) for h in range(H)]
            for d in range(1, self.depth + 1):
                run = follow(x, e, fixed, torch.maximum(L[d - 1], U[d])); free, acts, _ = x.episode(e, torch.maximum(F, L[0]) if self.either else L[d - 1]); F = x.episode(e, L[0])[0] if self.either else F; top, a = run.max(1); best = torch.maximum(torch.maximum(free[:, 0], top), calm); new.append(best[:, None]); runs.append(run)
            if not x.brief or e == x.first: self.keep(x, e, acts); x.what[e] = torch.where(calm >= best - 1e-9, k, torch.where(top >= best - 1e-9, ids[a], -1))
            L, U = new, runs
    def start(self, o, x, e, i, rows): o.mem["mode"][rows] = 0; o.mem["fixed"][rows] = x.what[e][i]


ARMS = {**{f"disc_{s}": Blocks("disc", s) for s in ("told", "slow", "spread")}, **{f"first_{s}": Blocks("disc", s, "first") for s in ("told", "slow", "spread")}, "price_told": Blocks("disc", "told", keep=False),
        **{f"fin_{s}": Blocks("fin", s) for s in ("told", "slow", "spread", "free")}, "scale_free": Blocks("fin", "even"), "doubling": Blocks("fin", "double"), "runs1": Runs(1), "runs2": Runs(2), "either": Runs(1, True)}


if __name__ == "__main__":
    draw = int(sys.argv[1]); members = sys.argv[2].split(",") if len(sys.argv) > 2 else NEW; picked = sys.argv[3].split(",") if len(sys.argv) > 3 else list(ARMS); path = Path(__file__).with_name("shape_scores") / f"blocks_{draw}.json"; t0 = time.time()
    for m in members:
        worlds, belief = toys.build(m, draw); reps = 64 if m == "luck_overcount" else {4: 512, 16: 64, 64: 16, 256: 4}[worlds[0].I]; rows = {}
        for k, w in enumerate(worlds):
            if hasattr(w, "top"): course(w, 1.0, R)
            seed = 1 + 1000 * k; lived = toys.live(w, RULES["perfect"], "exact", seed, reps); value = toys.solve(w, w.w[None], torch.zeros(1, dtype=torch.long, device=dev))[0].item(); know = w.N * (w.w @ (w.top if hasattr(w, "top") else agents.facts(w)["J"].diagonal())).item()
            for name in picked: rows.setdefault(name, []).append((lived - toys.live(w, {**RULES, **ARMS}[name], belief, seed, reps), value, know))
            w.cache.clear(); torch.cuda.empty_cache(); print(f"{m} {k}: {time.time() - t0:.0f}s", flush=True)
        out = json.loads(path.read_text()) if path.exists() else {}
        for name, y in rows.items(): l, b, know = torch.tensor(y).T; out[f"{m},{name}"] = dict(score=100 * (1 - l.sum() / b.sum()).item(), loss=l.tolist(), best=b.tolist(), ratio=(1 + l / (know - b)).tolist())
        path.write_text(json.dumps(out)); print(m + ": " + "  ".join(f"{n} {out[f'{m},{n}']['score']:.0f}" for n in rows), flush=True)

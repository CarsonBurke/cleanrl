"""The rules of BamdpBeliefOnly and BamdpPracticeCampaign, planned exactly, next to rules that look a fixed number of episodes ahead.

An agent's loss in an episode is what the best behaviour of that world earns in an episode (in `practice`: at any stage of practice) minus what it earns.
  scales      for each k the first episode of the best plan at discount 1 - 2^-k without a last episode; one is drawn per episode with chance proportional to
              share k / (its expected loss in this episode). Plans that lose nothing are always taken. Three sets of shares:
              scales_told   equal for k < K, 2^K > N. It is told a range for N, which the other two are not: an advantage.
              scales_slow   1 / ((k+1)(k+2))
              scales_block  scales k with 2^j <= k+1 < 2^(j+1) together 1 / ((j+1)(j+2)), split evenly (BamdpBeliefOnlyRate)
              The last two run over all k; k > 14 is played as k = 14, whose plan no longer differs from the limit in lives this short. "Without a last
              episode" is approximated: the plan sees at least `extra` episodes ahead (12 in practice, 6 in luck, 3 else) and then settles for ever; `extra=n` changes that and writes to rules_DRAW_n.json.
  campaign    a campaign may do anything after every history, or stop between episodes. Price: expected loss / chance of still running at the end of life.
              The agent follows a campaign of least price until it stops, then prices again. Prices are found on a grid, so the least is met within 10%.
  campaign2   the same with a small library: at most two episodes of anything, then stop or settle on one fixed behaviour to the end of life.
  ahead1..3   plan exactly for 1, 2 or 3 episodes, then settle on one fixed behaviour; planned again every episode. (ahead2 is two_ep_settle.)
  perfect     plans the whole life exactly from the belief it is handed: its loss is the belief's fault
On `practice` a fixed behaviour is one action for the rest of life with all it will come to pay. The older rules are given that long view too, but see only
what the next episode shows:
  thompson    draws a world every episode and does what is best there for the rest of life
  priced      pay of the next episode + price of the evidence it gives; stakes are over the rest of life. ceiling: scaled as in priced_to_ceiling
  one_loss    draws with chance proportional to 1 / (expected loss in the next episode), the target rule with one-episode plans;  greedy  best next episode

JUDGE, written before any of these rules or `practice` was run (2026-12-25):
 1. Worlds. `practice` is fit if in every instance learning is worth nothing in a life of one episode, the optimum is worth at least one practice, rules that see
    one episode ahead (priced, one_loss, greedy, ahead1) stay below 40 on `practice`, and at least one rule other than the optimum passes 80 there.
 2. Rules are scored on draws 4 and 5, 16 instances per member, which no rule has met before. Nothing in the scales rules, campaign, campaign2 is tuned.
 3. A rule is good on all worlds if every right-belief member (climb, clues_far, luck, practice, practice_linked, practice_probe) is >= 80 and every wrong-belief
    member (climb_wrong_prior, practice_wrong_prior, luck_overcount) is >= 60 and not more than 5 below never learning.
 4. A failure is explained only if single lives or a changed instance show the cause; otherwise it is called suspected.
 Expected: campaign and scales pass the right-belief members; campaign2 fails the practice instances whose sign shows after three practices or more; every rule here
 follows a wrong prior too far, since all of them plan with it."""
import json, math, sys, time
from pathlib import Path
import torch
import agents, toys
from solver import step, unique, dev, D
torch.cuda.set_per_process_memory_fraction(0.3); LAM, RHO, WIDE = 97, 1.1, 12; NEW = ("climb", "clues_far", "luck", "practice", "practice_linked", "practice_probe", "climb_wrong_prior", "practice_wrong_prior", "luck_overcount")


class Table:
    """Every (belief, state) reachable from some roots between two episode starts, as a graph on which rules are solved backwards."""
    def __init__(self, w, q, s, first, last):
        self.w, self.first, self.last, self.lay, self.at, self.brief = w, first, last, [], {}, False; H = w.H; top = w.top if hasattr(w, "top") else agents.facts(w)["J"].diagonal()
        for t in range(first * H, last * H + 1):
            key, one, inv = unique(w.key(q, s)); q, s = q[one], s[one]
            if self.lay: self.lay[-1][3] = inv
            if t % H == 0: self.at[t // H] = dict(key=key, top=q @ top, settle=settled(w, q, s, w.N - t // H) if t // H < w.N else None)
            if t == last * H: self.end = (q, s); self.far = lambda gamma, q=q, s=s: settled(w, q, s, None, gamma)[0]; break
            src, act, p, q2, s2 = [], [], [], [], []
            for rows in torch.arange(len(q), device=dev).split(2 ** 23 // w.I): a, b, c, d, e = step(w, q[rows], s[rows]); src.append(rows[a]); act.append(b); p.append(c); q2.append(d); s2.append(e)
            r = torch.cat([torch.einsum("ni,nia->na", q[x], w.R[:, s[x]].transpose(0, 1)) for x in torch.arange(len(q), device=dev).split(2 ** 20)]); self.lay.append([key, r, torch.cat(src) * w.A + torch.cat(act), None, torch.cat(p), s]); q, s = torch.cat(q2), torch.cat(s2)
            if (t + 1) % H == 0: s = w.start[s]

    def episode(self, e, v, pay=False):
        """Best value [node, column] at the start of episode e if its end is worth v [node, column]; the actions; and what the episode itself pays."""
        acts, own = [], torch.zeros_like(v)
        for t in reversed(range(e * self.w.H, (e + 1) * self.w.H)):
            key, r, at, inv, p, _ = self.lay[t - self.first * self.w.H]; n = len(r); out, act, got = [], torch.empty(n, v.shape[1], dtype=torch.int8, device=dev), []
            for c in range(0, v.shape[1], WIDE):
                Q = r.flatten()[:, None].expand(-1, len(v[0, c:c + WIDE])).clone().index_add_(0, at, p[:, None] * v[inv, c:c + WIDE]).view(n, self.w.A, -1); x, a = Q.max(1); out.append(x); act[:, c:c + WIDE] = a
                if pay: Q = r.flatten()[:, None].expand(-1, len(v[0, c:c + WIDE])).clone().index_add_(0, at, p[:, None] * own[inv, c:c + WIDE]).view(n, self.w.A, -1); got.append(Q.gather(1, a[:, None])[:, 0])
            v = torch.cat(out, 1); own = torch.cat(got, 1) if pay else v; acts.append(act)
        return v, acts[::-1], own

    def find(self, t, key):
        keys = self.at[t // self.w.H]["key"] if t == self.last * self.w.H else self.lay[t - self.first * self.w.H][0]; i = torch.searchsorted(keys, key).clamp_max(len(keys) - 1); return i, keys[i] == key


def course(w, gamma, n):
    """[n + 1, I, S, A] what doing one action for n more episodes pays, for `practice`."""
    if ("course", gamma) not in w.cache:
        nxt = w.P[0].argmax(-1); F = [torch.zeros_like(w.R) if gamma == 1 else w.R / (1 - gamma)]  # after 12 more practices nothing changes any more
        for _ in range(n): F.append(w.R + gamma * torch.stack([F[-1][:, nxt[:, a], a] for a in range(w.A)], 2))
        w.cache["course", gamma] = torch.stack(F) if gamma == 1 else F[-1]
    return w.cache["course", gamma]


def settled(w, q, s, n, gamma=1.0):
    """Best expected pay of one fixed behaviour for n episodes (or for ever, discounted), and which."""
    if hasattr(w, "top"): F = course(w, 1.0, w.N)[n] if n is not None else course(w, gamma, 12); return torch.cat([torch.einsum("ni,nia->na", a, F[:, b].transpose(0, 1)) for a, b in zip(q.split(2 ** 20), s.split(2 ** 20))]).max(1)
    v, k = (q @ agents.facts(w)["J"]).max(1); return v * (n if n is not None else 1 / (1 - gamma)), k


class Rule:
    """Keeps, per life, the table its belief is in and the column (discount, price) it follows. Tables are made for beliefs not met before."""
    def far(self, w): return 0
    def reach(self, w, e): return w.N + self.far(w)
    def __call__(self, o):
        w, m, e = o.w, o.mem, o.t // o.w.H; key = w.key(o.q, o.s)
        if o.t == 0: m.update(tabs=[], tab=torch.zeros_like(o.s), mode=torch.full_like(o.s, -1), fixed=torch.full_like(o.s, -1))
        if o.h == 0:
            m["tab"][:] = -1; m["tabs"] = [x for x in m["tabs"] if not x.brief]
            for again in (0, 1):
                for j, x in enumerate(m["tabs"]):
                    todo = m["tab"] < 0
                    if e >= x.first and todo.any(): m["tab"][todo & x.find(o.t, key)[1]] = j
                todo = m["tab"] < 0
                if not todo.any(): break
                _, one, _ = unique(key[todo]); q, s = o.q[todo][one], o.s[todo][one]
                if e == 0: x = self.table(w, q, s, e); self.solve(x); m["tabs"].append(x); continue
                last = self.reach(w, e); size = max(4, int(2e5 / math.comb(last - e + 4, 4)))  # beliefs no plan foresaw (overcounted): planned from in small groups, for this episode only
                for b, c in zip(q.split(size), s.split(size)): x = Table(w, b, c, e, last); x.brief, x.acts = True, {}; self.solve(x); del x.lay[w.H:]; x.at = {e: x.at[e]}; x.far = None; [setattr(x, k, {e: getattr(x, k)[e]}) for k in ("loss", "price", "choice", "cost", "what") if e in getattr(x, k, ())]; m["tabs"].append(x)
        a = torch.zeros_like(o.s)
        for j in m["tab"].unique().tolist():
            x = m["tabs"][j]; rows = (m["tab"] == j).nonzero()[:, 0]; i, ok = x.find(o.t, key[rows])
            if o.h == 0: self.start(o, x, e, i, rows)
            else: assert ok.all() or w.I == 4  # luck, overcounted: the episode is decided and every action the same
            a[rows] = x.acts[e, o.h][i, m["mode"][rows]].long()
        f = m["fixed"] >= 0
        if f.any(): a[f] = m["fixed"][f] if hasattr(w, "top") else agents.facts(w)["pi"][m["fixed"][f], o.h, o.s[f]]
        return a
    def table(self, w, q, s, e):
        name = ("table", e, len(q), w.key(q, s).sum().item()); far = w.N + self.far(w)
        if name not in w.cache or w.cache[name].last < far: w.cache[name] = Table(w, q, s, e, far)
        x = w.cache[name]; y = object.__new__(Table); y.__dict__.update(x.__dict__); y.acts = {}; return y
    def keep(self, x, e, acts, off=0):
        if x.brief and e > x.first: return
        for h, a in enumerate(acts): x.acts[e, h] = a if off == 0 else torch.cat([x.acts[e, h], a], 1)
    def start(self, o, x, e, i, rows): o.mem["mode"][rows] = 0


class Ahead(Rule):
    def __init__(self, d): self.d = d
    def reach(self, w, e): return min(w.N, e + self.d)
    def solve(self, x):
        N = x.w.N
        for e in range(x.first, x.first + 1 if x.brief else N):
            stop = min(N, e + self.d); v = x.at[stop]["settle"][0][:, None] if stop < N else torch.zeros(len(x.at[N]["key"]), 1, device=dev, dtype=D)
            for f in reversed(range(e, stop)): v, acts, _ = x.episode(f, v)
            x.at[e]["value"] = v; self.keep(x, e, acts)


class Scales(Rule):
    def __init__(self, shares): self.shares = shares
    def far(self, w): return EXTRA or (12 if hasattr(w, "top") else 6 if w.I == 4 else 3)
    def reach(self, w, e): return w.N + 3
    def weights(self, N):
        if self.shares == "told": K = math.ceil(math.log2(N + 1)); return torch.ones(K, device=dev, dtype=D) / K
        j = [int(math.log2(k + 1)) for k in range(15)]; v = [1 / ((k + 1) * (k + 2)) if self.shares == "slow" else 1 / (2 ** j[k] * (j[k] + 1) * (j[k] + 2)) for k in range(15)]; v[-1] += 1 - sum(v); return torch.tensor(v, device=dev, dtype=D)
    def solve(self, x):
        N = x.w.N; x.share = self.weights(N); g = 1 - 0.5 ** torch.arange(len(x.share), device=dev, dtype=D); v = torch.stack([x.far(y) for y in g.tolist()], 1); x.loss = {}
        for e in reversed(range(x.first, x.last)):
            v, acts, own = x.episode(e, g * v, True)
            if e < N: self.keep(x, e, acts); x.loss[e] = (x.at[e]["top"][:, None] - own).clamp_min(1e-9)
    def start(self, o, x, e, i, rows): o.mem["mode"][rows] = torch.multinomial(x.share / x.loss[e][i], 1, generator=o.gen)[:, 0]


class Campaign(Rule):
    """Column c stands for the price RHO^-c x (largest price). `go` is worth: chance of lasting x price - loss, 0 if stopped."""
    def __init__(self, small): self.small = small
    def solve(self, x):
        N, last = x.w.N, x.last; assert last >= N; left = lambda e: (N - e) * 1.0; tops = x.at; most = max((left(e) * tops[e]["top"] - tops[e]["settle"][0]).max().item() for e in range(x.first, N)) * 1.01 + 1e-6
        lam = x.w.cache.setdefault("lam", most * RHO ** -torch.arange(LAM, device=dev, dtype=D)); x.price, x.choice = {}, {}; end = lam.expand(len(tops[N]["key"]), -1); x.lam = lam
        calm = lambda e: tops[e]["settle"][0][:, None] - left(e) * tops[e]["top"][:, None] + lam if e < N else end  # settle now, to the end of life
        v = end; v1 = end
        for e in reversed(range(x.first, N)):
            top = tops[e]["top"][:, None]
            if not self.small: go, acts, _ = x.episode(e, v); go = go - top; self.keep(x, e, acts); x.choice[e] = (go > 1e-9)[None]; v = go.clamp_min(0); best = go
            else:  # v0: no free episode left; v1: one left; at a start: two left
                v0 = calm(e + 1).clamp_min(0) if e + 1 < N else end; one, acts1, _ = x.episode(e, v0); two, acts2, _ = x.episode(e, v1); one, two, quiet = one - top, two - top, calm(e); self.keep(x, e, acts1); self.keep(x, e, acts2, 1)
                # what to do with 0, 1, 2 free episodes left: 0 stop, 1 settle, 2 go on
                x.choice[e] = torch.stack([torch.where(quiet > 1e-9, 1, 0), torch.where(torch.maximum(one, quiet) > 1e-9, torch.where(one > quiet + 1e-9, 2, 1), 0), torch.where(two > quiet + 1e-9, 2, 1)]).to(torch.int8); v1 = torch.maximum(one, quiet).clamp_min(0); best = torch.maximum(two, quiet)
            x.price[e] = ((best > 1e-9).sum(1) - 1).clamp_min(0)  # best falls with the price, so this is the least price at which starting is worth it
    def start(self, o, x, e, i, rows):
        m = o.mem; m.setdefault("col", torch.full_like(o.s, -1)); m.setdefault("free", torch.zeros_like(o.s)); m.setdefault("log", []); col, free, fixed = m["col"][rows], m["free"][rows], m["fixed"][rows]; ch = x.choice[e]
        if not self.small: stop = (col < 0) | ~ch[0][i, col.clamp_min(0)]; col = torch.where(stop, x.price[e][i], col); m["col"][rows] = m["mode"][rows] = col; m["log"].append((e, rows, stop, x.lam[col])); return
        do = torch.where(col < 0, 0, ch[free, i, col.clamp_min(0)].long()); do = torch.where(fixed >= 0, 1, do); stop = (do == 0) & (fixed < 0); col = torch.where(stop, x.price[e][i], col); free = torch.where(stop, 2, free); do = torch.where(stop, ch[2][i, col].long(), do)
        m["fixed"][rows] = torch.where((do == 1) & (fixed < 0), x.at[e]["settle"][1][i], fixed); m["mode"][rows] = col + LAM * (free == 2); m["free"][rows] = free - (do == 2).long(); m["col"][rows] = col; m["log"].append((e, rows, stop, x.lam[col]))


class Perfect(Rule):
    def solve(self, x):
        v = torch.zeros(len(x.at[x.w.N]["key"]), 1, device=dev, dtype=D) if x.last == x.w.N else None; assert x.last >= x.w.N; v = torch.zeros(len(x.at[x.w.N]["key"]), 1, device=dev, dtype=D)
        for e in reversed(range(x.first, x.w.N)): v, acts, _ = x.episode(e, v); self.keep(x, e, acts); x.at[e]["best"] = v[:, 0]


def long_view(name):
    """The older rules on `practice`."""
    def act(o):
        w, n, q, s = o.w, o.left, o.q, o.s; L = course(w, 1.0, w.N)[n][:, s].transpose(0, 1); pay = torch.einsum("bi,iba->ba", q, w.R[:, s]); row = torch.arange(len(s), device=dev)  # L [B, I, A]
        if name == "greedy": return pay.argmax(1)
        if name == "thompson": return L[row, torch.multinomial(q, 1, generator=o.gen)[:, 0]].argmax(1)
        if name == "one_loss": return torch.multinomial(1 / ((q @ w.top)[:, None] - pay).clamp_min(1e-9), 1, generator=o.gen)[:, 0]
        best = L.argmax(2); reg = (L.amax(2)[:, :, None] - L.gather(2, best[:, None].expand(-1, w.I, -1))).clamp_min(0); R = w.R[:, s].transpose(0, 1); tell = ((R[:, :, None] - R[:, None]).abs() > 1e-9).to(D); x = torch.einsum("bi,bij,bija,bj->ba", q, reg, tell, q)
        if name == "ceiling": got = x.gather(1, (pay + x).argmax(1, keepdim=True)); top = (q * L.amax(2)).sum(1) - torch.einsum("bi,bia->ba", q, L).amax(1); x = x * (top[:, None] / got.clamp_min(1e-12)).clamp(max=1)
        return (pay + x).argmax(1)
    return act


OLD = {"thompson": agents.thompson, "priced": agents.ALL["priced_evidence"], "ceiling": agents.LATER["priced_to_ceiling"], "one_ep_draw": agents.ALL["one_ep_draw"]}
RULES = {"perfect": Perfect(), "scales_told": Scales("told"), "scales_slow": Scales("slow"), "scales_block": Scales("block"), "campaign": Campaign(False), "campaign2": Campaign(True), "ahead1": Ahead(1), "ahead2": Ahead(2), "ahead3": Ahead(3)}


EXTRA = next((int(a[6:]) for a in sys.argv if a.startswith("extra=")), None)


def rules(member):
    if EXTRA: return {k: v for k, v in RULES.items() if k.startswith("scales")}
    return {**RULES, **({k: long_view(k) for k in ("greedy", "thompson", "one_loss", "priced", "ceiling")} if member.startswith("practice") else OLD)}


def main():
    draw = int(sys.argv[1]); members = sys.argv[2].split(",") if len(sys.argv) > 2 else NEW; path = Path(__file__).with_name("shape_scores") / f"rules_{draw}{f'_{EXTRA}' if EXTRA else ''}.json"; out = json.loads(path.read_text()) if path.exists() else {}; t0 = time.time()
    for m in members:
        worlds, belief = toys.build(m, draw); reps = 64 if m == "luck_overcount" else {4: 512, 16: 64, 64: 16, 256: 4}[worlds[0].I]; rows = {}
        for k, w in enumerate(worlds):
            seed = 1 + 1000 * k; best = RULES["perfect"]; lived = toys.live(w, best, "exact", seed, reps); root = next(v for n, v in w.cache.items() if n[0] == "table" and n[1] == 0); z = torch.zeros(1, dtype=torch.long, device=dev)
            value = toys.solve(w, w.w[None], z)[0].item(); size = sum(len(x[0]) for x in root.lay); print(f"{m} {k}: optimum {value:.3f} lived {lived:.3f}, {size} nodes, {time.time() - t0:.0f}s " + (json.dumps(w.info) if hasattr(w, "info") else ""), flush=True)
            know = w.N * (w.w @ (w.top if hasattr(w, "top") else agents.facts(w)["J"].diagonal())).item()  # pay of an agent that knows the world
            for name, act in rules(m).items(): rows.setdefault(name, []).append((lived - toys.live(w, act, belief, seed, reps), value, know))
            w.cache.clear(); torch.cuda.empty_cache()
        for name, x in rows.items(): l, b, know = torch.tensor(x).T; share = 1 - l.sum() / b.sum(); out[f"{m},{name}"] = dict(score=100 * share.item(), se=100 * ((l - (1 - share) * b).std() / b.mean() / len(b) ** 0.5).item(), loss=l.tolist(), best=b.tolist(), ratio=(1 + l / (know - b)).tolist())
        path.write_text(json.dumps(out)); print(m + ", score (standard error) and largest ratio of its loss against knowing the world to the optimum's: " + "  ".join(f"{n} {out[f'{m},{n}']['score']:.1f} ({out[f'{m},{n}']['se']:.1f}) x{max(out[f'{m},{n}']['ratio']):.1f}" for n in rows) + f"  {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__": main()

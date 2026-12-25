"""Mechanisms behind the scores of rules.py, on its draws 4 and 5 where 16 instances are needed. Predictions, written before the first run:
  signs   `practice` with every sign after 2, 3 or 4 practices, all else equal. A rule that plans d episodes needs the sign within d: ahead2 and campaign2 >= 80 at 2 and
          <= 10 at 3 and 4; ahead3 >= 80 at 3 and <= 10 at 4. If so, their failure on `practice` is the length of the stretch and nothing else.
  scales  the scales rules draw a new time scale every episode. fixed_k keeps scale k for life. If some fixed scale is >= 80 on `practice` and `luck`, the plans are
          good enough and the drawing is what loses. `kept` draws as scales_told does but keeps a drawn plan until the belief changes.
  Second run, written after reading the first (there campaign2 reached only 67 with signs after 2, and `kept` 7 on `practice`: a kept safe plan never changes the belief):
  loose   campaign2 settles for the rest of life. campaign2_loose prices again after every episode of settling. If never looking back is what costs campaign2, it is >= 95
          with signs after 2 and >= 80 on luck_overcount.
  long    fixed_k for k past the length of life, 30 episodes = scale 5. If plans for longer lives than there are do harm, fixed_14 is at least 10 below fixed_4 on `practice`.
  bonus   what the shape `lai` of gauss.py and shapes.py does. Prediction: on `clue` it never takes a probe. On `climb`: no prediction.
  lives   the lives of some rules, episode by episode, in the likeliest world with a skill worth practising. No prediction."""
import json, math, sys, time
import torch
import toys
from rules import RULES, Scales, long_view, dev, D


class Fixed(Scales):
    def __init__(self, k, shares="told"): super().__init__(shares); self.k = k
    def start(self, o, x, e, i, rows): o.mem["mode"][rows] = min(self.k, len(x.share) - 1)


class Kept(Scales):
    """A drawn plan is kept while the belief about the world stays the same, whatever has been practised."""
    def start(self, o, x, e, i, rows):
        m = o.mem; old = m.get("mode"); new = torch.multinomial(x.share / x.loss[e][i], 1, generator=o.gen)[:, 0]
        if "q" in m: same = ((o.q[rows] - m["q"][rows]).abs().amax(1) < 1e-9) & (e > 0); new = torch.where(same, old[rows], new)
        else: m["q"] = torch.zeros_like(o.q)
        m["q"][rows] = o.q[rows]; old[rows] = new


class Loose(type(RULES["campaign2"])):
    def start(self, o, x, e, i, rows):
        m = o.mem
        if "col" in m: back = rows[m["fixed"][rows] >= 0]; m["fixed"][back] = -1; m["col"][back] = -1
        super().start(o, x, e, i, rows)


def table(tag, member, rules, **change):
    lost, best = {n: [] for n in rules}, []
    for draw in (4, 5):
        worlds, belief = toys.build(member, draw, **change); reps = 64 if member == "luck_overcount" else {4: 512, 16: 64}[worlds[0].I]
        for k, w in enumerate(worlds):
            top = toys.live(w, RULES["perfect"], "exact", 1 + 1000 * k, reps); best.append(toys.solve(w, w.w[None], torch.zeros(1, dtype=torch.long, device=dev))[0].item())
            for n, act in rules.items(): lost[n].append(top - toys.live(w, act, belief, 1 + 1000 * k, reps))
            w.cache.clear(); torch.cuda.empty_cache()
    b = torch.tensor(best); out = []
    for n, l in lost.items(): l = torch.tensor(l); s = 1 - l.sum() / b.sum(); out.append(f"{n} {100 * s:.0f} ({100 * ((l - (1 - s) * b).std() / b.mean() / len(b) ** 0.5):.0f})")
    print(f"{tag}: " + "  ".join(out) + f"  [{time.time() - t0:.0f}s]", flush=True)


def lives(member, names, draw=4):
    worlds, belief = toys.build(member, draw)
    for k, w in enumerate(worlds[:4]):
        # the likeliest world that has exactly one good skill, or the likeliest in which the optimum differs from never learning
        info = w.info; word = {a: "safe" if x == 4 else "drill/test" if x == 5 else "ABCD"[x] for a, x in enumerate(info["order"])}; one = [i for i in range(w.I) if bin(i).count("1") == 1]; i = max(one, key=lambda i: w.w[i].item() * w.top[i].item()); good = "".join("ABCD"[b] for b in range(4) if i >> 3 - b & 1)
        print(f"{member} {k}: signs after {info['show']}, pays from {info['full']}, odds {info['lead']}, gains {info['gain']}; world: only {good} is good")
        for n in names:
            seen = []; f = RULES[n] if n in RULES else long_view(n); toys.live(w, lambda o: seen.append(a := f(o)) or a, belief, 1 + 1000 * k, 1); print(f"   {n:12s} " + " ".join(word[a[i].item()] for a in seen))
        w.cache.clear()


if __name__ == "__main__":
    t0 = time.time(); what = sys.argv[1]
    if what == "signs":
        for m in (2, 3, 4): table(f"signs after {m}", "practice", {n: RULES[n] for n in ("ahead1", "ahead2", "ahead3", "campaign2", "scales_told", "scales_block")}, signs=m)
    if what == "scales":
        for m in ("practice", "luck"): table(m, m, {**{f"fixed_{k}": Fixed(k) for k in range(5)}, "kept": Kept("told"), "scales_told": RULES["scales_told"]})
    if what == "loose":
        two = {"campaign2": RULES["campaign2"], "campaign2_loose": Loose(True)}
        table("signs after 2", "practice", two, signs=2)
        for m in ("practice", "luck", "luck_overcount", "practice_wrong_prior"): table(m, m, two)
    if what == "long":
        for m in ("practice", "luck"): table(m, m, {f"fixed_{k}": Fixed(k, "block") for k in (3, 4, 5, 6, 8, 14)})
    if what == "bonus":
        from gauss import Sim, world
        from shapes import shape
        for k in range(4):
            sim = Sim(world("clue", k, 1), 512); took = torch.zeros(3, 5, device=dev); pick = sim.choose
            def note(rule, c, m, P, s, *rest): a = pick(rule, c, m, P, s, *rest); hub = s == 0; took.index_put_((torch.arange(3, device=dev).repeat_interleave(len(s) // 12).repeat(4)[hub], a[hub]), torch.ones(int(hub.sum()), device=dev), accumulate=True); return a
            sim.choose = note; sim.live("lai", (16, 32, 64), 0.0); print(f"clue {k}: choices at the hub, all beliefs; home, probe 1, probe 2, idle probe, leap: " + "  ".join(f"kappa {c}: {x.long().tolist()}" for c, x in zip((16, 32, 64), took)), flush=True)
        for k, w in enumerate(toys.build("climb", 1)[0][:4]):
            for name, act in (("lai 64", shape("lai", 64, 0.0)), ("var 4", shape("var", 4, 0.0)), ("optimum", toys.optimal)):
                seen, pay = [], []; keep = lambda o, act=act: (seen.append(o.s.clone()), toys.optimal(o, o.q) if act is toys.optimal else act(o))[1]; total = toys.live(w, keep, "exact", 1, 1); x = torch.stack(seen, 1); one = torch.nn.functional.one_hot(x, w.S)
                print(f"climb {k} {name:8s} return {total:6.2f}; distinct states met by the end of episodes 1..: " + " ".join(f"{((one[:, :(e + 1) * w.H].amax(1).sum(1)) * w.w).sum():.1f}" for e in range(w.N)) + "; pay per episode " + " ".join(f"{(w.w * sum(w.R[torch.arange(w.I), x[:, t], 0] for t in range(e * w.H, (e + 1) * w.H))).sum():.2f}" for e in range(w.N)), flush=True)
    if what == "lives":
        lives("practice", ("perfect", "campaign2", "ahead2", "scales_told", "scales_block", "thompson", "one_loss", "priced")); lives("practice_probe", ("perfect", "scales_told", "priced", "thompson")); lives("practice_wrong_prior", ("perfect", "campaign2"))

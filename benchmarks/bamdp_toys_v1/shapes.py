"""The bonus shapes of gauss.py carried over to the suite's finite beliefs. The judge criteria are at the top of gauss.py.

Plans in the average world of a frozen belief q; b = sqrt(2 log(1 + episodes left after this one)).
  var    c kappa I(s, a), kappa = C sqrt(N / 54): I is the information one try of (s, a) gives about the hypothesis, which is what phi'P phi / 2
         stands for in the proved rule; the entropy of the prior takes the place of both d and J; C is the most an episode can pay. Values are
         clipped to the best any hypothesis can still pay in the episode.
  plan   c b times the spread over hypotheses of the value of the plan, each hypothesis followed through the whole plan
  step   c b times the spread over hypotheses of one backup, added up along the plan
  lai    sqrt(Var F (exp x - 1)) with x as in gauss.py and width = 2 I(s, a); F = pay + value of the next state in the average world
  cap    the smaller of var at c = 1 and step at c;  none  no bonus
Planning again: r0 at every step; r.5 at episode starts and once KL(belief now | frozen belief) reaches 0.25, the same information as 0.5 in log det P."""
import json, math, sys, time
from pathlib import Path
import torch
import toys
from agents import average, facts
from solver import dev, D, unique
SCALES = (1 / 16, 1 / 8, 1 / 4, 1 / 2, 1, 2, 4); CELLS = ("climb", "clues", "luck", "climb_wrong_prior", "luck_overcount")


def extra(w):
    c = facts(w)
    if "most" in c: return c
    info = torch.zeros(w.S, w.lik.shape[1], w.A, device=dev, dtype=D)
    for a in range(w.A): info[..., a] = (w.act == a) & (w.lik.sum(-1) > 0)
    c["sel"] = info; v = torch.zeros(w.I, w.S, device=dev, dtype=D); most = [v.amax(0)]
    for _ in range(w.H): v = (w.R + torch.einsum("isat,it->isa", w.P, v)).amax(-1); most.append(v.amax(0))
    c["most"] = torch.stack(most); c["C"] = most[-1][0].item(); return c


def information(w, q):
    """Mutual information [B, S, A] between the hypothesis and what one try of (s, a) shows."""
    c = extra(w); h = lambda p: -p * p.clamp_min(1e-300).log(); mean = torch.einsum("bi,ski->bsk", q, w.lik)
    return torch.einsum("bsk,ska->bsa", h(mean) - torch.einsum("bi,ski->bsk", q, h(w.lik)), c["sel"]).clamp_min(0)


def shape(rule, scale, r):
    def plan(o, q, s):
        w = o.w; c = extra(w); row = torch.arange(len(s), device=dev); out = []
        if rule == "none": return average(w, q, h=o.h)[row, s]
        beta = scale * math.sqrt(2 * math.log(o.left)); kappa = c["C"] * math.sqrt(w.N / 54)
        for q, s in zip(q.split(64), s.split(64)):
            B = len(q); P, R = torch.einsum("bi,isat->bsat", q, w.P), torch.einsum("bi,isa->bsa", q, w.R); var = kappa * information(w, q) if rule in ("var", "cap") else 0; wid = 2 * information(w, q) if rule == "lai" else 0; x = 2 * torch.log1p((w.N * w.H - o.t) * wid / scale) * wid if rule == "lai" else 0; R2 = torch.einsum("bi,isa->bsa", q, w.R ** 2)
            sd = lambda x: (torch.einsum("bi,bisa->bsa", q, x * x) - torch.einsum("bi,bisa->bsa", q, x) ** 2).clamp_min(0).sqrt()
            v, own = torch.zeros(B, w.S, device=dev, dtype=D), torch.zeros(B, w.I, w.S, device=dev, dtype=D)
            for left in range(1, w.H - o.h + 1):
                Q = R + torch.einsum("bsat,bt->bsa", P, v)
                if rule == "plan":
                    each = w.R + torch.einsum("isat,bit->bisa", w.P, own); a = (Q + beta * sd(each)).argmax(-1, keepdim=True)
                    v = Q.gather(2, a)[..., 0]; own = each.gather(3, a[:, None].expand(-1, w.I, -1, -1))[..., 0]; continue
                if rule == "lai": cross = torch.einsum("bi,isa,isat,bt->bsa", q, w.R, w.P, v); F2 = R2 + 2 * cross + torch.einsum("bsat,bt->bsa", P, v * v); Q = Q + (F2 - Q * Q).clamp_min(0).sqrt() * torch.expm1(x.clamp_max(50)).sqrt(); a = Q.argmax(-1, keepdim=True); v = torch.minimum(Q.amax(-1), c["most"][left]); continue
                step = beta * sd(w.R + torch.einsum("isat,bt->bisa", w.P, v)) if rule != "var" else 0
                Q = Q + (scale * var if rule == "var" else step if rule == "step" else torch.minimum(var, step)); a = Q.argmax(-1, keepdim=True); v = torch.minimum(Q.amax(-1), c["most"][left])
            out.append(a[torch.arange(B, device=dev), s, 0])
        return torch.cat(out)

    def act(o):
        now = o.q
        if o.h and r:
            old = o.mem["q"]; kl = (o.q * (o.q.clamp_min(1e-300).log() - old.clamp_min(1e-300).log())).sum(1); now = torch.where((kl >= r / 2)[:, None], o.q, old)
        o.mem["q"] = now; _, first, inv = unique(o.w.key(now, o.s)); return plan(o, now[first], o.s[first])[inv]
    return act


if __name__ == "__main__":
    torch.cuda.set_per_process_memory_fraction(0.25); draw, t0, out = int(sys.argv[1]), time.time(), json.loads(path.read_text()) if (path := Path(__file__).with_name("shape_scores") / f"shapes_{sys.argv[1]}.json").exists() else {}; suite = {m: toys.build(m, draw) for m in CELLS}
    picked = {a.split("=")[0]: tuple(float(x) for x in a.split("=")[1].split(",")) for a in sys.argv[2:]}  # e.g. `shapes.py 1 var=4,1`: only these; results are added to the file
    for r in (0.0, 0.5):
        for rule in ("none", *(picked or ("var", "plan", "step", "cap", "lai"))):
            for c in (1,) if rule == "none" else picked.get(rule, (16, 32, 64) if rule == "lai" else SCALES + ((8, 16) if rule == "var" else ())):
                for m in CELLS: a, b, loss = toys.score(shape(rule, c, r), suite[m]); out[f"{m},{r},{rule},{c}"] = [a, b, loss.tolist()]
                print(f"r{r} {rule:5s} {c:<7} " + " ".join(f"{out[f'{m},{r},{rule},{c}'][0]:7.1f}" for m in CELLS) + f"  {time.time() - t0:.0f}s", flush=True)
                path.write_text(json.dumps(out))

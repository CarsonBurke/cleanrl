# How far from the Bayes-optimal agent is the rule "climb pay plus the worth of the row", on a body small enough to solve?
# One act a turn, pay theta a - a^2/2 + noise(v), theta ~ N(0,1). An act of size a reads theta with precision a^2/v; a = 0 reads nothing. Belief (m, p), C = 1/p.
# Expected loss a turn to knowing theta: (m - a)^2/2 + C/2. best = exact backward recursion over (m, p, turns left) on a grid. Every rule is then valued exactly in the same grid.
# Rules climb -(m - a)^2/2 + a^2 Om/(v + a^2 C), Om = worth of information over the h turns left, under one of three beliefs about what later rows bring:
#   lived   the mean rate of the past, Om = h / (2 p (p + h F)), F = (p - 1)/turns lived: what td7_two_acts uses
#   own     the rate of the very act weighed, F = a^2/v
#   reply   the rate of acts that follow what theta turns out to be, F = E theta^2/v = (m^2 + C)/v: closed form, nothing about the past
#   settled the rate of the act the rule itself settles on, F = a*^2/v with a* the best act given F: later rows bring what rows bring now
#   exact   Om = E[C^2/2 + Om(next)] under the rule itself (Astra's backup)
# and: pay (a = m), spread (a = m +- sqrt C), Thompson (a ~ N(m, C)).
import sys, numpy as np, torch
sys.path.insert(0, ".")
from cleanrl.shared.runtime import configure_runtime
configure_runtime(); dev = "cuda"; f = dict(device=dev, dtype=torch.float64)
M, P, LIVES = 121, 121, [int(x) for x in sys.argv[2:]]
x, w = np.polynomial.hermite_e.hermegauss(15); x, w = torch.tensor(x, **f), torch.tensor(w / w.sum(), **f)
u = torch.linspace(0, 1, M, **f); mg = 5 * u**1.5; lp = torch.linspace(0, float(np.log(3e4)), P, **f); pg = lp.exp()  # belief is symmetric in m
m, p = torch.meshgrid(mg, pg, indexing="ij"); C = 1 / p
half = torch.cat([torch.linspace(0, .3, 31, **f), torch.linspace(.32, 1, 35, **f), torch.linspace(1.05, 3, 40, **f)]); offs = torch.cat([-half[1:].flip(0), half])

def table(v, acts):  # where every act leads: indices and weights of the next beliefs. acts (M, P, A)
    p2 = p[..., None] + acts**2 / v; C2 = 1 / p2; sd = (C[..., None] - C2).clamp(min=0).sqrt()
    m2 = (m[..., None, None] + sd[..., None] * x).abs().clamp(max=5)
    i = (m2 / 5) ** (2 / 3) * (M - 1); i0 = i.long().clamp(max=M - 2); g = (m2 - mg[i0]) / (mg[i0 + 1] - mg[i0])
    j = p2.log().clamp(max=lp[-1]) / lp[1]; j0 = j.long().clamp(max=P - 2); k = (j - j0)[..., None]; j0 = j0[..., None].expand_as(i0)
    return i0 * P + j0, g, k
def ahead(W, t):
    at, g, k = t; W = W.reshape(-1)
    return (((W[at] * (1 - g) + W[at + P] * g) * (1 - k) + (W[at + 1] * (1 - g) + W[at + P + 1] * g) * k) * w).sum(-1)

for v in (float(sys.argv[1]),):
    grid = m[..., None] + offs; T0 = table(v, grid); now = offs**2 / 2 + C[..., None] / 2; pick = lambda Q, a: Q.gather(2, a[..., None])[..., 0]
    a2 = grid**2; zero = lambda: torch.zeros(M, P, **f); bayes = torch.stack([(-(offs**2) / 2 * p_).exp() for p_ in pg]).expand(M, -1, -1)
    gap = torch.gradient(offs)[0]; bayes = bayes * gap; bayes = bayes / bayes.sum(-1, keepdim=True)
    side = (offs - (C.sqrt())[..., None]).abs().argmin(-1)
    for life in LIVES:
        W = {k: zero() for k in ("best", "pay", "lived", "own", "reply", "settled", "exact", "spread", "Thompson")}; Om = zero(); first = {}
        for h in range(1, life + 1):
            left, t = h - 1, life - h  # turns after this one, turns lived
            cost = {k: now + ahead(x_, T0) for k, x_ in W.items()}
            score = lambda om: (-(offs**2) / 2 + a2 * om / (v + a2 * C[..., None])).argmax(-1)
            F = (p - 1) / max(t, 1)
            low, high = m.clone(), m + 3
            for _ in range(8):  # the more later rows bring, the less this one is worth: one crossing
                mid = (low + high) / 2
                over = offs[score((left / (2 * p * (p + left * mid**2 / v)))[..., None])].abs() + m > mid
                low, high = torch.where(over, mid, low), torch.where(over, high, mid)
            act = dict(settled=(offs - ((low + high) / 2 - m)[..., None]).abs().argmin(-1), best=cost["best"].argmin(-1), pay=torch.full((M, P), len(offs) // 2, device=dev), spread=side, lived=score((left / (2 * p * (p + left * F)))[..., None]),
                       reply=score((left / (2 * p * (p + left * (m**2 + C) / v)))[..., None]), own=score(left / (2 * p[..., None] * (p[..., None] + left * a2 / v))), exact=score(Om[..., None]))
            W = {k: pick(cost[k], act[k]) if k in act else (cost[k] * bayes).sum(-1) for k in W}
            Om = pick(C[..., None] ** 2 / 2 + ahead(Om, T0), act["exact"])
        s = {k: x_[0, 0].item() for k, x_ in W.items()}
        print(f"noise {v:g} life {life}: best {s['best']:.3f} | times best: " + ", ".join(f"{k} {y / s['best']:.3f}" for k, y in s.items() if k != "best") + " | first act " + ", ".join(f"{k} {abs(grid[0, 0, act[k][0, 0]].item()):.2f}" for k in ("best", "lived", "own", "reply", "settled", "exact")), flush=True)

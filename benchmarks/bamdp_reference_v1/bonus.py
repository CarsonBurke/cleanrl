"""Can the value of learning be written as one reward that an ordinary RL learner could maximise?

Same setting as multistep.py: hidden world among I hypotheses, exact posterior p, N episodes of H steps. Here every agent updates its belief
and re-plans at every step. For little evidence, the gain from telling i from j is regret(i, j) * KL, once per remaining episode, so

  bonus(s, a) = c * n * sum_ij p_i p_j regret(i, j) (1 - exp(-KL_sa(i || j))),   regret(i, j) = loss in world i from acting as if in j

is already in units of reward (c = 1 is the derived scale, not a tuned one). Agents:
  weighted    best policy for expected reward + bonus in the average world. One policy, one reward.
  weighted_x  c = 0.1 or 10, to see how much the derived scale matters
  disagree_x  the same with regret(i, j) = x: curiosity that does not ask whether the answer matters
  greedy      c = 0        psrl  optimal policy of one draw per episode
  aim_step    the plan rule of multistep.py re-chosen every step, evidence behaviours paid reward_i + the bonus of world i
Worlds: treasure, sign (multistep.py), tv (sign plus a cell that shows one of 4 irrelevant patterns), random.
"""
import json, sys
from pathlib import Path
import torch, torch.nn.functional as F
dev, M = "cuda", 384; WORLD = sys.argv[1]; torch.manual_seed(1)


def grid(sign, tv):
    L = 5; goals = [c for c in range(25) if c // 5 + c % 5 >= 4 and not (sign and c == 20) and not (tv and c == 4)]; G, V = len(goals), 4 if tv else 1; I, S = G * V, 25 + G + V
    P, R = torch.zeros(I, S, 4, S), torch.zeros(I, S, 4)
    for i in range(I):
        g, v = goals[i // V], i % V
        for s in range(S):
            for a, (dx, dy) in enumerate(((0, 1), (0, -1), (1, 0), (-1, 0))):
                c = s if s < 25 else 20 if s < 25 + G else 4
                t = min(max(c // L + dx, 0), L - 1) * L + min(max(c % L + dy, 0), L - 1)
                if s == g: t = g
                P[i, s, a, 25 + i // V if sign and t == 20 else 25 + G + v if tv and t == 4 else t] = 1; R[i, s, a] = float(s == g)
    return P, R


def rand(I=64, S=8, A=3): return torch.distributions.Dirichlet(torch.full((S,), 0.3)).sample((I, S, A)), torch.distributions.Beta(0.2, 0.8).sample((I, S, A))


P, R = {"treasure": lambda: grid(0, 0), "sign": lambda: grid(1, 0), "tv": lambda: grid(1, 1), "random": rand}[WORLD](); P, R, H = P.to(dev), R.to(dev), 10
I, S, A, _ = P.shape; Pe = (P + 1e-4 / S) / (1 + 1e-4); lp = Pe.log(); Rc = R.clamp(1e-4, 1 - 1e-4); lr, lr1 = Rc.log(), (1 - Rc).log()
KL = ((torch.einsum("isat,isat->isa", Pe, lp) + Rc * lr + (1 - Rc) * lr1)[:, None] - torch.einsum("isat,jsat->ijsa", Pe, lp) - torch.einsum("isa,jsa->ijsa", Rc, lr) - torch.einsum("isa,jsa->ijsa", 1 - Rc, lr1)).clamp(0, 20); TELL = 1 - torch.exp(-KL)


def solve(P, R):
    """Best policy [B, H, S] of each MDP in a batch."""
    v = torch.zeros(P.shape[0], S, device=dev); pi = []
    for _ in range(H): v, a = (R + torch.einsum("bsat,bt->bsa", P, v)).max(-1); pi.append(a)
    return torch.stack(pi[::-1], 1)


def score(pol, X, s, h):
    """Expected sum of each X[..., i, s, a] from state s at step h for policies [B, K, H, S] in every world: list of [B, I, K, ...]."""
    B, K = pol.shape[:2]; d = F.one_hot(s, S).float()[:, None, None].expand(B, I, K, S); v = 0; hot = F.one_hot(pol, A).float()
    for t in range(h, H): da = d[..., None] * hot[:, None, :, t]; v = v + da; d = torch.einsum("biksa,isat->bikt", da, P)
    return torch.einsum("biksa,isa->bik", v, R), torch.einsum("biksa,ijsa->bikj", v, KL)


best = solve(P, R); J0, D0 = (x[0] for x in score(best[None], None, torch.zeros(1, dtype=torch.long, device=dev), 0)); top = J0.diagonal(); regret = (top[:, None] - J0).clamp_min(0)


def act(kind, c, q, s, h, n):
    """Actions for beliefs q [B, I] in states s, step h of the current episode, n episodes left counting this one."""
    B = len(q); b = torch.arange(B, device=dev)
    if kind != "aim_step":
        w = regret if kind == "weighted" else torch.full_like(regret, 1.0); extra = c * n * torch.einsum("bi,bj,ij,ijsa->bsa", q, q, w, TELL)
        return solve(torch.einsum("bi,isat->bsat", q, P), torch.einsum("bi,isa->bsa", q, R) + extra)[b, h, s]
    own = solve(P.repeat(B, 1, 1, 1), (R + n * torch.einsum("bj,ij,ijsa->bisa", q, regret, TELL)).flatten(0, 1)).view(B, I, H, S); pol = torch.cat([best.expand(B, -1, -1, -1), own], 1); zero = torch.zeros_like(s)
    J1, D1 = score(pol, None, s, h); J, D = score(pol, None, zero, 0); lq = q.clamp_min(1e-30).log(); val = None
    for m in (1, 2, 4, 8, 16):
        if m > n: break
        post = torch.softmax(lq[:, None, None] - D1 - (m - 1) * D, -1); after = J.gather(2, torch.einsum("bikj,bjc->bikc", post, J).argmax(-1)); v = torch.einsum("bi,bik->bk", q, J1 + (m - 1) * J + (n - m) * after); val = v if val is None else torch.maximum(val, v)
    return pol[b, val.argmax(1), h, s]


def run(N, kind, c=1.0):
    true = torch.arange(M, device=dev) * 7919 % I; row = torch.arange(M, device=dev); logp = torch.zeros(M, I, device=dev); g = torch.Generator(dev).manual_seed(3); ret = torch.zeros(M, device=dev); curve = []
    for e in range(N):
        s = torch.zeros(M, dtype=torch.long, device=dev); got = torch.zeros(M, device=dev); draw = torch.multinomial(torch.softmax(logp, 1), 1, generator=g)[:, 0]
        for h in range(H):
            p = torch.softmax(logp, 1); known = p.amax(1) > 1 - 1e-5; a = best[draw if kind == "psrl" else p.argmax(1), h, s]
            if kind != "psrl" and not known.all():
                todo = (~known).nonzero()[:, 0]; key = torch.cat([(logp[todo] * 1e3).round(), s[todo, None]], 1); u, inv = torch.unique(key, dim=0, return_inverse=True); first = torch.full((len(u),), len(todo), device=dev).scatter_reduce(0, inv, torch.arange(len(todo), device=dev), "amin")
                a[todo] = torch.cat([act(kind, c, p[f], s[f], h, N - e) for f in todo[first].split(24 if kind == "aim_step" else 256)])[inv]
            r = torch.bernoulli(R[true, s, a], generator=g); s2 = torch.multinomial(P[true, s, a], 1, generator=g)[:, 0]; got += R[true, s, a]
            logp += lp[:, s, a, s2].T + torch.where(r[:, None] > 0, lr[:, s, a].T, lr1[:, s, a].T); logp = (logp - logp.amax(1, keepdim=True)).clamp_min(-60); s = s2
        ret += got; curve.append(got.mean().item())
    return ret / N, top[true], curve


out = {}; agents = {"weighted": ("weighted", 1.0), "weighted_0.1": ("weighted", 0.1), "weighted_10": ("weighted", 10.0), "disagree_0.1": ("disagree", 0.1), "disagree_1": ("disagree", 1.0), "disagree_4": ("disagree", 4.0), "greedy": ("weighted", 0.0), "psrl": ("psrl", 0), "aim_step": ("aim_step", 1)}
for N in (5, 20):
    res = {k: run(N, *v) for k, v in agents.items()}; ref = res["weighted"][0]; print(f"{WORLD} episodes={N} knowing the world {res['weighted'][1].mean():.3f}")
    for k, (r, _, cv) in res.items():
        d = r - ref; out[f"{N}_{k}"] = dict(ret=r.mean().item(), minus_weighted=d.mean().item(), se=d.std().item() / M ** 0.5, curve=cv); print(f"   {k:13s} {r.mean():.3f}  minus weighted {d.mean():+.3f}±{d.std() / M ** 0.5:.3f}  first {' '.join(f'{x:.2f}' for x in cv[:5])} last {cv[-1]:.2f}", flush=True)
Path(__file__).with_name(f"bonus_{WORLD}.json").write_text(json.dumps(out))

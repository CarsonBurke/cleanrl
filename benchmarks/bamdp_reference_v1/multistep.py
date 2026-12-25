"""One life in an unknown MDP: does valuing whole behaviours by what they teach fix exploration that takes many steps?

The world is one of I hypotheses with a uniform prior and an exact posterior p. Life is N episodes of H steps. A behaviour is a policy held for
one episode. J[i, k] is the return of behaviour k in world i, and D[i, k, j] = sum over (s, a) of visits_i^k(s, a) * KL(i || j at s, a) is the
evidence one episode of k gives against j when i is true. Everything is computed inside the belief; the real world only supplies episodes.

  value(k, m) = sum_i p_i [ m J[i, k] + (n - m) J[i, settle(i, k, m)] ],  settle = the best behaviour under the posterior expected after m
                episodes of k in world i, q_j proportional to p_j exp(-m D[i, k, j]).  Exact when transitions are deterministic.

Agents:
  greedy    best expected return under p, among behaviours that are optimal in some hypothesis
  psrl      optimal behaviour of one hypothesis drawn from p, every episode
  optimist  optimal behaviour of the possible hypothesis (p at least a tenth of the largest) that promises most
  plan      value(k, m) over behaviours that are optimal in some hypothesis
  aim       plan, plus behaviours whose purpose is evidence: for each i, the policy that best separates i from the hypotheses it would be
            costly to confuse it with (information reward sum_j p_j * regret(i, j) * KL(i || j at s, a), capped)
  ids       smallest regret^2 / information over the same behaviours as aim
Worlds:
  treasure  5x5 grid, goal hidden in one of 15 cells
  sign      the same, plus a cell that shows (ties are broken so that no optimal route passes it) which cell it is
  random    64 random MDPs with 8 states, 3 actions
"""
import json, math
from pathlib import Path
import torch

dev, M, CAP = "cuda", 512, 20.0
torch.manual_seed(1)


def grid(sign):
    """States: 25 cells, plus outcome states reached from the sign that carry its message (one per goal). Reward 1 on being at the goal."""
    L, goals = 5, [c for c in range(25) if c // 5 + c % 5 >= 4]; I, S, A = len(goals), 25 + len(goals), 4; corner = 20 if sign else None
    P, R = torch.zeros(I, S, A, S), torch.zeros(I, S, A)
    if sign: goals = [g for g in goals if g != corner]; I = len(goals); P, R = P[:I], R[:I]
    for i, g in enumerate(goals):
        for s in range(S):
            for a, (dx, dy) in enumerate(((0, 1), (0, -1), (1, 0), (-1, 0))):
                c = s if s < 25 else 20
                x, y = min(max(c // L + dx, 0), L - 1), min(max(c % L + dy, 0), L - 1); t = x * L + y
                if s == g: t = g  # the goal holds
                P[i, s, a, 25 + i if sign and t == corner else t] = 1; R[i, s, a] = float(s == g)
    return P, R, 10


def rand(I=64, S=8, A=3):
    P = torch.distributions.Dirichlet(torch.full((S,), 0.3)).sample((I, S, A)); R = torch.distributions.Beta(0.2, 0.8).sample((I, S, A)); return P, R, 10


def solve(P, R, H):
    """Optimal nonstationary policy for each leading index: [B, H, S]."""
    v = torch.zeros(P.shape[0], P.shape[1], device=dev); pi = []
    for _ in range(H): q = R + torch.einsum("bsat,bt->bsa", P, v); v, a = q.max(-1); pi.append(a)
    return torch.stack(pi[::-1], 1)


def visits(P, pi, H):
    """Expected visits [I, K, S, A] of each policy k in each world i, from state 0."""
    I, S, A, _ = P.shape; K = len(pi); d = torch.zeros(I, K, S, device=dev); d[..., 0] = 1; out = torch.zeros(I, K, S, A, device=dev); hot = torch.nn.functional.one_hot(pi, A).float()
    for h in range(H): da = d[..., None] * hot[None, :, h]; out += da; d = torch.einsum("iksa,isat->ikt", da, P)
    return out


def distinct(x):
    keys, inv = torch.unique((x * 1e3).round(), dim=0, return_inverse=True); first = torch.full((len(keys),), len(x), device=dev).scatter_reduce(0, inv, torch.arange(len(x), device=dev), "amin"); return keys, first, inv


def choose(kind, q, n, ms, best, J0, D0, P, R, H, kl, regret, top):
    """The behaviour to run under each belief q [B, I]: a policy [B, H, S]."""
    B, I = q.shape; S, A = P.shape[1:3]; J, D, lq, b = J0.expand(B, -1, -1), D0.expand(B, -1, -1, -1), q.clamp_min(1e-30).log(), torch.arange(B, device=dev); pol = best.expand(B, -1, -1, -1)
    if kind in ("aim", "ids"):
        info = torch.einsum("bj,ij,ijsa->bisa", q, regret + 1e-3, kl).flatten(0, 1); extra = solve(P.repeat(B, 1, 1, 1), info, H).view(B, I, H, S)
        d = torch.zeros(B, I, I, S, device=dev); d[..., 0] = 1; v = torch.zeros(B, I, I, S, A, device=dev); hot = torch.nn.functional.one_hot(extra, A).float()
        for h in range(H): da = d[..., None] * hot[:, None, :, h]; v += da; d = torch.einsum("biksa,isat->bikt", da, P)
        pol = torch.cat([pol, extra], 1); J = torch.cat([J, torch.einsum("biksa,isa->bik", v, R)], 2); D = torch.cat([D, torch.einsum("biksa,ijsa->bikj", v, kl)], 2)
    now = torch.einsum("bi,bik->bk", q, J); base = now.max(1)
    if kind == "ids":
        post = torch.log_softmax(lq[:, None, None] - D, -1).diagonal(dim1=1, dim2=3); gain = ((post - lq[:, None]) * q[:, None]).sum(-1)  # bits about which world, [B, K]
        return pol[b, (((q @ top)[:, None] - now).clamp_min(0) ** 2 / gain.clamp_min(1e-9)).argmin(1)]
    val = base.values * n; k = base.indices
    for m in ms[ms <= n]:
        post = torch.softmax(lq[:, None, None] - m * D, -1); settle = torch.einsum("bikj,bjc->bikc", post, J).argmax(-1); after = J.gather(2, settle); new = (m * now + (n - m) * torch.einsum("bi,bik->bk", q, after)).max(1)
        hit = new.values > val + 1e-4; val = torch.where(hit, new.values, val); k = torch.where(hit, new.indices, k)
    return pol[b, k]


def run(name, P, R, H, N, kind):
    I, S, A, _ = P.shape; eps = 1e-4; Pe = (P + eps / S) / (1 + eps); lp = Pe.log(); lr, lr1 = R.clamp(1e-4, 1 - 1e-4).log(), (1 - R).clamp(1e-4, 1).log(); Rc = R.clamp(1e-4, 1 - 1e-4)
    kl = (torch.einsum("isat,isat->isa", Pe, lp)[:, None] - torch.einsum("isat,jsat->ijsa", Pe, lp)) + (Rc * lr + (1 - Rc) * lr1)[:, None] - (torch.einsum("isa,jsa->ijsa", Rc, lr) + torch.einsum("isa,jsa->ijsa", 1 - Rc, lr1))
    kl = kl.clamp(0, CAP); best = solve(P, R, H); J0 = (visits(P, best, H) * R[:, None]).sum((-1, -2)); top = J0.diagonal(); regret = (top[:, None] - J0).clamp_min(0)  # [i, j]: loss in world i from acting as if j
    true = torch.arange(M, device=dev) % I; logp = torch.zeros(M, I, device=dev); g = torch.Generator(dev).manual_seed(3); ret = torch.zeros(M, device=dev); curve = []
    ms = torch.tensor([m for m in (1, 2, 4, 8, 16, 32, 64, 128) if m <= N], device=dev, dtype=torch.float32)
    v0 = visits(P, best, H); D0 = torch.einsum("iksa,ijsa->ikj", v0, kl)
    for t in range(N):
        n = N - t; p = torch.softmax(logp, 1); pick = torch.empty(M, dtype=torch.long, device=dev); chosen = torch.empty(M, H, S, dtype=torch.long, device=dev)
        if kind == "greedy": pick = (p @ J0).argmax(1); chosen = best[pick]
        elif kind == "psrl": pick = torch.multinomial(p, 1, generator=g)[:, 0]; chosen = best[pick]
        elif kind == "optimist": pick = torch.where(p >= 0.1 * p.amax(1, keepdim=True), top[None], -1.0).argmax(1); chosen = best[pick]
        else:  # beliefs repeat across lives, so plan once per distinct belief
            keys, first, inv = distinct((logp - logp.amax(1, keepdim=True)).clamp_min(-60)); keep = torch.cat([choose(kind, p[f], n, ms, best, J0, D0, P, R, H, kl, regret, top) for f in first.split(48)])
            chosen = keep[inv]
        s = torch.zeros(M, dtype=torch.long, device=dev); row = torch.arange(M, device=dev); got = torch.zeros(M, device=dev)
        for h in range(H):
            a = chosen[row, h, s]; r = torch.bernoulli(R[true, s, a], generator=g); s2 = torch.multinomial(P[true, s, a], 1, generator=g)[:, 0]
            got += R[true, s, a]; logp += lp[:, s, a, s2].T + torch.where(r[:, None] > 0, lr[:, s, a].T, lr1[:, s, a].T); s = s2
        logp -= logp.amax(1, keepdim=True); ret += got; curve.append(got.mean().item())
    return ret / N, top[true], curve


out = {}
for name, (P, R, H) in {"treasure": grid(False), "sign": grid(True), "random": rand()}.items():
    P, R = P.to(dev), R.to(dev)
    for N in (5, 20, 100):
        res = {k: run(name, P, R, H, N, k) for k in ("greedy", "psrl", "optimist", "plan", "aim", "ids")}; ref = res["aim"][0]
        print(f"{name} episodes={N} knowing the world: {res['aim'][1].mean():.3f}")
        for k, (r, _, c) in res.items():
            d = r - ref; out[f"{name}_{N}_{k}"] = dict(ret=r.mean().item(), minus_aim=d.mean().item(), se=d.std().item() / M ** 0.5, curve=c)
            print(f"   {k:9s} {r.mean():.3f}  minus aim {d.mean():+.3f}±{d.std() / M ** 0.5:.3f}  first episodes {' '.join(f'{x:.2f}' for x in c[:5])}  last {c[-1]:.2f}", flush=True)
Path(__file__).with_name("multistep.json").write_text(json.dumps(out))

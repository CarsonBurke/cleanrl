"""How much of the exact Bayes-adaptive value does planning ONE episode ahead keep, if the belief it ends with is priced by a simple number?

Reward + (episodes left) * change in Phi(belief) sums to: this episode's reward + (episodes left) * Phi(final belief). It is potential-based
shaping on beliefs, so with the whole life as horizon it would not change the optimal policy at all; here the horizon is one episode.
  thompson  Phi = sum_ij p_i p_j J_i(pi_j), the reward per episode of acting on one draw. Phi = E[J_i(pi_i)] - expected Thompson regret.
  settle    Phi = max_j sum_i p_i J_i(pi_j), the reward per episode of the best single behaviour
  none      Phi = 0, for resolved beliefs too: only this episode counts
Everything exact, no sampling: the policy is chosen with the leaf, and valued with what really follows. treasure and sign worlds as in
bonus_exact.py. Cells: positions 0..24, belief = goal cells not ruled out. `probes` is a one-episode-per-pull bandit: probing one of B bits
costs an episode, and the big arm pays 1 if all B bits are 1 (else -3) against a sure arm paying 0.3: single probes look useless."""
import json
from pathlib import Path
import torch
dev, H = "cuda", 10; res = {}


def grid(world, N):
    sign = world == "sign"; goals = [c for c in range(25) if c // 5 + c % 5 >= 4 and not (sign and c == 20)]; G = len(goals); full = 2 ** G; dist = torch.tensor([g // 5 + g % 5 for g in goals], device=dev, dtype=torch.float32); J = H - dist
    mask = torch.arange(full, device=dev); left = torch.stack([(mask >> i & 1) == 0 for i in range(G)], 1).float(); r = left.sum(1).clamp_min(1)
    # J_i(pi_j): the route to j (right first, then down) may cross cell i, where the goal holds the agent
    JJ = torch.zeros(G, G, device=dev)
    for j, gj in enumerate(goals):
        path = [y for y in range(gj % 5 + 1)] + [x * 5 + gj % 5 for x in range(1, gj // 5 + 1)]
        for i, gi in enumerate(goals):
            if gi in path: JJ[i, j] = H - path.index(gi)
    T = torch.einsum("mi,ij,mj->m", left, JJ, left) / r ** 2; best = (left @ JJ / r[:, None]).amax(1); phi = {"thompson": T, "settle": best, "none": torch.zeros_like(T)}
    nxt = torch.tensor([[min(max(c // 5 + dx, 0), 4) * 5 + min(max(c % 5 + dy, 0), 4) for dx, dy in ((0, 1), (0, -1), (1, 0), (-1, 0))] for c in range(25)], device=dev); sd = torch.tensor([abs(4 - g // 5) + g % 5 for g in goals], device=dev, dtype=torch.float32); out = {}
    for rule in ("optimal", "thompson", "settle", "none"):
        start = torch.zeros(full, device=dev)  # true value of starting an episode with this belief, given the rule afterwards
        for later in range(N):
            U = (start if rule == "optimal" else later * phi[rule])[:, None].expand(-1, 25).clone(); W = start[:, None].expand(-1, 25).clone()  # planned and true values
            for h in reversed(range(H)):
                nu, nw, seen = torch.empty_like(U), torch.empty_like(W), 0 if rule == "none" else later  # what the plan thinks later episodes are worth
                for c in range(25):
                    m2 = mask | (1 << goals.index(c)) if c in goals else mask; q = torch.stack([U[m2, x] for x in nxt[c]]); a = q.argmax(0); u, w = q.gather(0, a[None])[0], torch.stack([W[m2, x] for x in nxt[c]]).gather(0, a[None])[0]
                    if c in goals: i = goals.index(c); p = left[:, i] / r; u, w = p * (H - h + seen * J[i]) + (1 - p) * u, p * (H - h + later * J[i]) + (1 - p) * w
                    if sign and c == 20 and h > 0: u, w = ((left * ((H - h - sd).clamp_min(0) + x * J)).sum(1) / r for x in (seen, later))
                    nu[:, c], nw[:, c] = u, w
                U, W = nu, nw; U[-1] = W[-1] = 0
            start = W[:, 0]
        out[rule] = start[0].item() / N
    return out


def probes(N, B, sure=0.3):
    """State: bits seen (all 1 so far). A 0 bit ends the question: take the sure arm. Pulling the big arm shows its (noiseless) pay."""
    p = [0.5 ** (B - k) for k in range(B + 1)]; out = {}
    def phi(rule, k):
        if rule == "none": return 0.0
        q = p[k]; return max(q - 3 * (1 - q), sure) if rule == "settle" else q * (q - 3 * (1 - q)) + (1 - q) * sure  # a draw saying all ones pulls the big arm
    for rule in ("optimal", "thompson", "settle", "none"):
        V = [0.0] * (B + 1)
        for later in range(N):
            new = []
            for k in range(B + 1):
                acts = []
                for name in ("sure", "big", "probe"):
                    if name == "probe" and k == B: continue
                    leaf = (lambda j: V[j]) if rule == "optimal" else (lambda j: later * phi(rule, j))
                    f = lambda leaf_, x: {"sure": sure + leaf_(k), "big": p[k] * (1 + x) + (1 - p[k]) * (x * sure - 3), "probe": 0.5 * x * sure + 0.5 * leaf_(k + 1) if k < B else 0}[name]
                    acts.append((f(leaf, 0 if rule == "none" else later), f(lambda j: V[j], later)))
                new.append(max(acts, key=lambda x: x[0])[1])
            V = new
        out[rule] = V[0] / N
    return out


for N in (2, 5, 20, 60):
    for w in ("treasure", "sign"): res[f"{w}_{N}"] = grid(w, N)
for N in (10, 40, 200):
    for B in (2, 4): res[f"probes{B}_{N}"] = probes(N, B)
for k, v in res.items(): print(f"{k:12s}", " ".join(f"{a}={b:.4f} ({b / v['optimal']:.1%})" for a, b in v.items()))
Path(__file__).with_name("leaf_exact.json").write_text(json.dumps(res, indent=1))

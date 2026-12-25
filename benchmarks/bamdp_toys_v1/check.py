"""Independent checks of solver.py: a plain recursion on dictionaries that shares no code with it, and the old grid and probe worlds."""
import functools, itertools, json, math
from pathlib import Path
import torch
from solver import World, solve, dev, D
import toys, agents
z = torch.zeros(1, dtype=torch.long, device=dev)


def recursion(w):
    """Belief = tuple of unnormalised weights, rounded only for lookup. No merging across states or time beyond exact repeats."""
    P, R, T = w.P.tolist(), w.R.tolist(), w.N * w.H

    @functools.lru_cache(None)
    def V(b, s, t):
        if t == T: return 0.0
        tot, best = sum(b), -math.inf
        for a in range(w.A):
            groups = {}
            for i, x in enumerate(b):
                if x == 0: continue
                for s2, p in enumerate(P[i][s][a]):
                    if p > 0: groups.setdefault((s2, R[i][s][a]), [0.0] * w.I)[i] = x * p
            best = max(best, sum(sum(g) / tot * (r + V(tuple(round(x / sum(g), 12) for x in g), 0 if (t + 1) % w.H == 0 else s2, t + 1)) for (s2, r), g in groups.items()))
        return best
    return V(tuple(w.w.tolist()), 0, 0)


def probes(N, B):
    """The bandit of leaf_exact.py as a World: one step per episode; the bit just probed is shown by the state reached."""
    bits = torch.tensor(list(itertools.product((0, 1), repeat=B))); I = len(bits); P, R = torch.zeros(I, 3, 2 + B, 3, dtype=D), torch.zeros(I, 3, 2 + B, dtype=D); P[:, :, :2, 0] = 1; R[:, :, 0] = 0.3
    R[:, :, 1] = torch.where(bits.all(1), 1.0, -3.0)[:, None]
    for k in range(B): P[:, :, 2 + k, 1], P[:, :, 2 + k, 2] = 1.0 - bits[:, k, None].double(), bits[:, k, None].double()
    return World(P, R, torch.ones(I), 1, N)


def value(w, act):
    """Exact value of a policy in a world without chance: one life per hypothesis."""
    return toys.live(w, act, "exact", 1, 1)


if __name__ == "__main__":
    for name in ("climb", "clues", "luck"):
        for draw in (0, 1):
            one = [solve(w, w.w[None], z)[0].item() for w in toys.build(name, draw, N=1)[0]]; assert max(map(abs, one)) < 1e-9  # learning never pays within one episode
        worlds = toys.build(name)[0]; gap = [toys.live(w, toys.optimal, "exact", 1, 4096 if name == "luck" else 1) / w.cache["value"] - 1 for w in worlds]
        print(f"{name}: one episode is worth 0 in 16 instances; optimal policy lived minus solver value, in percent:", " ".join(f"{100 * x:+.3f}" for x in gap), flush=True)
    for name, change in (("climb", {"side": 2, "N": 3, "H": 4, "drop": 0.0}), ("climb", {"side": 3, "N": 2, "H": 5, "drop": 0.0}), ("clues", {"N": 2, "H": 7}), ("luck", {"N": 4, "H": 3})):
        for w in toys.build(name, **change)[0][:3]: a, b = solve(w, w.w[None], z)[0].item(), recursion(w); print(f"{name} {change} solver {a:.6f} recursion {b:.6f}"); assert abs(a - b) < 1e-6
    old = json.loads((Path(__file__).parent.parent / "bamdp_reference_v1/leaf_exact.json").read_text())
    for N, B in ((10, 2), (40, 2), (200, 2), (10, 4), (40, 4)):
        w = probes(N, B); mine = {"optimal": solve(w, w.w[None], z)[0].item() / N} | {k: value(w, agents.ahead(f)) / N for k, f in (("thompson", agents.draw), ("settle", agents.settle), ("none", agents.none))}
        print(f"probes{B}_{N}", " ".join(f"{k} here {v:.4f} published {old[f'probes{B}_{N}'][k]:.4f};" for k, v in mine.items()), flush=True)

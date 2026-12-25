"""gauss.py's exact optimum against a plain recursion that shares no code with it: the belief is a weight on a grid of (w1, w2), updated by Bayes' rule."""
import functools
import torch
import gauss
torch.set_default_dtype(torch.float64); x = torch.linspace(-5, 5, 61, device="cuda"); W = torch.cartesian_prod(x, x); prior = torch.exp(-(W ** 2).sum(1) / 2); prior = prior / prior.sum(); Y = torch.arange(-16, 17, device="cuda")
for kind, H, N in (("walk", 2, 2), ("clue", 2, 2), ("arms", 2, 3), ("clue", 3, 1)):
    for k in (0, 1):
        w = {**gauss.world(kind, k, 0), "H": H, "N": N}; f = w["f"].cuda().double()[..., :2]; ways = {}

        def lik(v):
            if v not in ways: p = torch.exp(-(Y[:, None] - W @ torch.tensor(v, device="cuda")) ** 2 / 2); ways[v] = p / (2 * torch.pi) ** 0.5
            return ways[v]

        @functools.lru_cache(None)
        def value(seen, s, t):
            """`seen`: sorted tuple of (feature, outcome)."""
            if t == H * N: return 0.0
            q = prior.clone()
            for v, y in seen: q = q * lik(v)[y]
            q = q / q.sum(); best = -1.0; end = (t + 1) % H == 0
            for a in range(f.shape[1]):
                if w["f"][s, a, 2] != 0: continue  # the irrelevant probe
                v = tuple(f[s, a].tolist())
                if v == (0.0, 0.0): best = max(best, w["rg"][s, a].item() + value(seen, 0 if end else w["ng"][s, a].item(), t + 1)); continue
                p = (lik(v) @ q).tolist(); total = 0.0
                for y, py in enumerate(p):
                    if py < 1e-9: continue
                    good = Y[y].item() >= w["thr"]; total += py * (w["rg" if good else "rb"][s, a].item() + (0.0 if t + 1 == H * N else value(tuple(sorted(seen + ((v, y),))), 0 if end else w["ng" if good else "nb"][s, a].item(), t + 1)))
                best = max(best, total)
            return best
        a, b = gauss.exact(w), value((), 0, 0); print(f"{kind} {k} H={H} N={N}: lattice {a:.5f}, recursion {b:.5f}, {'ok' if abs(a - b) < 2e-3 else 'DIFFERENT'}", flush=True)

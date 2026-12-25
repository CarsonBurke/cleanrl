"""The small world, its exact belief update, simple baselines and the exact optimum. Shared by reference.py and cheap.py.

Positions 0..3. Action 0 pays an unknown reward and returns to 0; action 1 pays an unknown reward and moves on, and at position 3
stays there. Moves are known; the 8 mean rewards have a Gaussian prior and Gaussian noise.
"""
import math
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F

dev = "cuda"
L, K, N, V = 4, 8, 40, 1.0  # positions, rewards, life length, noise variance
PRIOR_MEANS = (-3.0, -2.0, -1.5, -1.0, -0.5, 0.0)
node, weight = np.polynomial.hermite_e.hermegauss(8)
node = torch.tensor(node, device=dev, dtype=torch.float32); weight = torch.tensor(weight / weight.sum(), device=dev, dtype=torch.float32)
nxt = torch.tensor([[0, min(s + 1, L - 1)] for s in range(L)], device=dev)



class Block(nn.Module):
    def __init__(self, d):
        super().__init__(); self.n, self.a, self.b = nn.LayerNorm(d), nn.Linear(d, 2 * d), nn.Linear(2 * d, d)

    def forward(self, x): return x + self.b(F.silu(self.a(self.n(x))))


def write(mean, var, f, z):
    """One KDA write at reward f; z is the standardised surprise."""
    hot = F.one_hot(f, K).float(); v = (var * hot).sum(-1, keepdim=True)
    return mean + hot * (v / (v + V).sqrt()) * z[..., None], var - hot * v * v / (v + V)


def priors(b):
    """Each reward is known or unknown, with a random prior mean and variance."""
    return 1.2 * torch.randn(b, K, device=dev), torch.exp(torch.empty(b, K, device=dev).uniform_(math.log(0.05), math.log(4))) * (torch.rand(b, K, device=dev) < 0.5)


def plan(mean, n):
    """Best first action when rewards are taken to equal `mean`, for n more steps."""
    r = mean.view(-1, L, 2); v = torch.zeros(len(mean), L, device=dev)
    for _ in range(n): q = r + v[:, nxt]; v = q.amax(-1)
    return q.argmax(-1)


@torch.no_grad()
def live(mean, var, policy, memory=None, update=None):
    """Bayes return of a policy from each belief: rewards counted at their posterior mean, observations drawn from the prediction.
    With `update`, the policy sees only its own `memory`; the exact belief then only generates the observations."""
    s = torch.zeros(len(mean), dtype=torch.long, device=dev); total = torch.zeros(len(mean), device=dev); tried = torch.zeros(len(mean), device=dev)
    for n in range(N, 0, -1):
        act = policy(mean, var, s, n) if update is None else policy(memory, s, n)
        f = 2 * s + act; m = mean.gather(1, f[:, None])[:, 0]; v = var.gather(1, f[:, None])[:, 0]; z = torch.randn(len(mean), device=dev)
        total += m; tried = torch.maximum(tried, (f == K - 1).float())
        if update is not None: memory = update(memory, f, m + (v + V).sqrt() * z)
        mean, var = write(mean, var, f, z); s = nxt[s, act]
    return total, tried


def exact(mu, var0, cost):
    """V* when action 0 pays 0, the way costs `cost` a step, and only the last reward is unknown."""
    g = torch.linspace(-14, 14, 5601, device=dev, dtype=torch.float64); h = g[1] - g[0]
    zz, ww = np.polynomial.hermite_e.hermegauss(40); zz = torch.tensor(zz, device=dev); ww = torch.tensor(ww / ww.sum(), device=dev)
    pv = torch.tensor([var0 * V / (V + j * var0) for j in range(N + 2)], device=dev, dtype=torch.float64)
    x = (g[None, :, None] + (pv[:-1] - pv[1:]).sqrt()[:, None, None] * zz).clamp(-14, 14)
    i = ((x + 14) / h).long().clamp(0, 5599); w = (x + 14) / h - i
    v = torch.zeros(L, N + 2, 5601, device=dev, dtype=torch.float64); rows = torch.arange(1, N + 2, device=dev)[:, None, None]  # a write raises the count
    for _ in range(N):
        new = torch.zeros_like(v)
        for s in range(L - 1): new[s] = torch.maximum(v[0], -cost + v[s + 1])
        e = ((1 - w) * v[L - 1][rows, i] + w * v[L - 1][rows, i + 1]) @ ww
        new[L - 1, :-1] = torch.maximum(v[0, :-1], g + e); v = new
    return float(v[0, 0, round((mu + 14) / float(h))])


def certain(mean, var, s, n): return plan(mean, n).gather(1, s[:, None])[:, 0]


def thompson():
    held = {}
    def act(mean, var, s, n):
        if (N - n) % 8 == 0 or not held: held["x"] = mean + var.sqrt() * torch.randn_like(mean)
        return plan(held["x"], n).gather(1, s[:, None])[:, 0]
    return act


def one_unknown(mu, m):
    """Action 0 pays 0, each step of the way costs 0.3, and only the last reward is unknown, with prior variance 2.25."""
    mean = torch.tensor([0, -0.3] * 3 + [0, mu], device=dev).float().expand(m, K); var = torch.zeros(m, K, device=dev); var[:, -1] = 2.25
    return mean, var


def all_unknown(m):
    g = torch.Generator(dev).manual_seed(2)
    return 1.2 * torch.randn(m, K, device=dev, generator=g), torch.exp(math.log(0.05) + math.log(80) * torch.rand(m, K, device=dev, generator=g))

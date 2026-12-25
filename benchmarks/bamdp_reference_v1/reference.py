"""Expensive reference for Bayes-adaptive control, checked against the exact optimum; then the same agent with less memory.

World: positions 0..3. Action 0 pays an unknown reward and returns to 0; action 1 pays an unknown reward and moves on, and at
position 3 stays there. Moves are known, all 8 mean rewards are unknown (Gaussian prior, Gaussian noise). This has the shape of
running versus rolling: several costly steps before the first evidence, then pay on every remaining step.

Reference: Q(memory, position, steps left) trained by Bellman backups whose expectation over the next observation is taken under
the memory's own prediction, at memories drawn from the whole reachable set. The memory is the KDA state (P, S) in a rotated basis.
--read full: Q sees P and S. diag: the diagonal of P and S. mean: S only. Teacher backups always use the full memory, so the
difference is what the read loses. Exact optimum: dynamic programming on problems with a single unknown reward.
"""
import argparse, json, math, time
from pathlib import Path
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F

p = argparse.ArgumentParser()
p.add_argument("--read", choices=["full", "diag", "mean"], default="full")
p.add_argument("--steps", type=int, default=10000)
a = p.parse_args()
L, K, N, V, B = 4, 8, 40, 1.0, 2048  # positions, rewards, life length, noise variance, batch
torch.manual_seed(1); torch.set_float32_matmul_precision("high"); dev = "cuda"
R = torch.linalg.qr(torch.randn(K, K, device=dev))[0]
node, weight = np.polynomial.hermite_e.hermegauss(8)
node = torch.tensor(node, device=dev, dtype=torch.float32); weight = torch.tensor(weight / weight.sum(), device=dev, dtype=torch.float32)
nxt = torch.tensor([[0, min(s + 1, L - 1)] for s in range(L)], device=dev)


def read(mean, var):
    parts = [mean @ R.T]
    if a.read != "mean":
        P = torch.einsum("ik,...k,jk->...ij", R, var, R)
        parts.append(P.flatten(-2) if a.read == "full" else P.diagonal(dim1=-2, dim2=-1))
    return torch.cat(parts, -1)


class Block(nn.Module):
    def __init__(self, d):
        super().__init__(); self.n, self.a, self.b = nn.LayerNorm(d), nn.Linear(d, 2 * d), nn.Linear(2 * d, d)

    def forward(self, x): return x + self.b(F.silu(self.a(self.n(x))))


class QNet(nn.Module):
    """Value per remaining step of both actions."""
    def __init__(self, d=512):
        super().__init__(); m = {"full": K + K * K, "diag": 2 * K, "mean": K}[a.read]
        self.net = nn.Sequential(nn.Linear(m + L + 2, d), Block(d), Block(d), Block(d), nn.LayerNorm(d), nn.Linear(d, 2))

    def forward(self, mean, var, s, n):
        t = n.float()[..., None]
        return self.net(torch.cat([read(mean, var), F.one_hot(s, L).float(), t / N, 1 / t.clamp_min(1)], -1)).float()


def write(mean, var, f, z):
    """One KDA write at reward f; z is the standardised surprise."""
    hot = F.one_hot(f, K).float(); v = (var * hot).sum(-1, keepdim=True)
    return mean + hot * (v / (v + V).sqrt()) * z[..., None], var - hot * v * v / (v + V)


def memories(b):
    """Priors in which each reward is known or unknown, after any number of writes to each reward."""
    prior = torch.exp(torch.empty(b, K, device=dev).uniform_(math.log(0.05), math.log(4))) * (torch.rand(b, K, device=dev) < 0.5)
    count = torch.floor((N + 1) ** torch.rand(b, K, device=dev) - 1) * (torch.rand(b, K, device=dev) < 0.5)
    var = prior * V / (V + count * prior)
    return 1.2 * torch.randn(b, K, device=dev) + (prior - var).clamp_min(0).sqrt() * torch.randn(b, K, device=dev), var


def plan(mean, n):
    """Best first action when rewards are taken to equal `mean`, for n more steps."""
    r = mean.view(-1, L, 2); v = torch.zeros(len(mean), L, device=dev)
    for _ in range(n): q = r + v[:, nxt]; v = q.amax(-1)
    return q.argmax(-1)


@torch.no_grad()
def live(mean, var, policy):
    """Bayes return of a policy from each memory: rewards counted at their posterior mean, observations drawn from the prediction."""
    s = torch.zeros(len(mean), dtype=torch.long, device=dev); total = torch.zeros(len(mean), device=dev); tried = torch.zeros(len(mean), device=dev)
    for n in range(N, 0, -1):
        act = policy(mean, var, s, n); f = 2 * s + act
        total += mean.gather(1, f[:, None])[:, 0]; tried = torch.maximum(tried, (f == K - 1).float())
        mean, var = write(mean, var, f, torch.randn(len(mean), device=dev)); s = nxt[s, act]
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


net, target = QNet().to(dev), QNet().to(dev); target.load_state_dict(net.state_dict())
opt = torch.optim.AdamW(net.parameters(), lr=5e-4, weight_decay=1e-4, fused=True)
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.steps, 1e-6)
fast, fast_t = torch.compile(net), torch.compile(target)


def step():
    with torch.no_grad():
        mean, var = memories(B); s = torch.randint(L, (B,), device=dev); n = torch.randint(1, N + 1, (B,), device=dev)
        act = torch.arange(2, device=dev).expand(B, 2); f = 2 * s[:, None] + act
        m2, v2 = write(mean[:, None, None].expand(B, 2, 8, K), var[:, None, None].expand(B, 2, 8, K), f[..., None].expand(B, 2, 8), node.expand(B, 2, 8))
        s2 = nxt[s][..., None].expand(B, 2, 8); n2 = (n - 1)[:, None, None].expand(B, 2, 8)
        with torch.autocast("cuda", torch.bfloat16): q2 = fast_t(m2, v2, s2, n2)
        y = (mean.gather(1, f) + (n - 1)[:, None] * (q2.amax(-1) @ weight)) / n[:, None]
    with torch.autocast("cuda", torch.bfloat16): q = fast(mean, var, s, n)
    loss = F.mse_loss(q, y); opt.zero_grad(set_to_none=True); loss.backward()
    nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); sched.step()
    with torch.no_grad(): torch._foreach_lerp_(list(target.parameters()), list(net.parameters()), 0.02)
    return loss.detach()


def learned(mean, var, s, n):
    with torch.autocast("cuda", torch.bfloat16): return net(mean, var, s, torch.full_like(s, n)).argmax(-1)


def certain(mean, var, s, n): return plan(mean, n).gather(1, s[:, None])[:, 0]


def thompson():
    held = {}
    def act(mean, var, s, n):
        if (N - n) % 8 == 0 or not held: held["x"] = mean + var.sqrt() * torch.randn_like(mean)
        return plan(held["x"], n).gather(1, s[:, None])[:, 0]
    return act


t0 = time.time()
for i in range(1, a.steps + 1):
    loss = step()
    if i % 2000 == 0: print(f"step {i} loss {loss.item():.5f} time {time.time() - t0:.0f}s", flush=True)

out = {"read": a.read, "train_seconds": time.time() - t0, "one_unknown": [], "all_unknown": {}}
M = 200_000
for mu in (-3.0, -2.0, -1.5, -1.0, -0.5, 0.0):
    mean = torch.tensor([0, -0.3] * 3 + [0, mu], device=dev).float().expand(M, K); var = torch.zeros(M, K, device=dev); var[:, -1] = 2.25
    row = {"prior_mean": mu, "exact": exact(mu, 2.25, 0.3)}
    for name, pol in (("learned", learned), ("certain", certain), ("thompson", thompson())):
        t, tried = live(mean, var, pol); row[name] = t.mean().item(); row[name + "_se"] = t.std().item() / M ** 0.5; row[name + "_tried"] = tried.mean().item()
    out["one_unknown"].append(row); print(json.dumps(row), flush=True)
torch.manual_seed(2); mean, var = 1.2 * torch.randn(M, K, device=dev), torch.exp(torch.empty(M, K, device=dev).uniform_(math.log(0.05), math.log(4)))
for name, pol in (("learned", learned), ("certain", certain), ("thompson", thompson())):
    torch.manual_seed(3); t, _ = live(mean, var, pol); out["all_unknown"][name] = [t.mean().item(), t.std().item() / M ** 0.5]
print(json.dumps(out["all_unknown"]), flush=True)
Path(__file__).with_name(f"result_{a.read}.json").write_text(json.dumps(out, indent=1))

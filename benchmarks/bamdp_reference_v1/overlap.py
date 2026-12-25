"""Rung 4: does writing along the uncertainty matter once features overlap?

Same walk as world.py, but the 8 mean rewards are phi_f . w with overlapping unit features phi_f, so paying for one thing teaches about
others. w has a Gaussian prior, partly known. The exact belief over rewards is (mean, covariance).

Memories, all with learned keys k = B phi and read by the same value network:
  kda    S <- S + beta k (v - k.S), gates and values learned, `cols` value channels; numbers = rows * cols
  free   the same, written along k + a direction learned from the whole state
  bayes  state [P | S]: g = P k / (noise + k.P k), then [P | S] <- (I - g k^T)[P | S] + g [0 | y]. Erase along the key, write along
         the uncertainty of that key. No gate network at all; only keys, the prior map and the noise are learned.
         numbers = rows (rows + 1) / 2 + rows. With rows = 8 this can hold the exact posterior.
Training is one-step Bellman backups as in relative.py.
"""
import argparse, json, math, time
from pathlib import Path
import torch, torch.nn as nn, torch.nn.functional as F
from world import K, L, V, Block, dev, node, nxt, weight

p = argparse.ArgumentParser()
p.add_argument("--memory", choices=["kda", "free", "bayes"], default="bayes"); p.add_argument("--rows", type=int, default=4); p.add_argument("--cols", type=int, default=4)
p.add_argument("--steps", type=int, default=4000); p.add_argument("--fine", type=float, default=0.1)
a = p.parse_args()
N, LIVES, CUTS = 24, 128, 4; B = LIVES * CUTS
torch.manual_seed(1); torch.set_float32_matmul_precision("highest")  # reduced precision makes the exact covariance indefinite
# Unit features: a random 3-dimensional shared part and a smaller private part. Typical |phi_f . phi_g| is reported at start.
PHI = F.normalize(torch.cat([torch.randn(K, 3), 0.7 * torch.randn(K, K - 3)], -1), dim=-1).to(dev)
wide = a.memory == "bayes"; WIDTH = a.rows + 1 if wide else a.cols
numbers = a.rows * (a.rows + 1) // 2 + a.rows if wide else a.rows * a.cols


def priors(b):
    known = torch.rand(b, K, device=dev) < 0.35
    return 1.2 * torch.randn(b, K, device=dev), torch.exp(torch.empty(b, K, device=dev).uniform_(math.log(0.05), math.log(4))) * ~known


def rewards(m, v): return m @ PHI.T, torch.einsum("fi,bi,gi->bfg", PHI, v, PHI)


def write(mean, cov, f, z):
    """Exact posterior over rewards after seeing reward f; z is the standardised surprise."""
    c = cov.gather(2, f[:, None, None].expand(-1, K, 1))[..., 0]; s = c.gather(1, f[:, None]) + V
    return mean + c / s.sqrt() * z[:, None], cov - c[..., None] * c[:, None] / s[..., None]


def mlp(i, o, h=64): return nn.Sequential(nn.Linear(i, h), nn.SiLU(), nn.Linear(h, h), nn.SiLU(), nn.Linear(h, o))


class Agent(nn.Module):
    def __init__(self, d=512):
        super().__init__(); R = a.rows; self.register_buffer("phi", PHI)
        self.key = nn.Linear(K, R, bias=False); nn.init.orthogonal_(self.key.weight)
        if wide:
            self.start = nn.Parameter(self.key.weight.detach().clone()); self.noise = nn.Parameter(torch.zeros(()))
            self.register_buffer("tri", torch.triu_indices(R, R))
        else:
            self.keep = nn.Linear(K, R); nn.init.constant_(self.keep.bias, 5.0); self.write, self.start = mlp(K + WIDTH + 1, WIDTH + 1), mlp(K + 2, WIDTH)
            if a.memory == "free": self.turn = mlp(K + R * WIDTH, R); nn.init.zeros_(self.turn[-1].weight); nn.init.zeros_(self.turn[-1].bias)
        self.q = nn.Sequential(nn.Linear(numbers + 2, d), Block(d), Block(d), Block(d), nn.LayerNorm(d), nn.Linear(d, 1 + K))

    def begin(self, m, v):
        if wide: return torch.cat([torch.einsum("ri,bi,si->brs", self.start, v, self.start), (m @ self.start.T)[..., None]], -1)
        axis = torch.eye(K, device=dev).expand(len(m), K, K)
        return F.normalize(self.key(axis), dim=-1).mT @ self.start(torch.cat([axis, m[..., None], v[..., None]], -1))

    def update(self, S, f, y):
        phi = self.phi[f]
        if wide:
            k = self.key(phi); held = (k[..., None, :] @ S)[..., 0, :]; Pk = held[..., :-1]
            g = Pk / (F.softplus(self.noise + 0.5413) + (Pk * k).sum(-1, keepdim=True).clamp_min(0)); new = torch.cat([torch.zeros_like(Pk), y[..., None]], -1)
            return S + g[..., None] * (new - held)[..., None, :]
        k = F.normalize(self.key(phi), dim=-1); S = torch.sigmoid(self.keep(phi))[..., None] * S
        held = (k[..., None, :] @ S)[..., 0, :]; out = self.write(torch.cat([phi, held, y[..., None]], -1))
        g = k + self.turn(torch.cat([phi, S.flatten(-2)], -1)) if a.memory == "free" else k
        return S + torch.sigmoid(out[..., :1])[..., None] * g[..., None] * (out[..., 1:] - held)[..., None, :]

    def table(self, S, n):
        read = torch.cat([S[..., self.tri[0], self.tri[1]], S[..., -1]], -1) if wide else S.flatten(-2)
        t = n.float()[..., None]; out = self.q(torch.cat([read, t / N, 1 / t.clamp_min(1)], -1)).float()
        return t * out[..., :1] + out[..., 1:]


def histories():
    m0, v0 = priors(LIVES); mean, cov = rewards(m0, v0); fs = torch.multinomial(torch.softmax(2 * torch.randn(LIVES, K, device=dev), -1), N, replacement=True)
    means, sds, ys = [mean], [cov.diagonal(dim1=1, dim2=2)], []
    for t in range(N):
        f = fs[:, t]; z = torch.randn(LIVES, device=dev); ys.append(mean.gather(1, f[:, None])[:, 0] + (sds[-1].gather(1, f[:, None])[:, 0] + V).clamp_min(V).sqrt() * z)
        mean, cov = write(mean, cov, f, z); means.append(mean); sds.append(cov.diagonal(dim1=1, dim2=2))
    return m0, v0, fs, torch.stack(ys, 1), torch.stack(means, 1), torch.stack(sds, 1).clamp_min(0)


def states(net, m0, v0, fs, ys, cut):
    S = net.begin(m0, v0); out = [S]
    for t in range(N): S = net.update(S, fs[:, t], ys[:, t]); out.append(S)
    return torch.stack(out, 1)[torch.arange(LIVES, device=dev)[:, None], cut].flatten(0, 1)


def loss_fn(net, target, batch, cut, n):
    m0, v0, fs, ys, means, vars_ = batch; row = torch.arange(LIVES, device=dev)[:, None]
    mean, var = means[row, cut].flatten(0, 1), vars_[row, cut].flatten(0, 1); S = states(net, m0, v0, fs, ys, cut)
    with torch.no_grad():
        f = torch.arange(K, device=dev)[None, :, None].expand(B, K, 8); y = mean[..., None] + (var + V).sqrt()[..., None] * node
        old = states(target, m0, v0, fs, ys, cut)[:, None, None].expand(B, K, 8, a.rows, WIDTH)
        after = target.table(target.update(old, f, y), (n - 1)[:, None, None].expand(B, K, 8)).unflatten(-1, (L, 2)).amax(-1)
        goal = mean + (n > 1)[:, None] * (after.gather(-1, nxt.flatten()[None, :, None, None].expand(B, K, 8, 1))[..., 0] @ weight)
    gap = net.table(S, n) - goal; common = gap.mean(-1, keepdim=True)
    return (common[:, 0] / n).square().mean(), (gap - common).square().mean()


def plan(mean, n):
    r = mean.view(-1, L, 2); v = torch.zeros(len(mean), L, device=dev)
    for _ in range(n): q = r + v[:, nxt]; v = q.amax(-1)
    return q.argmax(-1)


@torch.no_grad()
def live(m0, v0, policy, net=None, chunk=20_000):
    """Bayes return; rewards counted at their posterior mean. `policy` sees the memory if there is one, otherwise (mean, cov)."""
    totals = []
    for m, v in zip(m0.split(chunk), v0.split(chunk)):
        mean, cov = rewards(m, v); S = net.begin(m, v) if net else None; s = torch.zeros(len(m), dtype=torch.long, device=dev); total = torch.zeros(len(m), device=dev)
        for n in range(N, 0, -1):
            u = policy(S, s, n) if net else policy(mean, cov, s, n); f = 2 * s + u; r = mean.gather(1, f[:, None])[:, 0]; z = torch.randn(len(m), device=dev); total += r
            if net: S = net.update(S, f, r + (cov[torch.arange(len(m), device=dev), f, f].clamp_min(0) + V).sqrt() * z)
            mean, cov = write(mean, cov, f, z); s = nxt[s, u]
        totals.append(total)
    return torch.cat(totals)


net, target = Agent().to(dev), Agent().to(dev); target.load_state_dict(net.state_dict())
opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4, fused=True)
sched = torch.optim.lr_scheduler.OneCycleLR(opt, 1e-3, a.steps, pct_start=0.05, final_div_factor=100)
G = (PHI @ PHI.T).abs(); print(f"mean overlap {((G.sum() - K) / (K * K - K)).item():.2f} numbers {numbers}", flush=True)
fast, make = torch.compile(loss_fn), torch.compile(histories); t0 = time.time()
for i in range(1, a.steps + 1):
    with torch.no_grad(): batch = make()
    coarse, fine = fast(net, target, batch, torch.randint(N + 1, (LIVES, CUTS), device=dev), torch.randint(1, N + 1, (B,), device=dev))
    opt.zero_grad(set_to_none=True); (coarse + a.fine * fine).backward(); nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); sched.step()
    with torch.no_grad(): torch._foreach_lerp_(list(target.parameters()), list(net.parameters()), 0.02)
    if i % 1000 == 0: print(f"step {i} rate {coarse.item():.5f} relative {fine.item():.4f} time {time.time() - t0:.0f}s", flush=True)

M = 200_000; torch.manual_seed(2); m0, v0 = priors(M); out = {"memory": a.memory, "rows": a.rows, "cols": WIDTH, "numbers": numbers, "train_seconds": time.time() - t0}
at = lambda q, s: q.gather(1, s[:, None])[:, 0]; held = {}


def thompson(mean, cov, s, n):
    if (N - n) % 8 == 0:
        e, U = torch.linalg.eigh(cov); held["w"] = mean + (U @ (e.clamp_min(0).sqrt() * torch.randn_like(mean))[..., None])[..., 0]
    return at(plan(held["w"], n), s)


base = {}
for name, args in (("learned", (lambda S, s, n: net.table(S, torch.full_like(s, n)).view(-1, L, 2)[torch.arange(len(s), device=dev), s].argmax(-1), net)),
                   ("ignore_uncertainty", (lambda mean, cov, s, n: at(plan(mean, n), s),)), ("thompson", (thompson,))):
    torch.manual_seed(3); t = live(m0, v0, *args); base[name] = t; out[name] = [t.mean().item(), t.std().item() / M ** 0.5]
d = base["learned"] - base["ignore_uncertainty"]; out["gain_over_ignoring"] = [d.mean().item(), d.std().item() / M ** 0.5]
print(json.dumps(out), flush=True); Path(__file__).with_name(f"overlap_{a.memory}_{a.rows}x{WIDTH}.json").write_text(json.dumps(out, indent=1))

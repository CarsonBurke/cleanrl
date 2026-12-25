"""Rung 3: the same small KDA memory and Bellman backups as cheap.py, with value split the way the decision needs it.

cheap.py regresses value per remaining step. An error of 0.02 there is 0.8 of return with 40 steps left, more than the 0.3 a wasted
step costs, so the agent dithers. Here Q(S, n, s, a) = n * rate(S, n) + rel(S, n, s, a): the rate is what the rest of life is worth
per step whatever the position, and rel, in reward units, is what position and action change. For each memory all positions and
actions are backed up together; the mean residual trains the rate and the residual around that mean trains rel at reward scale.
"""
import argparse, json, time
from pathlib import Path
import torch, torch.nn as nn, torch.nn.functional as F
from kda import KDA
from world import K, L, N, V, PRIOR_MEANS, Block, all_unknown, dev, exact, live, node, nxt, one_unknown, priors, weight, write

p = argparse.ArgumentParser()
p.add_argument("--rows", type=int, default=8); p.add_argument("--cols", type=int, default=2); p.add_argument("--free", action="store_true")
p.add_argument("--steps", type=int, default=5000); p.add_argument("--fine", type=float, default=0.1, help="weight of the reward-scale residual")
a = p.parse_args()
torch.manual_seed(1); torch.set_float32_matmul_precision("high")
LIVES, CUTS = 128, 4; B = LIVES * CUTS  # each memory is backed up at all 8 position-action pairs


class Agent(KDA):
    def __init__(self, d=512):
        super().__init__(a.rows, a.cols, a.free)
        self.q = nn.Sequential(nn.Linear(a.rows * a.cols + 2, d), Block(d), Block(d), Block(d), nn.LayerNorm(d), nn.Linear(d, 1 + K))

    def table(self, S, n):
        """Q for every position and action, [..., K]."""
        t = n.float()[..., None]; out = self.q(torch.cat([S.flatten(-2), t / N, 1 / t.clamp_min(1)], -1)).float()
        return t * out[..., :1] + out[..., 1:]


def histories():
    mean, var = priors(LIVES); fs = torch.multinomial(torch.softmax(2 * torch.randn(LIVES, K, device=dev), -1), N, replacement=True)
    m0, v0, means, vars_, ys = mean, var, [mean], [var], []
    for t in range(N):
        f = fs[:, t]; z = torch.randn(LIVES, device=dev)
        ys.append(mean.gather(1, f[:, None])[:, 0] + (var.gather(1, f[:, None])[:, 0] + V).sqrt() * z)
        mean, var = write(mean, var, f, z); means.append(mean); vars_.append(var)
    return m0, v0, fs, torch.stack(ys, 1), torch.stack(means, 1), torch.stack(vars_, 1)


def states(net, m0, v0, fs, ys, cut):
    S = net.begin(m0, v0); out = [S]
    for t in range(N): S = net.update(S, fs[:, t], ys[:, t]); out.append(S)
    return torch.stack(out, 1)[torch.arange(LIVES, device=dev)[:, None], cut].flatten(0, 1)


def loss_fn(net, target, batch, cut, n):
    m0, v0, fs, ys, means, vars_ = batch; row = torch.arange(LIVES, device=dev)[:, None]
    mean, var = means[row, cut].flatten(0, 1), vars_[row, cut].flatten(0, 1); S = states(net, m0, v0, fs, ys, cut)
    with torch.no_grad():
        f = torch.arange(K, device=dev)[None, :, None].expand(B, K, 8); y = mean[..., None] + (var + V).sqrt()[..., None] * node
        old = states(target, m0, v0, fs, ys, cut)[:, None, None].expand(B, K, 8, a.rows, a.cols)
        after = target.table(target.update(old, f, y), (n - 1)[:, None, None].expand(B, K, 8)).unflatten(-1, (L, 2)).amax(-1)
        goal = mean + (n > 1)[:, None] * (after.gather(-1, nxt.flatten()[None, :, None, None].expand(B, K, 8, 1))[..., 0] @ weight)
    gap = net.table(S, n) - goal; common = gap.mean(-1, keepdim=True)
    return (common[:, 0] / n).square().mean(), (gap - common).square().mean()


net, target = Agent().to(dev), Agent().to(dev); target.load_state_dict(net.state_dict())
opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4, fused=True)
sched = torch.optim.lr_scheduler.OneCycleLR(opt, 1e-3, a.steps, pct_start=0.05, final_div_factor=100)
fast, make = torch.compile(loss_fn), torch.compile(histories); t0 = time.time()
for i in range(1, a.steps + 1):
    with torch.no_grad(): batch = make()
    coarse, fine = fast(net, target, batch, torch.randint(N + 1, (LIVES, CUTS), device=dev), torch.randint(1, N + 1, (B,), device=dev))
    opt.zero_grad(set_to_none=True); (coarse + a.fine * fine).backward(); nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); sched.step()
    with torch.no_grad(): torch._foreach_lerp_(list(target.parameters()), list(net.parameters()), 0.02)
    if i % 1000 == 0: print(f"step {i} rate {coarse.item():.5f} relative {fine.item():.4f} time {time.time() - t0:.0f}s", flush=True)


@torch.no_grad()
def score(mean, var):
    act = lambda S, s, n: net.table(S, torch.full_like(s, n)).view(-1, L, 2)[torch.arange(len(s), device=dev), s].argmax(-1)
    return live(mean, var, act, net.begin(mean, var), net.update)


out = {"rows": a.rows, "cols": a.cols, "numbers": a.rows * a.cols, "free": a.free, "fine": a.fine, "train_seconds": time.time() - t0, "one_unknown": []}; M = 100_000
for mu in PRIOR_MEANS:
    t, tried = score(*one_unknown(mu, M))
    out["one_unknown"].append({"prior_mean": mu, "exact": exact(mu, 2.25, 0.3), "learned": t.mean().item(), "se": t.std().item() / M ** 0.5, "tried": tried.mean().item()})
torch.manual_seed(3); t, _ = score(*all_unknown(M)); out["all_unknown"] = [t.mean().item(), t.std().item() / M ** 0.5]
print(json.dumps(out), flush=True)
Path(__file__).with_name(f"relative{'_free' * a.free}_{a.rows}x{a.cols}.json").write_text(json.dumps(out, indent=1))

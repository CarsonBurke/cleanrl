"""Rung 1: the exact posterior is replaced by a small Kimi-Delta-Attention state with learned keys, gates and values.

State S has `rows` x `cols` numbers. One write: S <- (I - beta k k^T) Diag(alpha) S + beta k v^T, where k, alpha come from the feature and
beta, v from the feature, the reward and what the state already holds at k. Q sees only S. The state and Q are trained together by
one-step Bellman backups; the exact belief is used only to weigh what might be observed next, never shown to the agent.
"""
import argparse, json, time
from pathlib import Path
import torch, torch.nn as nn, torch.nn.functional as F
from kda import KDA
from world import K, L, N, V, PRIOR_MEANS, all_unknown, dev, exact, live, node, nxt, one_unknown, priors, weight, write

p = argparse.ArgumentParser()
p.add_argument("--rows", type=int, default=8); p.add_argument("--cols", type=int, default=2); p.add_argument("--steps", type=int, default=6000)
p.add_argument("--free", action="store_true", help="write along a learned direction instead of along the key")
a = p.parse_args()
torch.manual_seed(1); torch.set_float32_matmul_precision("high")
LIVES, CUTS = 256, 8  # sequences per batch, memories taken from each


def histories():
    """Exact beliefs and observations along random write sequences. Random preferences make some rewards seen often, others never."""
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


def loss_fn(net, target, batch, cut, s, n):
    m0, v0, fs, ys, means, vars_ = batch; row = torch.arange(LIVES, device=dev)[:, None]; B = LIVES * CUTS
    mean, var = means[row, cut].flatten(0, 1), vars_[row, cut].flatten(0, 1)
    S = states(net, m0, v0, fs, ys, cut)
    with torch.no_grad():
        f = 2 * s[:, None] + torch.arange(2, device=dev); r = mean.gather(1, f)
        y = r[..., None] + (var.gather(1, f) + V).sqrt()[..., None] * node
        old = states(target, m0, v0, fs, ys, cut)[:, None, None].expand(B, 2, 8, a.rows, a.cols)
        after = target.update(old, f[..., None].expand(B, 2, 8), y)
        q2 = target(after, nxt[s][..., None].expand(B, 2, 8), (n - 1)[:, None, None].expand(B, 2, 8))
        goal = (r + (n - 1)[:, None] * (q2.amax(-1) @ weight)) / n[:, None]
    return F.mse_loss(net(S, s, n), goal)


net, target = KDA(a.rows, a.cols, a.free).to(dev), KDA(a.rows, a.cols, a.free).to(dev); target.load_state_dict(net.state_dict())
opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4, fused=True)
sched = torch.optim.lr_scheduler.OneCycleLR(opt, 1e-3, a.steps, pct_start=0.05, final_div_factor=100)
fast, make = torch.compile(loss_fn), torch.compile(histories)
t0 = time.time()
for i in range(1, a.steps + 1):
    B = LIVES * CUTS
    with torch.no_grad(): batch = make()
    loss = fast(net, target, batch, torch.randint(N + 1, (LIVES, CUTS), device=dev), torch.randint(L, (B,), device=dev), torch.randint(1, N + 1, (B,), device=dev))
    opt.zero_grad(set_to_none=True); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); sched.step()
    with torch.no_grad(): torch._foreach_lerp_(list(target.parameters()), list(net.parameters()), 0.02)
    if i % 1000 == 0: print(f"step {i} loss {loss.item():.5f} time {time.time() - t0:.0f}s", flush=True)


@torch.no_grad()
def score(mean, var):
    return live(mean, var, lambda S, s, n: net(S, s, torch.full_like(s, n)).argmax(-1), net.begin(mean, var), net.update)


out = {"rows": a.rows, "cols": a.cols, "numbers": a.rows * a.cols, "train_seconds": time.time() - t0, "one_unknown": []}; M = 100_000
for mu in PRIOR_MEANS:
    t, tried = score(*one_unknown(mu, M))
    out["one_unknown"].append({"prior_mean": mu, "exact": exact(mu, 2.25, 0.3), "learned": t.mean().item(), "se": t.std().item() / M ** 0.5, "tried": tried.mean().item()})
torch.manual_seed(3); t, _ = score(*all_unknown(M)); out["all_unknown"] = [t.mean().item(), t.std().item() / M ** 0.5]
print(json.dumps(out), flush=True)
Path(__file__).with_name(f"cheap{'_free' * a.free}_{a.rows}x{a.cols}.json").write_text(json.dumps(out, indent=1))

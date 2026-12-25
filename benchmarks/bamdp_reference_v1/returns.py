"""Rung 2: the same small KDA memory as cheap.py, trained on what followed over the rest of life instead of by Bellman backups on itself.

The agent sees only its memory S. Lives are drawn from the prior; its actions are sampled, and the gradient of the lifetime return runs
through every write the memory made. The critic is used in training only and sees the exact belief, so two situations that look alike
to the agent are still told apart when credit is assigned. Same problems and exact optimum as cheap.py.
"""
import argparse, json, time
from pathlib import Path
import torch, torch.nn as nn, torch.nn.functional as F
from kda import KDA
from world import K, L, N, V, PRIOR_MEANS, Block, all_unknown, dev, exact, live, nxt, one_unknown, priors, write

p = argparse.ArgumentParser()
p.add_argument("--rows", type=int, default=8); p.add_argument("--cols", type=int, default=2); p.add_argument("--updates", type=int, default=1200)
p.add_argument("--lam", type=float, default=0.95)
p.add_argument("--broad", action="store_true", help="most lives begin with random writes and a random position before the agent takes over")
a = p.parse_args()
torch.manual_seed(1); torch.set_float32_matmul_precision("high"); LIVES = 2048


class Critic(nn.Module):
    """Value per remaining step from the exact belief."""
    def __init__(self, d=512):
        super().__init__(); self.net = nn.Sequential(nn.Linear(2 * K + L + 2, d), Block(d), Block(d), nn.LayerNorm(d), nn.Linear(d, 1))

    def forward(self, mean, var, s, n):
        t = n.float()[..., None]
        return self.net(torch.cat([mean, var, F.one_hot(s, L).float(), t / N, 1 / t], -1))[..., 0] * n


agent, critic = KDA(a.rows, a.cols).to(dev), Critic().to(dev)
opt = torch.optim.AdamW([*agent.parameters()], lr=3e-4, weight_decay=1e-4, fused=True); copt = torch.optim.AdamW(critic.parameters(), lr=1e-3, weight_decay=1e-4, fused=True)
sched = [torch.optim.lr_scheduler.OneCycleLR(o, lr, a.updates * m, pct_start=0.05, final_div_factor=100) for o, m, lr in ((opt, 1, 3e-4), (copt, 2, 1e-3))]
nn.init.zeros_(agent.q[-1].weight); nn.init.zeros_(agent.q[-1].bias)  # every action equally likely at first


@torch.compile
def act(S, s, n, noise):
    """Action logits from memory, and the sampled action."""
    logits = agent(S, s, n); return logits, (logits + noise).argmax(-1)


update, value = torch.compile(agent.update), torch.compile(critic.forward)
t0 = time.time()
for i in range(1, a.updates + 1):
    m0, v0 = priors(LIVES); mean, var = m0, v0; S = agent.begin(m0, v0); s = torch.zeros(LIVES, dtype=torch.long, device=dev)
    # With --broad, writes before step `takeover` go to random rewards, as in cheap.py, and the agent takes over at a random position.
    takeover = torch.randint(N, (LIVES,), device=dev) * (torch.rand(LIVES, device=dev) < 0.75) * a.broad
    given = torch.multinomial(torch.softmax(2 * torch.randn(LIVES, K, device=dev), -1), N, replacement=True); where = torch.randint(L, (LIVES,), device=dev)
    logps, ents, pays, means, vars_, ss = [], [], [], [], [], []
    for n in range(N, 0, -1):
        t = N - n; s = torch.where((takeover == t) & (t > 0), where, s); own = takeover <= t
        noise = -torch.empty(LIVES, 2, device=dev).exponential_().log()
        logits, u = act(S, s, torch.full_like(s, n), noise); lp = F.log_softmax(logits, -1); f = torch.where(own, 2 * s + u, given[:, t])
        m = mean.gather(1, f[:, None])[:, 0]; z = torch.randn(LIVES, device=dev); y = m + (var.gather(1, f[:, None])[:, 0] + V).sqrt() * z
        logps.append(lp.gather(1, u[:, None])[:, 0]); ents.append(-(lp.exp() * lp).sum(-1)); pays.append(m); means.append(mean); vars_.append(var); ss.append(s)
        S = update(S, f, y); mean, var = write(mean, var, f, z); s = nxt[s, u]
    logps, ents, pays, means, vars_, ss = map(torch.stack, (logps, ents, pays, means, vars_, ss)); ns = torch.arange(N, 0, -1, device=dev)[:, None].expand(N, LIVES); own = (torch.arange(N, device=dev)[:, None] >= takeover).float()
    with torch.no_grad():
        val = value(means, vars_, ss, ns).clone(); after = torch.cat([val[1:], torch.zeros_like(val[:1])]); adv = torch.zeros_like(val); run = torch.zeros(LIVES, device=dev)
        for t in range(N - 1, -1, -1): run = pays[t] + after[t] - val[t] + a.lam * run; adv[t] = run
        goal = adv + val; scale = adv[own > 0].std()
    loss = -((logps * adv / scale + 0.05 * (1 - i / a.updates) * ents) * own).sum() / own.sum()
    opt.zero_grad(set_to_none=True); loss.backward(); nn.utils.clip_grad_norm_(agent.parameters(), 1.0); opt.step(); sched[0].step()
    for part in torch.randperm(N * LIVES, device=dev).chunk(2):
        q = [x.flatten(0, 1)[part] for x in (means, vars_, ss, ns, goal, own)]
        closs = (((value(*q[:4]) - q[4]) / q[3]).square() * q[5]).sum() / q[5].sum(); copt.zero_grad(set_to_none=True); closs.backward(); nn.utils.clip_grad_norm_(critic.parameters(), 1.0); copt.step(); sched[1].step()
    if i % 200 == 0: print(f"update {i} return {pays.sum(0)[takeover == 0].mean().item():.3f} entropy {ents.mean().item():.4f} critic {closs.item():.5f} time {time.time() - t0:.0f}s", flush=True)


@torch.no_grad()
def score(mean, var):
    return live(mean, var, lambda S, s, n: agent(S, s, torch.full_like(s, n)).argmax(-1), agent.begin(mean, var), agent.update)


out = {"rows": a.rows, "cols": a.cols, "numbers": a.rows * a.cols, "lam": a.lam, "broad": a.broad, "train_seconds": time.time() - t0, "one_unknown": []}; M = 100_000
for mu in PRIOR_MEANS:
    t, tried = score(*one_unknown(mu, M))
    out["one_unknown"].append({"prior_mean": mu, "exact": exact(mu, 2.25, 0.3), "learned": t.mean().item(), "se": t.std().item() / M ** 0.5, "tried": tried.mean().item()})
torch.manual_seed(3); t, _ = score(*all_unknown(M)); out["all_unknown"] = [t.mean().item(), t.std().item() / M ** 0.5]
print(json.dumps(out), flush=True)
Path(__file__).with_name(f"returns{'_broad' * a.broad}_{a.rows}x{a.cols}.json").write_text(json.dumps(out, indent=1))

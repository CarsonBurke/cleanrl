"""One life, no given prior: can the agent's own earlier attempts supply it?

32 skills. Skill k pays theta_k + noise per step; changing skill costs 3 steps at -0.3. theta_k = mu0 + tau * normal, and mu0, tau and
the noise level differ per world and are hidden. Life is 500 steps. Nothing is trained and nothing is shared between worlds: many
worlds are run only to score. Every agent plans optimistically, value = mean + C * sd * sqrt(steps left / life); they differ only in the
belief about skills not yet tried.
  oracle      told mu0, tau and noise
  own_life    infers all three from what it has lived (posterior over a grid, vague prior)
  fixed_xF    assumes mu0 = 0, noise 1 and tau = F, whatever the world
  own_mean    the inferred belief, without optimism
  thompson    a draw from the inferred belief at every arrival decision, instead of optimism
"""
import json, math
from pathlib import Path
import torch
torch.set_float32_matmul_precision("highest"); dev = "cuda"; M, K, N, GO, COST = 2000, 32, 500, 3, 0.3
torch.manual_seed(1); lu = lambda a, b: torch.exp(torch.empty(M, 1, device=dev).uniform_(math.log(a), math.log(b)))
mu0, tau, sig = torch.randn(M, 1, device=dev), lu(0.2, 3), lu(0.3, 3); theta = mu0 + tau * torch.randn(M, K, device=dev); noise = torch.randn(M, N, device=dev)
g = torch.cartesian_prod(torch.linspace(-3, 3, 9, device=dev), torch.logspace(math.log10(0.1), math.log10(5), 8, device=dev), torch.logspace(math.log10(0.25), math.log10(4), 7, device=dev))
gm, gt, gs = g[:, 0], g[:, 1], g[:, 2]; logp0 = -gm ** 2 / 2


def belief(cnt, tot, m, t, s):
    prec = 1 / t ** 2 + cnt / s ** 2; return (m / t ** 2 + tot / s ** 2) / prec, 1 / prec


def arm_loglik(c, tot, sq):
    """Marginal likelihood of one skill's data at every grid point, [M, G]."""
    c1 = c.clamp_min(1); mean = tot / c1; ss = (sq - tot * mean).clamp_min(0); v = gt ** 2 + gs ** 2 / c1
    return torch.where(c > 0, -(c1 - 1) * gs.log() - ss / (2 * gs ** 2) - 0.5 * v.log() - (mean - gm) ** 2 / (2 * v), 0.0)


def run(kind, F=1.0, C=1.0):
    row = torch.arange(M, device=dev); cnt, tot, sq = (torch.zeros(M, K, device=dev) for _ in range(3)); arm = torch.zeros(M, dtype=torch.long, device=dev)
    busy = torch.zeros(M, device=dev); ret = torch.zeros(M, device=dev); tried = torch.zeros(M, K, device=dev); logw = logp0.expand(M, -1).clone(); arm_l = torch.zeros(M, K, len(g), device=dev); held = None
    rate = []
    for t in range(N):
        n = N - t; new = busy <= 0
        if kind == "oracle": mean, var = belief(cnt, tot, mu0, tau, sig)
        elif kind == "fixed": mean, var = belief(cnt, tot, torch.zeros((), device=dev), torch.full((), F, device=dev), torch.ones((), device=dev))
        else:
            w = torch.softmax(logw, -1)[:, None]; m, v = belief(cnt[..., None], tot[..., None], gm, gt, gs); mean = (w * m).sum(-1); var = (w * (v + m * m)).sum(-1) - mean ** 2
        if kind == "thompson":
            draw = mean + var.clamp_min(0).sqrt() * torch.randn_like(mean); held = draw if held is None or t % 20 == 0 else held; val = held
        else: val = mean + (0.0 if kind == "own_mean" else C) * var.clamp_min(0).sqrt() * math.sqrt(n / N)
        q = val * max(n - GO, 0) - COST * min(GO, n); q[row, arm] = val[row, arm] * n
        best = q.argmax(-1); go = new & (best != arm); arm = torch.where(go, best, arm); busy = torch.where(go, float(GO), busy)
        moving = busy > 0; pay = theta[row, arm]; ret += torch.where(moving, -COST, pay); rate.append(torch.where(moving, -COST, pay).mean())
        y = pay + sig[:, 0] * noise[:, t]; live = (~moving).float(); busy = busy - 1
        cnt[row, arm] += live; tot[row, arm] += live * y; sq[row, arm] += live * y * y; tried[row, arm] = torch.maximum(tried[row, arm], live)
        if kind in ("own_life", "own_mean", "thompson"):
            l = arm_loglik(cnt[row, arm][:, None], tot[row, arm][:, None], sq[row, arm][:, None]); logw += l - arm_l[row, arm]; arm_l[row, arm] = l
    return ret / N, tried.sum(1), torch.stack(rate)


best = theta.max(1).values; out = {}; base = None
runs = {"own_mean": ("own_mean",), "thompson": ("thompson",)} | {f"{k}_C{c}": (*a, c) for c in (1.0, 1.5, 2.0, 3.0) for k, a in
        {"oracle": ("oracle", 1.0), "own_life": ("own_life", 1.0), "fixed_x1": ("fixed", 1.0), "fixed_x4": ("fixed", 4.0)}.items()}
print(f"best skill pays {best.mean().item():.3f}, an average skill {mu0.mean().item():.3f}")
for name, args in runs.items():
    torch.manual_seed(7); r, tried, rate = run(*args); base = r if base is None else base; d = r - base
    out[name] = {"reward_per_step": r.mean().item(), "gain_over_own_mean": d.mean().item(), "se": d.std().item() / M ** 0.5, "loss_in_tau": ((best - r) / tau[:, 0]).mean().item(),
                 "skills_tried": tried.mean().item(), "last_quarter": rate[-N // 4:].mean().item()}
    print(name.ljust(14), " ".join(f"{k}={v:.3f}" for k, v in out[name].items()), flush=True)
Path(__file__).with_name("one_life.json").write_text(json.dumps(out, indent=1))

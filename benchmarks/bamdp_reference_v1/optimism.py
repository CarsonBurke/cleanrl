"""Baseline with nothing trained: plan as if every reward were mean + c * sd * (steps left / life)^p, on the exact belief.

Run in both worlds: separate rewards (world.py, life 40) and overlapping features (overlap.py, life 24). Reports every (c, p) tried, so
the best one is a tuned number and must be read as such.
"""
import json, math
from pathlib import Path
import torch, torch.nn.functional as F
import world as W
from world import K, L, V, dev, nxt
torch.set_float32_matmul_precision("highest"); GRID = [(0.0, 1.0)] + [(c, p) for c in (0.5, 1.0, 1.5, 2.0) for p in (0.5, 1.0)]
out = {"one_unknown": {}, "all_unknown": {}, "overlap": {}}; at = lambda q, s: q.gather(1, s[:, None])[:, 0]
rule = lambda c, p: lambda mean, var, s, n: at(W.plan(mean + c * var.clamp_min(0).sqrt() * (n / W.N) ** p, n), s)
for c, p in GRID:
    out["one_unknown"][f"{c},{p}"] = []
    for mu in W.PRIOR_MEANS: torch.manual_seed(3); out["one_unknown"][f"{c},{p}"].append(W.live(*W.one_unknown(mu, 100_000), rule(c, p))[0].mean().item())
    torch.manual_seed(3); t = W.live(*W.all_unknown(100_000), rule(c, p))[0]; out["all_unknown"][f"{c},{p}"] = [t.mean().item(), t.std().item() / len(t) ** 0.5]

torch.manual_seed(1); N = 24; PHI = F.normalize(torch.cat([torch.randn(K, 3), 0.7 * torch.randn(K, K - 3)], -1), dim=-1).to(dev)  # as overlap.py
M = 200_000; torch.manual_seed(2); known = torch.rand(M, K, device=dev) < 0.35
m0 = 1.2 * torch.randn(M, K, device=dev); v0 = torch.exp(torch.empty(M, K, device=dev).uniform_(math.log(0.05), math.log(4))) * ~known
ref = None
for c, p in GRID:
    torch.manual_seed(3); mean, cov = m0 @ PHI.T, torch.einsum("fi,bi,gi->bfg", PHI, v0, PHI); s = torch.zeros(M, dtype=torch.long, device=dev); tot = torch.zeros(M, device=dev)
    for n in range(N, 0, -1):
        u = at(W.plan(mean + c * cov.diagonal(dim1=1, dim2=2).clamp_min(0).sqrt() * (n / N) ** p, n), s); f = 2 * s + u; tot += at(mean, f)
        g = cov.gather(2, f[:, None, None].expand(-1, K, 1))[..., 0]; d = at(g, f)[:, None] + V
        mean = mean + g / d.sqrt() * torch.randn(M, 1, device=dev); cov = cov - g[..., None] * g[:, None] / d[..., None]; s = nxt[s, u]
    ref = tot if ref is None else ref; gain = tot - ref; out["overlap"][f"{c},{p}"] = [tot.mean().item(), gain.mean().item(), gain.std().item() / M ** 0.5]
for k, v in out.items():
    print(k); [print("  ", c, [round(x, 3) for x in r]) for c, r in v.items()]
Path(__file__).with_name("optimism.json").write_text(json.dumps(out, indent=1))

"""Exact Bayes-adaptive optimum for the grid worlds of bonus.py, by dynamic programming over (cells ruled out, position, steps left in life).

The belief is uniform over goal cells not yet ruled out. Acting on a goal candidate shows whether it is the goal; reaching the sign shows the goal.
The irrelevant cell of `tv` only removes one candidate. Reads bonus_<world>.json. The simulated lives use a fixed, nearly balanced set of
goals; the optimum averages over all goals equally."""
import json
from pathlib import Path
import torch
dev, H = "cuda", 10
for world in ("treasure", "sign", "tv"):
    sign = world != "treasure"; goals = [c for c in range(25) if c // 5 + c % 5 >= 4 and not (sign and c == 20) and not (world == "tv" and c == 4)]; G = len(goals); full = 2 ** G
    dist = torch.tensor([g // 5 + g % 5 for g in goals], device=dev, dtype=torch.float32); J = H - dist; mask = torch.arange(full, device=dev); left = torch.stack([(mask >> i & 1) == 0 for i in range(G)], 1).float(); r = left.sum(1).clamp_min(1)
    nxt = [[min(max(c // 5 + dx, 0), 4) * 5 + min(max(c % 5 + dy, 0), 4) for dx, dy in ((0, 1), (0, -1), (1, 0), (-1, 0))] for c in range(25)]
    out = json.loads(Path(__file__).with_name(f"bonus_{world}.json").read_text())
    for N in (5, 20):
        V = torch.zeros(full, 25, device=dev)
        for t in reversed(range(N * H)):
            h, later = t % H, N - 1 - t // H
            if h == H - 1: V = V[:, :1].expand(-1, 25)  # the next episode starts in cell 0
            if sign:  # standing in the sign cell at step h with the goal known: walk there, then hold
                V = V.clone()
                if h + 1 < H:
                    d = torch.tensor([abs(4 - g // 5) + g % 5 for g in goals], device=dev, dtype=torch.float32); V[:, 20] = (left * ((H - (h + 1) - d).clamp_min(0) + later * J)).sum(1) / r
            new = torch.empty_like(V)
            for c in range(25):
                if c in goals:
                    i = goals.index(c); after = torch.stack([V[mask | (1 << i), x] for x in nxt[c]]).amax(0); p = left[:, i] / r; new[:, c] = p * ((H - h) + later * J[i]) + (1 - p) * after
                else: new[:, c] = torch.stack([V[:, x] for x in nxt[c]]).amax(0)
            new[-1] = 0; V = new
        opt = V[0, 0].item() / N; print(f"{world} episodes={N} exact optimum {opt:.3f}, knowing the world {J.mean():.3f}:", " ".join(f"{k}={v['ret']:.3f} ({v['ret'] / opt:.1%})" for k, v in ((k, out[f'{N}_{k}']) for k in ("weighted", "aim_step", "disagree_0.1", "disagree_1", "disagree_4", "greedy", "psrl"))))

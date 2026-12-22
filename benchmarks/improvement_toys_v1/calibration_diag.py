"""Where does the believed value of the commitment (Phi) diverge from its true value?

Runs conjugate PSRL (toy 3 beliefs) and neural PSRL (toy 4 beliefs) on L=8 DeepSea, and at each checkpoint decomposes
Phi - true along the committed path: per row, believed minus true mean reward of the cell the path visits, split by whether
the committed path ends on the treasure. Also reports visit counts of the over-valued cells.
"""
import argparse
import json
from pathlib import Path

import torch

import deepsea_final as ds
import deepsea_neural as dn

P = argparse.ArgumentParser()
P.add_argument("--L", type=int, default=8)
P.add_argument("--checkpoints", type=int, nargs="+", default=[25, 50, 100, 200])
P.add_argument("--out", default="benchmarks/improvement_toys_v1/results/calibration_diag.json")
ARGS, _ = P.parse_known_args()
DEV = "cuda"


def decompose(env, R_belief, counts):
    T, L = env.T, env.L
    commit, phi = env.plan(R_belief)
    rows = torch.arange(T, device=DEV)
    col = torch.zeros(T, dtype=torch.long, device=DEV)
    err_rows, visits = [], []
    for row in range(L):
        a = commit[rows, row, col]
        err_rows.append(R_belief[rows, row, col, a] - env.mean[rows, row, col, a])
        visits.append(counts[rows, row, col, a])
        last = (row, col, a)
        col = env.next_col(col, row, a)
    err = torch.stack(err_rows, 1)  # (T, L)
    visits = torch.stack(visits, 1)
    true = env.true_return(commit)
    hits = true > 0.5
    worst = err.argmax(1)
    out = {"E_phi": phi.mean().item(), "E_true": true.mean().item(), "solved": hits.float().mean().item()}
    for name, mask in (("solved", hits), ("unsolved", ~hits)):
        if mask.any():
            out[name] = {"phi_minus_true": (phi - true)[mask].mean().item(),
                         "per_row_error": err[mask].mean(0).tolist(),
                         "worst_cell_error": err[mask].gather(1, worst[mask, None]).mean().item(),
                         "worst_cell_visits": visits[mask].gather(1, worst[mask, None]).float().mean().item(),
                         "frac_worst_is_last_row": (worst[mask] == L - 1).float().mean().item()}
    return out


def main():
    L, T, noise = ARGS.L, ARGS.trials if hasattr(ARGS, "trials") else 256, 1.0
    results = {}
    # conjugate PSRL
    gen = torch.Generator(device=DEV).manual_seed(1)
    env = ds.DeepSea(T, L, gen)
    b = ds.Beliefs(T, L, noise)
    results["conjugate_psrl"] = {}
    for ep in range(1, max(ARGS.checkpoints) + 1):
        policy, _ = env.plan(b.sample(1, gen))
        ds.observe(b, ds.rollout(env, policy, gen, noise))
        if ep in ARGS.checkpoints:
            results["conjugate_psrl"][ep] = decompose(env, b.mean, b.n)
            print("conjugate", ep, json.dumps(results["conjugate_psrl"][ep]), flush=True)
    # neural PSRL
    gen = torch.Generator(device=DEV).manual_seed(1)
    env = ds.DeepSea(T, L, gen)
    beliefs = dn.EnsembleBeliefs(env, T, dn.ARGS.members, L, gen)
    counts = torch.zeros(T, L, L, 2, device=DEV)
    rows = torch.arange(T, device=DEV)
    results["neural_psrl"] = {}
    for ep in range(1, max(ARGS.checkpoints) + 1):
        grids = beliefs.reward_grids()
        R = grids[rows, torch.randint(0, dn.ARGS.members, (T,), device=DEV, generator=gen)]
        policy, _ = env.plan(R)
        path = ds.rollout(env, policy, gen, noise)
        for row, col, a, _, _ in path:
            counts[rows, row, col, a] += 1
        feats = torch.stack([beliefs.grid.view(T, L, L, 2, 3)[rows, row, col, a] for row, col, a, _, _ in path], 1)
        beliefs.add(feats, torch.stack([r for _, _, _, r, _ in path], 1))
        if ep in ARGS.checkpoints:
            g = beliefs.reward_grids()
            d = decompose(env, g.mean(1), counts)
            d["member_spread_on_path"] = g.std(1).mean().item()
            results["neural_psrl"][ep] = d
            print("neural", ep, json.dumps(d), flush=True)
    Path(ARGS.out).write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()

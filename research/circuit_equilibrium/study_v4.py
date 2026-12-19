"""Separate cross-query information from direct decision relevance.

Keep the exact conditional learner and the V3 task stream. Change only the
ranking of possible queries. Use uncertainty to break ties as a separate arm.
"""
import time

import torch
from torch.utils.tensorboard import SummaryWriter

import study_v1 as study
from belief_v3 import Belief
from study_v1 import CUTS, DEVICE, record


def direct_gain(mean):
    # Revalue only the queried action. Its binary answer is fully informative
    # about itself, while all other action values are held fixed.
    scores = mean.view(-1, 4)
    best, index = scores.max(1)
    runner = scores.scatter(1, index[:, None], -torch.inf).amax(1)
    other = torch.where(scores == best[:, None], runner[:, None], best[:, None])
    after = ((1 + scores) + (1 - scores) * other) / 2
    return ((after - best[:, None]) / len(scores)).flatten()


def episode(ids, truth, priority, mode):
    belief = Belief(ids, CUTS, 4)
    available = torch.ones_like(truth, dtype=torch.bool)
    best = truth.view(-1, 4).amax(1).mean()
    rows = []
    for t in range(65):
        mean, cov, value = belief.utility(4)
        scores = mean.view(-1, 4)
        ties = scores >= scores.amax(1, keepdim=True) - 1e-12
        regret = best - ((ties * truth.view(-1, 4)).sum(1) / ties.sum(1)).mean()
        rows.append(torch.stack([regret, (mean-truth).square().mean()]))
        primary = direct_gain(mean) if mode.startswith("direct") else value
        primary = primary.masked_fill(~available, -torch.inf)
        eligible = primary >= primary.max() - 1e-12
        if mode.endswith("_variance"):
            secondary = cov.diagonal().masked_fill(~eligible, -torch.inf)
            eligible = secondary >= secondary.max() - 1e-12
        query = priority[t].masked_fill(~eligible, -torch.inf).argmax()
        available.scatter_(0, query.view(1), False)
        belief.condition(query, truth[query])
    return torch.stack(rows)


def run():
    ids = torch.cartesian_prod(*[torch.arange(4, device="cuda") for _ in range(4)])
    results = {mode: [] for mode in ("direct", "value", "direct_variance", "value_variance")}
    for case in range(48):
        i, j, k, l = CUTS[case % 3]
        signs = torch.randn(2, 16, **DEVICE).sign()
        truth = signs[0, 4*ids[:, i]+ids[:, j]] * signs[1, 4*ids[:, k]+ids[:, l]]
        priority = torch.rand(65, len(ids), **DEVICE)
        for mode in results:
            results[mode].append(episode(ids, truth, priority, mode))
    areas = {}
    for mode, curves in results.items():
        data = torch.stack(curves)
        areas[mode] = data[:, :64, 0].sum(1)
        for t in (16, 24, 32, 48, 64):
            regret, mse = data[:, t].mean(0).tolist()
            record(mode, n=t, regret=regret, mse=mse)
        record(mode+"_area", cumulative=float(areas[mode].mean()))
    for name, ref in (("value", "direct"), ("value_variance", "direct_variance"), ("value_variance", "value")):
        diff = areas[name] - areas[ref]
        record(name+"_minus_"+ref, mean=float(diff.mean()), paired_se=float(diff.std()/len(diff)**0.5),
               wins=int((diff < -1e-10).sum()), losses=int((diff > 1e-10).sum()))


if __name__ == "__main__":
    torch.manual_seed(1)
    with SummaryWriter(f"runs/Circuit__circuit_equilibrium_v4__1__{int(time.time())}") as study.writer, torch.no_grad():
        run()

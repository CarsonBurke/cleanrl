"""Matched active information acquisition for the discrete V2 family."""
import time

import torch
from torch.utils.tensorboard import SummaryWriter

import study_v1 as study
from belief_v3 import Belief
from study_v1 import CUTS, DEVICE, record


def acquire(ids, truth, priority, policy):
    belief = Belief(ids, CUTS, 4)
    available = torch.ones_like(truth, dtype=torch.bool)
    best = truth.view(-1, 4).amax(1).mean()
    rows = []
    for t in range(len(priority)):
        mean, cov, value = belief.utility(4)
        # Equal predicted means imply a uniform choice among maximizers.
        scores = mean.view(-1, 4)
        ties = scores >= scores.amax(1, keepdim=True) - 1e-12
        decision = (ties * truth.view(-1, 4)).sum(1) / ties.sum(1)
        criterion = {"random": torch.zeros_like(mean), "variance": cov.diagonal(), "value": value}[policy]
        criterion = criterion.masked_fill(~available, -torch.inf)
        query = torch.argmax(priority[t].masked_fill(criterion < criterion.max()-1e-12, -torch.inf))
        rows.append(torch.stack([best-decision.mean(), (mean-truth).square().mean(),
                                 value[query], belief.weight.max(), cov[query, query]]))
        available.scatter_(0, query.view(1), False)
        belief.condition(query, truth[query])
    return torch.stack(rows)


def study_decisions():
    ids = torch.cartesian_prod(*[torch.arange(4, device="cuda") for _ in range(4)])
    # Both possible observations are evaluated by the learner. The teacher
    # is only consulted at the selected query and for held-out decision scores.
    policies = ("random", "variance", "value")
    results = {policy: [] for policy in policies}
    for case in range(48):
        i, j, k, l = CUTS[case % 3]
        signs = torch.randn(2, 16, **DEVICE).sign()
        truth = signs[0, 4*ids[:, i]+ids[:, j]] * signs[1, 4*ids[:, k]+ids[:, l]]
        priority = torch.rand(65, len(ids), **DEVICE)
        for policy in policies:
            results[policy].append(acquire(ids, truth, priority, policy))
    area = {}
    for policy, curves in results.items():
        samples = torch.stack(curves)
        area[policy] = samples[:, :64, 0].sum(1)
        for t in (0, 8, 16, 24, 32, 40, 48, 64):
            regret, mse, gain, certainty, variance = samples[:, t].mean(0).tolist()
            record(policy, n=t, regret=regret, mse=mse, expected_gain=gain,
                   top_probability=certainty, chosen_variance=variance)
        record(policy+"_area", cumulative=float(area[policy].mean()))
    for other in policies[:2]:
        diff = area["value"] - area[other]
        record("value_minus_"+other, mean=float(diff.mean()), paired_se=float(diff.std()/len(diff)**0.5),
               wins=int((diff < -1e-10).sum()), losses=int((diff > 1e-10).sum()))


if __name__ == "__main__":
    torch.manual_seed(1)
    with SummaryWriter(f"runs/Circuit__circuit_equilibrium_v3__1__{int(time.time())}") as study.writer, torch.no_grad():
        study_decisions()

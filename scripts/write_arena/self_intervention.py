"""Distinguish an autonomous rewrite schedule from information carried by writes."""

import argparse
import json
from pathlib import Path

import torch

from cleanrl.shared.runtime import configure_runtime
from .self_v3 import BIAS, COST, D, N, READ, change, data, logit, rollout


@torch.no_grad()
def replay(initial, y, delay, mode, transition=change):
    # Run a donor in parallel with the recipient. Only the donor follows
    # its ordinary dynamics. A rolled batch supplies independent histories.
    donor = w = initial.expand(len(y), -1, -1)
    cost, pred, differences = [], [], []
    changed = torch.zeros_like(initial, dtype=torch.bool)
    for i in range(N + delay):
        x = z = torch.zeros_like(y[:, 0])
        if i < N:
            a = (logit(w) > 0).float()
            cost.append(a*COST)
            x = a*y[:, i]
            z = (logit(donor) > 0)*y[:, i]
        # Compare the same observation at the same state after resetting
        # just the dynamics rows. This tests whether prior writes change
        # the next bias write even at fixed experience.
        reset = w.clone()
        reset[:, :D] = initial[:D]
        delta = transition(w, x)
        differences.append((delta[:, BIAS]-transition(reset, x)[:, BIAS]).norm(dim=1))
        donor = donor + transition(donor, z)
        if mode == "all":
            changed |= ((w + delta) != w).any(0)
        w = w + delta
        if mode == "swap_dynamics":
            w[:, :D] = donor[:, :D].roll(1, 0)
        elif mode == "mean_dynamics":
            w[:, :D] = donor[:, :D].mean(0)
        elif mode == "swap_except_bias":
            bias = w[:, BIAS].clone()
            w = donor.roll(1, 0)
            w[:, BIAS] = bias
        elif mode == "freeze_dynamics":
            w[:, :D] = initial[:D]
        elif mode != "all":
            raise ValueError(mode)
        if i >= delay:
            pred.append((w[:, BIAS, :D]*w[:, READ, :D]).sum(-1))
    payoff = 1 - (torch.stack(pred, 1)-y).square() - torch.stack(cost, 1)
    assert torch.isfinite(payoff).all() and torch.isfinite(w).all()
    if mode == "all":
        print("observed FP32 changes", changed.sum().item(), "of", changed.numel(), flush=True)
    return payoff.mean(1), torch.stack(differences).mean()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--delay", type=int, default=24)
    args = parser.parse_args()
    configure_runtime(matmul_precision="highest", allow_tf32=False)
    torch.manual_seed(1)
    start = torch.load(args.checkpoint, map_location="cuda", weights_only=True)
    y, u = data(2048)
    # Verify that every coordinate changes and that the next write responds.
    delta = change(start.expand(2, -1, -1), y.new_tensor([1., -1.]))
    assert torch.isfinite(delta).all()
    print("nonzero initial proposals", (delta.abs().amax(0)>0).sum().item(), "of", start.numel())
    pred, a, _, _ = rollout(start, y, u, args.delay, True)
    ref = (1-(pred-y).square()-a*COST).mean(1)
    results = {}
    for mode in ("all", "freeze_dynamics", "swap_dynamics", "mean_dynamics", "swap_except_bias"):
        scores, shift = replay(start, y, args.delay, mode)
        if mode == "all":
            torch.testing.assert_close(scores, ref)
            assert shift > 0
        # Pair neighboring lanes in a cyclic swap. The score differences
        # can be dependent at distance one, so include both neighbor terms.
        diff = scores-ref
        centered = diff-diff.mean()
        variance = (centered.square() + 2*centered*centered.roll(1)).mean()
        results[mode] = dict(net=float(scores.mean()), effect=float(diff.mean()),
                             se=float((variance.clamp_min(0)/len(scores)).sqrt()),
                             next_bias_delta_l2=float(shift))
        if mode == "mean_dynamics":
            # Sharing one empirical mean couples all lanes.
            results[mode].pop("se")
        print(mode, results[mode], flush=True)
    args.checkpoint.with_name("interventions.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()

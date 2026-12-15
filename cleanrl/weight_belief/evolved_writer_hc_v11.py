"""Evolution over self-writing policies in a ball with stochastic directions.

The same two weight matrices act and emit a Power Spherical location over
all coefficients. Sample a direction, then move a learned fraction of the
available straight line to the boundary. The ball constrains only total norm.
The physical action input at the next step is the actual action executed.
"""
from contextlib import closing
from dataclasses import asdict, dataclass
import math
from pathlib import Path
import time
from typing import Literal

import numpy as np
import torch
import torch.nn.functional as F
import tyro
from torch.utils.tensorboard import SummaryWriter

from cleanrl.shared.power_write import power_direction, sample_beta
from cleanrl.shared.runtime import configure_runtime
from cleanrl.weight_belief.evolved_writer_hc_v7 import D, GENES, Population as BasePopulation, reproduce
from cleanrl.weight_belief.evolved_writer_hc_v10 import EPISODES, HORIZON, episode_weights

# Radius in coefficient units. Equivalently W/sqrt(GENES) lives in the unit ball.
RADIUS = math.sqrt(GENES)


@dataclass
class Args:
    exp_name: str = Path(__file__).stem
    env_id: str = "HalfCheetah-v4"
    seed: int = 1
    env_threads: int = 8
    generations: int = 125
    candidates: int = 128
    eval_pairs: int = 8
    action_head: Literal["beta", "tanh"] = "beta"


def ball_step(w, unit, fraction):
    """w and unit are [N,D]. Positive root of ||w + t unit||² = R²."""
    dot = (w * unit).sum(1, keepdim=True)
    slack = (GENES - w.square().sum(1, keepdim=True)).clamp_min(0)
    root = (dot.square() + slack).sqrt()
    # Rationalized form avoids cancellation near the outward boundary.
    distance = torch.where(dot > 0, slack / (root + dot).masked_fill(dot <= 0, 1), root - dot)
    return w + (fraction * distance) * unit


class Population(BasePopulation):
    def __init__(self, n, device="cuda", action_head="beta"):
        super().__init__(n, device)
        self.action_head = action_head
        self.stats = self.w.new_zeros(n, 3)

    def step(self, x):
        inputs = torch.cat((x[:, :17] * self.units, self.previous, x[:, 17:], torch.ones_like(x[:, :1])), 1)
        a, b = self.w.chunk(2, 1)
        rows = torch.cat((inputs[:, None], self.w), 1)
        h = torch.bmm(rows, a.mT)
        base = h[:, :1].tanh()
        # Remove the identical response broadcast to every parameter row.
        # Otherwise it drives the two matrices toward parallel rows.
        proposals = (h[:, 1:] + h[:, :1]).tanh() - base
        output = torch.bmm(torch.cat((base, proposals), 1), b.mT)
        head = output[:, 0]
        if self.action_head == "beta":
            alpha, beta = (F.softplus(head[:, :12]) + 1).chunk(2, 1)
            action = 2 * sample_beta(alpha, beta) - 1
        else:
            action = head[:, :6].tanh()
        # Scale kappa with dimension. E[cos] = kappa / (kappa + D - 1).
        kappa = (GENES - 1) * F.softplus(head[:, 12:13]).square()
        direction = power_direction(output[:, 1:].flatten(1), kappa)
        size = head[:, 13:14].square()
        fraction = size / (1 + size)
        old = self.w.flatten(1)
        new = ball_step(old, direction, fraction * self.enabled.flatten(1))
        self.stats.copy_(torch.cat((kappa / (kappa + GENES - 1), fraction,
                                    (new - old).square().mean(1, keepdim=True).sqrt()), 1))
        self.w.copy_(new.view_as(self.w))
        self.previous.copy_(action)
        return {"action": action}


def select(bank, scores):
    n = len(bank)
    paired = scores[:, :2*n].reshape(EPISODES, 2, n).mean(1)
    fitness = episode_weights() @ paired
    indices = np.argsort(-fitness, kind="stable")[:n//4]
    return bank[torch.as_tensor(indices, device=bank.device)], fitness, indices


def mutate(parents):
    bank = reproduce(parents)
    # Reject an out-of-ball child in favor of its original parent. This is
    # only germline validation. The within-life rule enforces its own radius.
    outside = bank.square().sum(1, keepdim=True) > GENES
    return torch.where(outside, parents.repeat(4, 1), bank)


@torch.no_grad()
def train(args, log):
    from cleanrl.shared.writer_rollouts import WriterRollouts

    c, m = args.candidates, args.eval_pairs
    n = 2*(c + m)
    bank = torch.randn(c, GENES, device="cuda") * .15
    incumbent = bank[0].clone()
    pop = Population(n, action_head=args.action_head)
    log.add_text("hyperparameters", str(asdict(args)))
    folder = Path(log.log_dir)
    history = []
    with closing(WriterRollouts(pop, c, m, args.env_threads, args.seed)) as runner:
        start = time.perf_counter()
        for gen in range(1, args.generations + 1):
            scores = runner.run(bank, incumbent)
            if not np.isfinite(scores).all():
                raise FloatingPointError("Nonfinite lifetime reward")
            with runner.timer.span("update", use_cuda=False):
                parents, fitness, indices = select(bank, scores)
                bank = mutate(parents)
            test = scores[:, -2*m:].reshape(EPISODES, 2, m).mean(2)
            episodes = test.mean(1)
            step = gen * n * EPISODES * HORIZON
            history.append(scores)
            if gen % 10 == 0 or gen == args.generations:
                torch.save(dict(version=11, center=incumbent, selected=parents[0].clone(), parents=parents,
                                steps=step, generation=gen, args=asdict(args)), folder / f"center_{gen}.pt")
                np.save(folder / "scores.npy", history)
            incumbent = parents[0].clone()
            sps = step / (time.perf_counter() - start)
            norms = pop.w.flatten(1).norm(dim=1) / RADIUS
            if not (norms <= 1.00001).all():
                raise FloatingPointError("Out-of-ball network weights")
            metrics = {"charts/episodic_return": episodes.mean(), "charts/SPS": sps,
                       "lifetime/weighted": episode_weights() @ episodes,
                       "lifetime/total": episodes.sum(), "evolution/generation": gen,
                       "evolution/selection_mean": fitness.mean(), "evolution/selection_best": fitness.max(),
                       "evolution/children_selected": (indices >= c//4).mean(),
                       "writes/end_radius": norms.mean().item()}
            for key, value in zip(("expected_cosine", "fraction", "rms"), pop.stats.mean(0).tolist()):
                metrics["writes/end_" + key] = value
            for i, value in enumerate(episodes):
                metrics[f"episode/{i+1}"] = value
                metrics[f"forward/{i+1}"], metrics[f"backward/{i+1}"] = test[i]
            for phase, stats in runner.timer.summary().items():
                metrics[f"timing/{phase}_s"] = stats["total_s"]
            runner.timer.reset()
            for key, value in metrics.items():
                log.add_scalar(key, value, step)
            log.flush()
            print(f"gen={gen} steps={step} episodes={episodes.round(1)} weighted={metrics['lifetime/weighted']:.1f} "
                  f"last={test[-1].round(1)} radius={metrics['writes/end_radius']:.3f} "
                  f"write={metrics['writes/end_rms']:.5f} SPS={sps:.0f}", flush=True)


def main():
    args = tyro.cli(Args)
    if (args.env_id != "HalfCheetah-v4" or args.candidates % 4
            or min(args.candidates, args.generations, args.eval_pairs, args.env_threads) < 1):
        raise ValueError("Requires HalfCheetah and positive settings with candidate count divisible by four")
    configure_runtime(matmul_precision="highest", allow_tf32=False)
    torch.manual_seed(args.seed)
    run = f"HiddenDirectionFullHC__{args.exp_name}__{args.seed}__{int(time.time())}"
    with SummaryWriter(f"runs/{run}") as log:
        train(args, log)


if __name__ == "__main__":
    main()

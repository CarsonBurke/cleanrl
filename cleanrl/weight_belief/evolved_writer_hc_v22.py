"""Width ablation of v18. The same inherited writer emits every policy delta.

Shrinking the hidden layer linearly reduces acting weights and quadratically
reduces the writer. Keep lifetime scoring, inheritance and Gaussian mutation
identical to v18 so the eight-unit configuration is the reference.
"""
from contextlib import closing
from dataclasses import asdict, dataclass
from pathlib import Path
import time
from typing import Literal

import numpy as np
import torch
import tyro
from torch.utils.tensorboard import SummaryWriter

from cleanrl.shared.runtime import configure_runtime
from cleanrl.shared.writer_metrics import gains
from cleanrl.shared.writer_short_rollouts import ShortRollouts, EPISODES, HORIZON
from cleanrl.weight_belief.evolved_writer_hc_v7 import reproduce
from cleanrl.weight_belief.evolved_writer_hc_v10 import episode_weights
from cleanrl.weight_belief.evolved_writer_hc_v12 import select
from cleanrl.weight_belief.evolved_writer_hc_v17 import ACTIONS, ROWS, WriterPopulation


class CompactPopulation(WriterPopulation):
    def __init__(self, n, hidden, device="cuda"):
        self.writable = ROWS * hidden
        self.features = hidden + self.writable
        self.genes = self.writable * (1 + self.features)
        self.initial = torch.zeros(n, ROWS, hidden, device=device)
        self.w = torch.zeros_like(self.initial)
        self.writer = self.w.new_zeros(n, self.features, self.writable)
        self.previous = self.w.new_zeros(n, ACTIONS)
        self.enabled = self.w.new_ones(n, 1, 1)
        self.units = self.w.new_tensor([1.] * 8 + [.1] * 9)
        self.radius = self.w.new_zeros(n, 1, 1)
        self.rms = self.w.new_zeros(n)

    def reset(self, genomes):
        self.initial.copy_(genomes[:, :self.writable].view_as(self.initial))
        self.w.copy_(self.initial)
        self.writer.copy_(genomes[:, self.writable:].view_as(self.writer))
        self.radius.copy_(self.w.norm(dim=(1, 2), keepdim=True))
        self.enabled.fill_(1)
        self.boundary()


def inherit(bank, scores, final_w, rng):
    parents, fitness, indices = select(bank, scores)
    winner_start = parents[0].clone()
    trials = rng.integers(2, size=len(indices))
    lanes = torch.as_tensor(indices + trials * len(bank), device=bank.device)
    parents[:, :final_w[0].numel()].copy_(final_w.index_select(0, lanes).flatten(1))
    return parents, fitness, indices, trials, winner_start


@dataclass
class Args:
    exp_name: str = Path(__file__).stem
    env_id: str = "HalfCheetah-v4"
    seed: int = 1
    backend: Literal["torch32", "torch64"] = "torch32"
    generations: int = 125
    hidden: int = 4
    candidates: int = 128
    eval_pairs: int = 8


@torch.no_grad()
def train(args, log):

    c, m = args.candidates, args.eval_pairs
    n = 2*(c + m)
    pop = CompactPopulation(n, args.hidden)
    bank = torch.randn(c, pop.genes, device="cuda")
    bank[:, :pop.writable] *= .15
    bank[:, pop.writable:] *= pop.features ** -0.5
    incumbent = bank[0].clone()
    log.add_text("hyperparameters", str(asdict(args)))
    folder = Path(log.log_dir)
    history = []
    prior_best = None
    inheritance_rng = np.random.default_rng([args.seed, 18])
    dtype = torch.float32 if args.backend == "torch32" else torch.float64
    with closing(ShortRollouts(pop, c, m, args.seed, dtype)) as runner:
        start = time.perf_counter()
        for gen in range(1, args.generations + 1):
            scores = runner.run(bank, incumbent)
            if not np.isfinite(scores).all():
                raise FloatingPointError("Nonfinite lifetime reward")
            with runner.timer.span("update", use_cuda=False):
                parents, fitness, indices, trials_used, winner_start = inherit(
                    bank, scores, pop.w, inheritance_rng
                )
                bank = reproduce(parents)
            test = scores[:, -2*m:]
            episodes = test.mean(1)
            step = gen * n * EPISODES * HORIZON
            history.append(scores)
            if gen % 5 == 0 or gen == args.generations:
                torch.save(dict(version=22, winner_start=winner_start, inherited_trials=trials_used, horizon=HORIZON, center=incumbent, selected=parents[0].clone(), parents=parents,
                                steps=step, generation=gen, args=asdict(args)), folder / f"center_{gen}.pt")
                np.save(folder / "scores.npy", history)
            incumbent = parents[0].clone()
            sps = step / (time.perf_counter() - start)
            norms = pop.w.flatten(1).norm(dim=1) / pop.radius.flatten()
            if not ((norms - 1).abs() <= 1e-5).all():
                raise FloatingPointError("Hypersphere norm drift")
            metrics = {"charts/episodic_return": episodes.mean(), "charts/SPS": sps,
                       "lifetime/weighted": episode_weights() @ episodes,
                       "lifetime/total": episodes.sum(), "evolution/generation": gen,
                       "evolution/selection_mean": fitness.mean(), "evolution/selection_best": fitness.max(),
                       "evolution/children_selected": (indices >= c//4).mean(),
                       "writes/end_radius": norms.mean().item()}
            metrics["writes/end_rms"] = pop.rms.mean().item()
            for i, value in enumerate(episodes):
                metrics[f"episode/{i+1}"] = value
                metrics[f"cost/{i+1}"] = runner.costs[i, -2*m:].mean()
            for group, values in (("adaptation", test), ("population", scores[:, :2*c].reshape(5, 2, c).mean(1))):
                metrics.update({f"{group}/{k}": v for k, v in gains(values).items()})
            trials = np.einsum("i,ijk->jk", episode_weights(), scores[:, :2*c].reshape(5, 2, c))
            ranks = np.argsort(-trials, axis=1)[:, :c//4]
            metrics["evolution/repeat_overlap"] = len(np.intersect1d(*ranks)) / (c//4)
            metrics["evolution/repeat_correlation"] = np.corrcoef(trials)[0, 1] if trials.std(1).min() else 0.
            if prior_best is not None:
                metrics["evolution/pre_minus_inherited"] = prior_best - metrics["lifetime/weighted"]
            prior_best = fitness.max()
            w = pop.w[-2*m:].double()
            gram = w.mT @ w
            trace = gram.diagonal(dim1=-2, dim2=-1).sum(1)
            metrics["writes/participation"] = (trace.square() / gram.square().sum((1, 2))).mean().item()
            for phase, stats in runner.timer.summary().items():
                metrics[f"timing/{phase}_s"] = stats["total_s"]
            runner.timer.reset()
            for key, value in metrics.items():
                log.add_scalar(key, value, step)
            if gen % 5 == 0:
                log.flush()
            print(f"gen={gen} steps={step} episodes={episodes.round(1)} weighted={metrics['lifetime/weighted']:.1f} "
                  f"gain={episodes[-1]-episodes[0]:.1f} radius={metrics['writes/end_radius']:.3f} "
                  f"write={metrics['writes/end_rms']:.5f} SPS={sps:.0f}", flush=True)


def main():
    args = tyro.cli(Args)
    if (args.env_id != "HalfCheetah-v4" or args.candidates % 4
            or min(args.candidates, args.generations, args.eval_pairs, args.hidden) < 1):
        raise ValueError("Requires HalfCheetah and positive settings with candidate count divisible by four")
    configure_runtime(matmul_precision="highest", allow_tf32=False)
    torch.manual_seed(args.seed)
    label = f"HCNewton64-{args.backend}"
    run = f"{label}__{args.exp_name}__{args.seed}__{int(time.time())}"
    with SummaryWriter(f"runs/{run}") as log:
        train(args, log)


if __name__ == "__main__":
    main()

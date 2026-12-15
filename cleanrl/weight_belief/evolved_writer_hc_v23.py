"""Evolve a squared-ReLU writer with direct experience and policy inputs.

A learned affine map mixes experience and the current policy before squaring
positive activations. The signed readout emits every policy residual. Only
the policy changes within a lifetime. Transmission and mutation follow v22.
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
from cleanrl.shared.rollout_graph import graph_compile
from cleanrl.weight_belief.evolved_writer_hc_v10 import episode_weights
from cleanrl.weight_belief.evolved_writer_hc_v16 import retract
from cleanrl.weight_belief.evolved_writer_hc_v17 import ACTIONS, INPUTS, ROWS
from cleanrl.weight_belief.evolved_writer_hc_v22 import inherit


@graph_compile
def forward(w, encoder, readout, x, units, previous, radius, enabled):
    # The constant input implements a learned bias for both affine maps.
    inputs = torch.cat((x[:, :17] * units, previous, x[:, 17:], torch.ones_like(x[:, :1])), 1)
    hidden = (inputs[:, None] @ w[:, :INPUTS]).tanh()
    action = (hidden @ w[:, INPUTS:].mT).squeeze(1).tanh()
    features = torch.cat((inputs, w.flatten(1)), 1)
    activated = (features[:, None] @ encoder).relu().square()
    delta = (activated @ readout).view_as(w)
    new = retract(w, delta * enabled, radius)
    return action, new, (new - w).square().mean((1, 2)).sqrt()


class SquaredPopulation:
    def __init__(self, n, hidden=4, width=32, device="cuda"):
        self.writable = ROWS * hidden
        self.features = INPUTS + self.writable
        self.split = self.writable + self.features * width
        self.genes = self.split + width * self.writable
        self.initial = torch.zeros(n, ROWS, hidden, device=device)
        self.w = torch.zeros_like(self.initial)
        self.encoder = self.w.new_zeros(n, self.features, width)
        self.readout = self.w.new_zeros(n, width, self.writable)
        self.previous = self.w.new_zeros(n, ACTIONS)
        self.enabled = self.w.new_ones(n, 1, 1)
        self.units = self.w.new_tensor([1.] * 8 + [.1] * 9)
        self.radius = self.w.new_zeros(n, 1, 1)
        self.rms = self.w.new_zeros(n)

    def boundary(self):
        self.previous.zero_()

    def reset(self, genomes):
        self.initial.copy_(genomes[:, :self.writable].view_as(self.initial))
        self.w.copy_(self.initial)
        self.encoder.copy_(genomes[:, self.writable:self.split].view_as(self.encoder))
        self.readout.copy_(genomes[:, self.split:].view_as(self.readout))
        self.radius.copy_(self.w.norm(dim=(1, 2), keepdim=True))
        self.enabled.fill_(1)
        self.boundary()

    @torch.no_grad()
    def step(self, x):
        action, new, rms = forward(self.w, self.encoder, self.readout, x, self.units,
                                   self.previous, self.radius, self.enabled)
        self.w.copy_(new)
        self.rms.copy_(rms)
        self.previous.copy_(action)
        return {"action": action}


@dataclass
class Args:
    exp_name: str = Path(__file__).stem
    env_id: str = "HalfCheetah-v4"
    seed: int = 1
    backend: Literal["torch32", "torch64"] = "torch32"
    generations: int = 125
    hidden: int = 4
    width: int = 32
    candidates: int = 128
    eval_pairs: int = 8


@torch.no_grad()
def train(args, log):

    c, m = args.candidates, args.eval_pairs
    n = 2*(c + m)
    pop = SquaredPopulation(n, args.hidden, args.width)
    bank = torch.randn(c, pop.genes, device="cuda")
    bank[:, :pop.writable] *= .15
    bank[:, pop.writable:pop.split] *= pop.features ** -0.5
    bank[:, pop.split:] *= args.width ** -0.5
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
                torch.save(dict(version=23, winner_start=winner_start, inherited_trials=trials_used, horizon=HORIZON, center=incumbent, selected=parents[0].clone(), parents=parents,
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
            or min(args.candidates, args.generations, args.eval_pairs, args.hidden, args.width) < 1):
        raise ValueError("Requires HalfCheetah and positive settings with candidate count divisible by four")
    configure_runtime(matmul_precision="highest", allow_tf32=False)
    torch.manual_seed(args.seed)
    label = f"HCNewton64-{args.backend}"
    run = f"{label}__{args.exp_name}__{args.seed}__{int(time.time())}"
    with SummaryWriter(f"runs/{run}") as log:
        train(args, log)


if __name__ == "__main__":
    main()
